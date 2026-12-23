//! Sparse-input `fc_0` for WebAssembly SIMD128.
//!
//! The weights are column-major `[in/4][out][4]`, so one 16-byte load holds four
//! consecutive outputs for one 4-byte input chunk. For each non-zero chunk
//! the kernel needs `Σ_k w[o][k] * x[k]` for those four outputs.
//!
//! # Fixed-point trick
//!
//! `i32x4_dot_i16x8` multiplies `i16` lanes, so the weight bytes must be widened.
//! Instead of two sign-extensions (the second of which costs two instructions
//! on x86), the `i16` lane `(w_odd << 8) | w_even` is split in place:
//!
//! * `shl 8` gives `256 * w_even` (exact, signed);
//! * `and 0xff00` gives `256 * w_odd` (exact, signed).
//!
//! Both are multiplied by the matching unscaled input bytes and summed into the
//! same accumulator, which therefore holds `256 *` the true partial sum with
//! the four outputs already in separate lanes (no pairwise shuffle at the end).
//! Per chunk and output a lane gains at most `4 * 128 * 127 * 256`, so 128
//! chunks stay below `2^31`; the accumulator is shifted back (`>> 8`, exact) and
//! folded into an unscaled total every [`FLUSH_CHUNKS`] chunks. The result is
//! therefore bit-identical to the scalar reference for every input `0..=127`.

use core::arch::wasm32::*;
use core::mem::MaybeUninit;

/// Chunks accumulated before the `256`-scaled accumulators are folded.
const FLUSH_CHUNKS: usize = 128;

/// For every 8-bit mask, the set bit positions packed first (rest zero).
static NNZ_TABLE: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let mut k = 0;
        let mut i = 0;
        while i < 8 {
            if (m >> i) & 1 == 1 {
                t[m][k] = i as u16;
                k += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
};

/// Branch-free compaction of the indices, from `base`, of the non-zero 4-byte chunks of
/// `[v0 | v1]` to the front of `out`. Returns how many there are.
///
/// # Safety
/// `out` must be writable for eight `u16`s, whatever the count.
#[inline(always)]
pub(super) unsafe fn emit_nnz(v0: v128, v1: v128, base: u16, out: *mut u16) -> usize {
    let zero = i32x4_splat(0);
    let ne = i16x8_narrow_i32x4(i32x4_ne(v0, zero), i32x4_ne(v1, zero));
    let mask = i16x8_bitmask(ne) as usize;
    // SAFETY: `mask < 256`; the store is the caller's contract.
    unsafe {
        let lanes = v128_load(NNZ_TABLE.as_ptr().add(mask).cast::<v128>());
        v128_store(out.cast::<v128>(), i16x8_add(lanes, u16x8_splat(base)));
    }
    mask.count_ones() as usize
}

/// The indices of the non-zero 4-byte chunks of `input`, as the initialised front of `nnz`.
///
/// # Safety
/// `input.len()` must be a multiple of 32 and at most 4096.
#[inline(always)]
unsafe fn collect_nnz<'a>(input: &[u8], nnz: &'a mut [MaybeUninit<u16>; 1024]) -> &'a [u16] {
    // SAFETY: the caller upholds this function's `# Safety` contract. At most `g * 8` entries
    // are live before group `g`, so each 8-lane store ends at or before 1024.
    unsafe {
        let in_ptr = input.as_ptr();
        let out = nnz.as_mut_ptr().cast::<u16>();
        let mut count = 0usize;
        for g in 0..input.len() / 32 {
            let v0 = v128_load(in_ptr.add(g * 32).cast::<v128>());
            let v1 = v128_load(in_ptr.add(g * 32 + 16).cast::<v128>());
            count += emit_nnz(v0, v1, (g * 8) as u16, out.add(count));
        }
        core::slice::from_raw_parts(out, count)
    }
}

/// Accumulate `N` output vectors (`4 * N` outputs) starting at output `base`.
///
/// # Safety
/// `nnz[..count]` are valid chunk indices of `input`/`weights`; `stride` is the
/// byte distance between consecutive chunk columns (`out_dims * 4`); the output
/// range `[base, base + 4 * N)` lies inside `biases`/`output`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass<const N: usize>(
    nnz: *const u16,
    count: usize,
    input: *const u8,
    weights: *const i8,
    stride: usize,
    base: usize,
    biases: *const i32,
    output: *mut i32,
) {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        let zero = i32x4_splat(0);
        let even_mask = i16x8_splat(0x00ff);
        let odd_mask = i16x8_splat(0xff00u16 as i16);
        let tile = weights.add(base * 4);
        let mut total = [zero; N];
        let mut j = 0usize;
        while j < count {
            let end = if j + FLUSH_CHUNKS < count {
                j + FLUSH_CHUNKS
            } else {
                count
            };
            let mut acc = [zero; N];
            while j < end {
                let idx = *nnz.add(j) as usize;
                let s = v128_load32_splat(input.add(idx * 4).cast::<u32>());
                let xe = v128_and(s, even_mask);
                let xo = u16x8_shr(s, 8);
                let col = tile.add(idx * stride);
                for (k, a) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * 16).cast::<v128>());
                    let e = i16x8_shl(w, 8);
                    let o = v128_and(w, odd_mask);
                    *a = i32x4_add(
                        *a,
                        i32x4_add(i32x4_dot_i16x8(e, xe), i32x4_dot_i16x8(o, xo)),
                    );
                }
                j += 1;
            }
            for (t, a) in total.iter_mut().zip(acc) {
                *t = i32x4_add(*t, i32x4_shr(a, 8));
            }
        }
        for (k, t) in total.into_iter().enumerate() {
            let b = v128_load(biases.add(base + k * 4).cast::<v128>());
            v128_store(output.add(base + k * 4).cast::<v128>(), i32x4_add(t, b));
        }
    }
}

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`),
/// matching [`scalar_post_ft::affine`](crate::simd::scalar_post_ft::affine) bit for bit for
/// 7-bit inputs (`0..=127`).
///
/// `input.len()` must be a multiple of 32 (`<= 4096`), `output.len()` a
/// multiple of 8 (`<= 64`), and `weights_col.len() == input.len() * output.len()`.
#[inline]
pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
    assert_eq!(input.len() % 32, 0);
    assert!(input.len() / 4 <= 1024);
    let mut nnz = [MaybeUninit::<u16>::uninit(); 1024];
    // SAFETY: the input length was just checked, and every index `collect_nnz` returns is
    // `< input.len() / 4`.
    unsafe {
        let nnz = collect_nnz(input, &mut nnz);
        affine_u7_sparse_with_nnz(output, biases, weights_col, input, nnz);
    }
}

/// [`affine_u7_sparse`] over the non-zero 4-byte chunks already listed in `nnz`.
///
/// # Safety
/// Every index in `nnz` must be `< input.len() / 4`.
#[inline]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    let out_dims = output.len();
    assert_eq!(biases.len(), out_dims);
    assert_eq!(out_dims % 8, 0);
    assert_eq!(weights_col.len(), input.len() * out_dims);
    debug_assert!(input.iter().all(|&x| x <= 127));
    debug_assert!(nnz.iter().all(|&i| (i as usize) < input.len() / 4));
    if nnz.is_empty() {
        // The result is the biases, and no column pointer is formed.
        output.copy_from_slice(biases);
        return;
    }

    // SAFETY: every index is `< input.len() / 4`, so each column read stays inside
    // `weights_col` (`input.len() * out_dims` bytes, column stride `out_dims * 4`), and
    // `biases`/`output` have `out_dims` (a multiple of 8) elements.
    unsafe {
        let count = nnz.len();
        let nnz = nnz.as_ptr();
        let (inp, w) = (input.as_ptr(), weights_col.as_ptr());
        let (b, o) = (biases.as_ptr(), output.as_mut_ptr());
        let stride = out_dims * 4;
        let mut base = 0usize;
        while out_dims - base >= 32 {
            pass::<8>(nnz, count, inp, w, stride, base, b, o);
            base += 32;
        }
        match (out_dims - base) / 8 {
            0 => {}
            1 => pass::<2>(nnz, count, inp, w, stride, base, b, o),
            2 => pass::<4>(nnz, count, inp, w, stride, base, b, o),
            _ => pass::<6>(nnz, count, inp, w, stride, base, b, o),
        }
    }
}
