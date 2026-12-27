//! WebAssembly SIMD128 kernels. SIMD128 has no `u8 x i8` dot product, so the dense
//! layers widen both sides to `i16` and use `i32x4.dot_i16x8_s`. See the parent module
//! for why each is bit-exact.

use std::arch::wasm32::*;

use super::super::model::WIDTH;
use super::Delta;

/// `i16` columns an update keeps in registers at once (8 live `v128`s avoids XMM
/// register spilling on V8/TurboFan x86_64).
const CHUNK: usize = 64;
const REGS: usize = CHUNK / 8;

/// Precomputed 4-bit NNZ LUT: `NNZ_LUT[mask]` holds the packed `u16` lane indices
/// (0..4) for each set bit in `mask` (0..16), padded with zeros.
const NNZ_LUT: [[u16; 4]; 16] = {
    let mut table = [[0u16; 4]; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut idx = 0usize;
        let mut b = 0u16;
        while b < 4 {
            if (m & (1 << b)) != 0 {
                table[m][idx] = b;
                idx += 1;
            }
            b += 1;
        }
        m += 1;
    }
    table
};

/// Branchlessly emit the set-bit indices of a 4-bit `mask` shifted by `base` into
/// `nnz` at `len`, returning the updated `len`.
///
/// # Safety
/// `len + 4 <= nnz.len()` must hold so the 8-byte unaligned store is in bounds.
#[inline(always)]
unsafe fn emit_nnz_4(nnz: &mut [MaybeUninit<u16>], len: usize, mask: usize, base: u16) -> usize {
    debug_assert!(mask < 16);
    debug_assert!(len + 4 <= nnz.len());
    let lut = unsafe { NNZ_LUT.get_unchecked(mask) };
    let v = [base + lut[0], base + lut[1], base + lut[2], base + lut[3]];
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), nnz.as_mut_ptr().add(len), 4);
    }
    len + mask.count_ones() as usize
}

/// `dst = src + Σ added rows - Σ subtracted rows`, chunk by chunk.
///
/// # Safety
/// The module must be built with SIMD128, and every row of `d` must lie inside its
/// table.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn update(
    dst: &mut [i16; WIDTH],
    src: &[i16; WIDTH],
    primary: &[i16],
    aux: &[i8],
    d: &Delta,
) {
    let (out, inp) = (dst.as_mut_ptr(), src.as_ptr());
    let (p16, p8) = (primary.as_ptr(), aux.as_ptr());
    for c in (0..WIDTH).step_by(CHUNK) {
        let mut acc = [i16x8_splat(0); REGS];
        // SAFETY (every block below): `c + CHUNK <= WIDTH`, so each access stays inside
        // `src`, `dst` or a row of `WIDTH` columns, which the caller guarantees is
        // inside its table. `v128_load` and `v128_store` take any alignment.
        unsafe {
            for (k, a) in acc.iter_mut().enumerate() {
                *a = v128_load(inp.add(c + 8 * k).cast());
            }
            for &r in d.add_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = i16x8_add(*a, v128_load(row.add(8 * k).cast()));
                }
            }
            for &r in d.sub_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = i16x8_sub(*a, v128_load(row.add(8 * k).cast()));
                }
            }
            for &r in d.add_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for k in 0..REGS / 2 {
                    let w = v128_load(row.add(16 * k).cast());
                    acc[2 * k] = i16x8_add(acc[2 * k], i16x8_extend_low_i8x16(w));
                    acc[2 * k + 1] = i16x8_add(acc[2 * k + 1], i16x8_extend_high_i8x16(w));
                }
            }
            for &r in d.sub_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for k in 0..REGS / 2 {
                    let w = v128_load(row.add(16 * k).cast());
                    acc[2 * k] = i16x8_sub(acc[2 * k], i16x8_extend_low_i8x16(w));
                    acc[2 * k + 1] = i16x8_sub(acc[2 * k + 1], i16x8_extend_high_i8x16(w));
                }
            }
            for (k, a) in acc.iter().enumerate() {
                v128_store(out.add(c + 8 * k).cast(), *a);
            }
        }
    }
}

/// One perspective's 512 clipped products into `out`, and its non-zero groups
/// (numbered from `base`) appended to `nnz` from `len` on. Returns the new length.
///
/// # Safety
/// The module must be built with SIMD128, and `len + 128 <= nnz.len()`.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn transform(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [MaybeUninit<u16>],
    mut len: usize,
    mut base: u16,
) -> usize {
    let (zero, top) = (i16x8_splat(0), i16x8_splat(127));
    let a = acc.as_ptr();
    for i in (0..WIDTH / 2).step_by(32) {
        // SAFETY: `i + 32 <= WIDTH / 2`, so the loads stay inside `acc` and the stores
        // inside `out`. `len + 8 <= nnz.len()` because at most 8 indices are written per
        // step and there are `128 / 8 = 16` steps.
        unsafe {
            let load = |at: usize| i16x8_max(i16x8_min(v128_load(a.add(at).cast()), top), zero);
            let products = |at: usize| {
                let p0 = u16x8_shr(i16x8_mul(load(at), load(at + WIDTH / 2)), 7);
                let p1 = u16x8_shr(i16x8_mul(load(at + 8), load(at + 8 + WIDTH / 2)), 7);
                u8x16_narrow_i16x8(p0, p1)
            };
            let v0 = products(i);
            let v1 = products(i + 16);
            v128_store(out.as_mut_ptr().add(i).cast(), v0);
            v128_store(out.as_mut_ptr().add(i + 16).cast(), v1);
            let m0 = i32x4_bitmask(i32x4_ne(v0, zero)) as usize;
            let m1 = i32x4_bitmask(i32x4_ne(v1, zero)) as usize;
            len = emit_nnz_4(nnz, len, m0, base);
            len = emit_nnz_4(nnz, len, m1, base + 4);
        }
        base += 8;
    }
    len
}

/// `biases + W x` over the listed four-byte groups of `input`. Each `v128` of weights
/// holds four outputs' four weights; widened to two `i16x8`s and multiplied against the
/// group's bytes repeated twice, `dot_i16x8_s` leaves two partial sums per output,
/// which are added at the end.
///
/// Split into two 16-output passes (8 live `v128` accumulators per pass) to avoid XMM
/// register spilling on V8/TurboFan x86_64.
///
/// # Safety
/// The module must be built with SIMD128; every group must be below
/// `input.len() / 4` and `weights.len() >= 128 * input.len() / 4`.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn dense(
    input: &[u8],
    groups: &[u16],
    biases: &[i32; 32],
    weights: &[i8],
) -> [i32; 32] {
    let (x, w) = (input.as_ptr(), weights.as_ptr());
    let mut out = [0i32; 32];
    // SAFETY: each group's four input bytes and 128 weights are inside `input` and
    // `weights` by the caller's bounds; `biases` and `out` have 32 `i32`s (8 `v128`s).
    unsafe {
        for half in 0..2 {
            let k_base = half * 4;
            let w_off = k_base * 16;
            let mut lo = [i32x4_splat(0); 4];
            let mut hi = [i32x4_splat(0); 4];
            for &g in groups {
                let g = usize::from(g);
                let xs = u16x8_extend_low_u8x16(v128_load32_splat(x.add(4 * g).cast()));
                let block = w.add(128 * g + w_off);
                for k in 0..4 {
                    let ws = v128_load(block.add(16 * k).cast());
                    lo[k] = i32x4_add(lo[k], i32x4_dot_i16x8(i16x8_extend_low_i8x16(ws), xs));
                    hi[k] = i32x4_add(hi[k], i32x4_dot_i16x8(i16x8_extend_high_i8x16(ws), xs));
                }
            }
            for k in 0..4 {
                let sums = i32x4_add(
                    i32x4_shuffle::<0, 2, 4, 6>(lo[k], hi[k]),
                    i32x4_shuffle::<1, 3, 5, 7>(lo[k], hi[k]),
                );
                let idx = 4 * (k_base + k);
                let b = v128_load(biases.as_ptr().add(idx).cast());
                v128_store(out.as_mut_ptr().add(idx).cast(), i32x4_add(b, sums));
            }
        }
    }
    out
}

/// `activate` on 128-bit registers.
///
/// # Safety
/// The module must be built with SIMD128.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn activate(input: &[i32; 32], out: &mut [u8; 64]) {
    let (zero, top) = (i32x4_splat(0), i32x4_splat(127));
    let (lo, hi) = (i32x4_splat(-8192), i32x4_splat(8192));
    let mut square = [zero; 8];
    let mut linear = [zero; 8];
    for k in 0..8 {
        // SAFETY: `4 * k + 4 <= 32`.
        let x = unsafe { v128_load(input.as_ptr().add(4 * k).cast()) };
        let c = i32x4_min(i32x4_max(x, lo), hi);
        square[k] = i32x4_min(u32x4_shr(i32x4_mul(c, c), 19), top);
        linear[k] = i32x4_min(i32x4_shr(i32x4_max(c, zero), 6), top);
    }
    let pack = |v: &[v128; 8], k: usize| {
        u8x16_narrow_i16x8(
            i16x8_narrow_i32x4(v[4 * k], v[4 * k + 1]),
            i16x8_narrow_i32x4(v[4 * k + 2], v[4 * k + 3]),
        )
    };
    // SAFETY: four 16-byte stores into the 64 bytes of `out`.
    unsafe {
        let o = out.as_mut_ptr();
        for k in 0..2 {
            v128_store(o.add(16 * k).cast(), pack(&square, k));
            v128_store(o.add(32 + 16 * k).cast(), pack(&linear, k));
        }
    }
}

/// `Σ x[i] * w[i]` over 128 bytes.
///
/// # Safety
/// The module must be built with SIMD128.
#[target_feature(enable = "simd128")]
pub(super) unsafe fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    let mut sum0 = i32x4_splat(0);
    let mut sum1 = i32x4_splat(0);
    for k in 0..8 {
        // SAFETY: `16 * k + 16 <= 128`.
        let (xs, ws) = unsafe {
            (
                v128_load(x.as_ptr().add(16 * k).cast()),
                v128_load(w.as_ptr().add(16 * k).cast()),
            )
        };
        sum0 = i32x4_add(
            sum0,
            i32x4_dot_i16x8(u16x8_extend_low_u8x16(xs), i16x8_extend_low_i8x16(ws)),
        );
        sum1 = i32x4_add(
            sum1,
            i32x4_dot_i16x8(u16x8_extend_high_u8x16(xs), i16x8_extend_high_i8x16(ws)),
        );
    }
    let sum = i32x4_add(sum0, sum1);
    i32x4_extract_lane::<0>(sum)
        .wrapping_add(i32x4_extract_lane::<1>(sum))
        .wrapping_add(i32x4_extract_lane::<2>(sum))
        .wrapping_add(i32x4_extract_lane::<3>(sum))
}
