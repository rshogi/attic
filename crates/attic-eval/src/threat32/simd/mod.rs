//! Threat32's SIMD kernels: the accumulator update, the pairwise clipped product with
//! its list of non-zero input groups, the dense layers, the activation and the output
//! dot product, each bit for bit the scalar reference of [`scalar`].
//!
//! Compile-time SIMD dispatch (`avx2`/`avx512`, `neon`+`dotprod`, `wasm`, `scalar`).
//!
//! All backends compile so tests compare each against [`scalar`]. Arithmetic is bit-exact:
//! `i16` sums wrap, clipped products `<= 126`, dense inputs `<= 127` (no `vpmaddubsw`
//! saturation, `u8`/`i8` identical for `sdot`), and `(c / 64).clamp(0, 127)` matches shift.

use std::mem::MaybeUninit;

use super::model::{Dense, Model, WIDTH};

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
pub(super) mod avx2;
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
mod avx512;
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
mod neon;
#[allow(dead_code)]
pub(super) mod scalar;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[allow(dead_code)]
pub(super) const GROUPS: usize = WIDTH / 4;
/// Input groups of the second dense layer (`activate`'s 64 bytes).
const HIDDEN_GROUPS: usize = 64 / 4;

#[allow(dead_code)]
const ALL_HIDDEN: [u16; HIDDEN_GROUPS] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// For every 8-bit mask, the positions of its set bits in ascending order (the rest
/// zero): one table lookup turns eight groups' "non-zero" bits into their indices.
static NNZ_LUT: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut n, mut bit) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                table[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// First dense layer input (test helper for [`transform`] / [`propagate`]).
#[cfg(test)]
pub(super) struct Input {
    bytes: [u8; WIDTH],
    nnz: [MaybeUninit<u16>; GROUPS],
    len: usize,
}

#[cfg(test)]
impl Input {
    #[cfg(test)]
    const fn new() -> Input {
        Input {
            bytes: [0; WIDTH],
            nnz: [const { MaybeUninit::uninit() }; GROUPS],
            len: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn from_bytes(bytes: &[u8; WIDTH]) -> Input {
        assert!(bytes.iter().all(|&b| b <= 127), "an input byte above 127");
        let mut input = Input::new();
        input.bytes = *bytes;
        for (g, group) in bytes.as_chunks::<4>().0.iter().enumerate() {
            if *group != [0; 4] {
                input.nnz[input.len] = MaybeUninit::new(g as u16);
                input.len += 1;
            }
        }
        input
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> &[u8; WIDTH] {
        &self.bytes
    }

    #[inline(always)]
    pub(super) fn nnz(&self) -> &[u16] {
        // SAFETY: `transform` and `from_bytes` initialize `nnz[..self.len]`.
        unsafe { std::slice::from_raw_parts(self.nnz.as_ptr().cast(), self.len) }
    }
}

/// The rows one accumulator update adds and subtracts: rows of the `HalfKA_hm2`
/// transformer (`i16`) and of the auxiliary transformer (`i8`).
#[derive(Clone, Copy, Default)]
pub(super) struct Delta<'a> {
    pub(super) add_primary: &'a [u32],
    pub(super) sub_primary: &'a [u32],
    pub(super) add_aux: &'a [u32],
    pub(super) sub_aux: &'a [u32],
}

/// `dst = src + Σ added rows - Σ subtracted rows`, every sum wrapping in `i16`.
///
/// Panics if a row is past its table, before anything is read.
#[cfg(test)]
#[inline]
pub(super) fn update(dst: &mut [i16; WIDTH], src: &[i16; WIDTH], model: &Model, d: &Delta) {
    let (primary, aux) = (model.primary.as_slice(), model.auxiliary.as_slice());
    let in_range = |rows: &[u32], len: usize| rows.iter().all(|&r| (r as usize) < len / WIDTH);
    assert!(
        in_range(d.add_primary, primary.len())
            && in_range(d.sub_primary, primary.len())
            && in_range(d.add_aux, aux.len())
            && in_range(d.sub_aux, aux.len()),
        "a Threat32 row past its table"
    );
    // SAFETY: every row was verified to be in-bounds above.
    unsafe { update_unchecked(dst, src, model, d) }
}

/// Unchecked [`update`]: caller guarantees all row indices are in-bounds.
#[inline]
pub(super) unsafe fn update_unchecked(
    dst: &mut [i16; WIDTH],
    src: &[i16; WIDTH],
    model: &Model,
    d: &Delta,
) {
    let (primary, aux) = (model.primary.as_slice(), model.auxiliary.as_slice());
    let ok = |rows: &[u32], len: usize| rows.iter().all(|&r| (r as usize) < len / WIDTH);
    debug_assert!(ok(d.add_primary, primary.len()) && ok(d.sub_primary, primary.len()));
    debug_assert!(ok(d.add_aux, aux.len()) && ok(d.sub_aux, aux.len()));
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { avx2::update(dst, src, primary, aux, d) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            unsafe { neon::update(dst, src, primary, aux, d) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            unsafe { wasm::update(dst, src, primary, aux, d) }
        }
        _ => { scalar::update(dst, src, primary, aux, d) }
    }
}

/// Prefetches the first chunk of every row in `d`.
#[inline]
pub(super) fn prefetch(model: &Model, d: &Delta) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            avx2::prefetch_chunk(model.primary.as_ptr(), model.auxiliary.as_ptr(), d, 0);
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            neon::prefetch_chunk(model.primary.as_ptr(), model.auxiliary.as_ptr(), d, 0);
        }
        _ => { let _ = (model, d); }
    }
}

/// Prefetches the first chunk of a single auxiliary row (`128` bytes).
#[inline(always)]
pub(super) fn prefetch_aux_row(p8: *const i8, row: usize) {
    let ptr = p8.wrapping_add(row * WIDTH);
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            // SAFETY: prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr);
                _mm_prefetch::<_MM_HINT_T0>(ptr.wrapping_add(64));
            }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: `prfm` is a non-faulting hint.
            unsafe {
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags));
                #[cfg(not(target_vendor = "apple"))]
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr.wrapping_add(64), options(nostack, preserves_flags));
            }
        }
        _ => { let _ = ptr; }
    }
}

/// Prefetches only the primary rows of `d` (used when aux rows were prefetched early).
#[inline(always)]
pub(super) fn prefetch_primary(model: &Model, d: &Delta) {
    let only_primary = Delta {
        add_primary: d.add_primary,
        sub_primary: d.sub_primary,
        add_aux: &[],
        sub_aux: &[],
    };
    prefetch(model, &only_primary);
}

#[allow(dead_code)]
#[inline(always)]
fn transform_into(
    first: &[i16; WIDTH],
    second: &[i16; WIDTH],
    bytes: &mut MaybeUninit<[u8; WIDTH]>,
    nnz: &mut [MaybeUninit<u16>; GROUPS],
) -> usize {
    let mut len = 0usize;
    for (p, acc) in [first, second].into_iter().enumerate() {
        let out: &mut [u8; WIDTH / 2] =
            unsafe { &mut *bytes.as_mut_ptr().cast::<u8>().add(p * (WIDTH / 2)).cast() };
        let base = (p * GROUPS / 2) as u16;
        len = cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2") => {
                unsafe { avx2::transform(acc, out, nnz, len, base) }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                unsafe { neon::transform(acc, out, nnz, len, base) }
            }
            all(target_arch = "wasm32", target_feature = "simd128") => {
                unsafe { wasm::transform(acc, out, nnz, len, base) }
            }
            _ => { scalar::transform(acc, out, nnz, len, base) }
        };
    }
    len
}

#[cfg(test)]
#[inline]
pub(super) fn transform(first: &[i16; WIDTH], second: &[i16; WIDTH]) -> Input {
    let mut bytes = MaybeUninit::<[u8; WIDTH]>::uninit();
    let mut nnz = [const { MaybeUninit::uninit() }; GROUPS];
    let len = transform_into(first, second, &mut bytes, &mut nnz);
    Input {
        bytes: unsafe { bytes.assume_init() },
        nnz,
        len,
    }
}

/// One sparse dense layer `out = biases + W x`.
#[allow(dead_code)]
#[inline]
fn dense(input: &[u8], groups: &[u16], biases: &[i32; 32], weights: &[i8]) -> [i32; 32] {
    assert_eq!(weights.len(), input.len() * 32, "a dense layer's weights");
    debug_assert!(groups.iter().all(|&g| usize::from(g) < input.len() / 4));
    debug_assert!(input.iter().all(|&b| b <= 127));
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ) => {
            unsafe { avx512::dense(input, groups, biases, weights) }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { avx2::dense(input, groups, biases, weights) }
        }
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod") => {
            unsafe { neon::dense(input, groups, biases, weights) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            unsafe { wasm::dense(input, groups, biases, weights) }
        }
        _ => { scalar::dense(input, groups, biases, weights) }
    }
}

#[allow(dead_code)]
#[inline]
fn activate_into(input: &[i32; 32], out: &mut [u8; 64]) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: AVX2 is enabled by the build.
            unsafe { avx2::activate(input, out) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: NEON is enabled by the build.
            unsafe { neon::activate(input, out) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: SIMD128 is enabled by the build.
            unsafe { wasm::activate(input, out) }
        }
        _ => { scalar::activate(input, out) }
    }
}

#[cfg(test)]
#[inline]
pub(super) fn activate(input: &[i32; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    activate_into(input, &mut out);
    out
}

/// `Σ x[i] * w[i]` over the 128 activated bytes (each at most 127).
#[allow(dead_code)]
#[inline]
fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    debug_assert!(x.iter().all(|&b| b <= 127));
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            unsafe { avx2::dot128(x, w) }
        }
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod") => {
            unsafe { neon::dot128(x, w) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: SIMD128 is enabled by the build.
            unsafe { wasm::dot128(x, w) }
        }
        _ => { scalar::dot128(x, w) }
    }
}

#[allow(dead_code)]
#[inline]
fn propagate_raw(net: &Dense, bytes: &[u8; WIDTH], nnz: &[u16]) -> i32 {
    debug_assert_eq!(net.w0.len(), WIDTH * 32);
    debug_assert_eq!(net.w1.len(), 64 * 32);
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))
        ) => {
            unsafe { avx2::propagate(net, bytes, nnz) }
        }
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod") => {
            unsafe { neon::propagate(net, bytes, nnz) }
        }
        _ => {
            let first = dense(bytes, nnz, &net.b0, &net.w0);
            let mut act = MaybeUninit::<[u8; 128]>::uninit();
            let act = unsafe {
                let base = act.as_mut_ptr().cast::<u8>();
                let front = &mut *base.cast::<[u8; 64]>();
                activate_into(&first, front);
                let second = dense(front, &ALL_HIDDEN, &net.b1, &net.w1);
                let back = &mut *base.add(64).cast::<[u8; 64]>();
                activate_into(&second, back);
                act.assume_init()
            };
            let output = net
                .b2
                .wrapping_add(first[30])
                .wrapping_sub(first[31])
                .wrapping_add(dot128(&act, &net.w2));
            (output / 28).clamp(-31_753, 31_753)
        }
    }
}

#[cfg(test)]
#[inline]
pub(super) fn propagate(net: &Dense, input: &Input) -> i32 {
    propagate_raw(net, &input.bytes, input.nnz())
}

/// Runs `transform` + `propagate` in place without returning a 1.5 KiB `Input` by value.
#[inline]
pub(super) fn evaluate(net: &Dense, first: &[i16; WIDTH], second: &[i16; WIDTH]) -> i32 {
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))
        ) => { unsafe { avx2::evaluate_permuted(net, first, second) } }
        _ => {
            let mut bytes = MaybeUninit::<[u8; WIDTH]>::uninit();
            let mut nnz = [const { MaybeUninit::uninit() }; GROUPS];
            let len = transform_into(first, second, &mut bytes, &mut nnz);
            let bytes = unsafe { bytes.assume_init_ref() };
            let nnz = unsafe { std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len) };
            propagate_raw(net, bytes, nnz)
        }
    }
}
