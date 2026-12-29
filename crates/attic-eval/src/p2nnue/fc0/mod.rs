//! The first dense layer, over only the non-zero input pairs.
//!
//! The transform's outputs are `i16` in `0..=4032`, so the layer multiplies `i16`
//! by `i8` (as `i16`) with `madd_epi16`, which sums the products of an input pair:
//! a pair whose two inputs are zero adds nothing and is skipped. [`transform_nnz`]
//! writes the transform and, in the same pass, the ascending list of non-zero pairs
//! (one table lookup per eight pairs, no branches); [`first_layer`] then visits
//! the listed pairs only. Its weights are `[pairs][N][2]` `i16`, so one pair is
//! one broadcast and `N / 8` `madd`s (or VNNI `dpwssd`s), or one with AVX-512 for
//! `N = 16`.
//!
//! Every sum is a wrapping `i32` sum of exact products (`|x * w| <= 4032 * 128`),
//! so the order of the additions, how many accumulators carry them and which
//! pairs of zeros are left out do not change the result: each kernel equals
//! `(bias << FT_MS + w . x) >> FT_MS` over every input, bit for bit.
//!
//! One kernel per instruction set: [`avx512`] (first layer only), [`avx2`],
//! [`neon`], and [`portable`] for everything else.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw"
))]
mod avx512;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ),
    allow(dead_code)
)]
mod portable;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

use super::net::{FT_CLAMP, FT_KS, FT_MS, FT_TRS};
use super::threat::THREAT_OUT;

/// Room a list needs beyond one entry per pair: the kernels store eight indices for
/// every eight pairs, whatever the count.
pub(super) const NNZ_SLACK: usize = 8;

/// For every 8-bit mask, the positions of its set bits in ascending order (the
/// rest zero).
#[cfg_attr(
    not(any(
        target_feature = "avx2",
        target_feature = "neon",
        target_feature = "simd128"
    )),
    allow(dead_code)
)]
static NNZ_LUT: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut n, mut bit) = (0, 0);
        while bit < 8 {
            if (mask >> bit) & 1 == 1 {
                table[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// The conditions the transform kernels rely on for soundness; O(1).
#[inline(always)]
fn check_bounds(half: usize, thr: bool, out: usize, nnz: usize, len: usize, base: u16) {
    assert!(
        out == half
            && half.is_multiple_of(16)
            && (!thr || half >= THREAT_OUT / 2)
            && len <= nnz
            && half / 2 + NNZ_SLACK <= nnz - len
            && usize::from(base) + half / 2 <= 1 << 16,
        "transform_nnz bounds"
    );
}

/// One perspective's transform of `a` (`W` columns) into `out[..W / 2]`, with `thr`
/// added to the first 32 columns of each half, as `forward::transform` does;
/// and the non-zero pairs of `out`, numbered from `base`, appended to
/// `nnz[len..]`. Returns the new length. `out` and `nnz` may be uninitialised,
/// which spares zeroing them on every evaluation: on return all of `out` and the
/// appended entries are written, and `nnz[..len]` is left as it was.
///
/// Every entry it appends is below `base + out.len() / 2`.
///
/// # Panics
/// Unless `out.len() == a.len() / 2`, that is a multiple of 16 (and at least 32
/// with `thr`), `len <= nnz.len()` with room after it for
/// `out.len() / 2 + NNZ_SLACK` entries, and `base + out.len() / 2` fits a `u16`
/// index (`<= 65536`). These O(1) checks are what make the SIMD kernels sound:
/// their loads stay inside `a` (and the 64 threat columns, read only below column
/// 32), their stores inside `out`, and each step stores eight indices at
/// `nnz[len..len + 8]` while `len` grows by at most eight per step of 16 columns,
/// so the last store ends at or before `len + out.len() / 2`.
#[inline]
pub(super) fn transform_nnz_uninit(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [std::mem::MaybeUninit<i16>],
    nnz: &mut [std::mem::MaybeUninit<u16>],
    len: usize,
    base: u16,
) -> usize {
    let half = a.len() / 2;
    check_bounds(half, thr.is_some(), out.len(), nnz.len(), len, base);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time; bounds are checked above and
    // `transform_nnz_ptr` writes every element of `out[..half]` and `nnz[len..new_len]`.
    unsafe {
        avx2::transform_nnz_ptr(
            a.as_ptr(),
            half,
            thr,
            out.as_mut_ptr().cast(),
            nnz.as_mut_ptr().cast(),
            len,
            base,
        )
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: WASM SIMD128 is enabled at compile time; bounds are checked above.
    unsafe {
        wasm::transform_nnz_ptr(
            a.as_ptr(),
            half,
            thr,
            out.as_mut_ptr().cast(),
            nnz.as_mut_ptr().cast(),
            len,
            base,
        )
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        // The slice kernels take initialised memory, and `nnz[..len]` need not be:
        // they get the tail alone, as a list of its own.
        let tail = &mut nnz[len..];
        for x in out.iter_mut() {
            x.write(0);
        }
        for x in tail.iter_mut() {
            x.write(0);
        }
        // SAFETY: every element of `out` and `tail` was just written.
        let (out, tail) = unsafe {
            (
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<i16>(), out.len()),
                std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u16>(), tail.len()),
            )
        };
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: NEON is enabled at compile time; `check_bounds` left room in `tail`.
        let added = unsafe { neon::transform_nnz(a, thr, out, tail, 0, base) };
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let added = portable::transform_nnz(a, thr, out, tail, 0, base);
        len + added
    }
}

#[cfg(test)]
#[inline]
pub(super) fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    len: usize,
    base: u16,
) -> usize {
    let half = a.len() / 2;
    check_bounds(half, thr.is_some(), out.len(), nnz.len(), len, base);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time; the bounds the kernel needs are
    // checked above (see [`transform_nnz_uninit`]).
    unsafe {
        avx2::transform_nnz(a, thr, out, nnz, len, base)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled at compile time; as above.
    unsafe {
        neon::transform_nnz(a, thr, out, nnz, len, base)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: WASM SIMD128 is enabled at compile time; as above.
    unsafe {
        wasm::transform_nnz(a, thr, out, nnz, len, base)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    portable::transform_nnz(a, thr, out, nnz, len, base)
}

/// `out[o] = (bias[o] << FT_MS + Σ w[p][o] . x[2p..2p+2]) >> FT_MS` over the pairs
/// `p` listed in `nnz`, for `w` as `[x.len() / 2][N][2]` `i16`.
///
/// # Panics
/// If `w` is shorter than `x.len() / 2 * N * 2` (an O(1) check).
///
/// # Safety
/// Every entry of `nnz` must be below `x.len() / 2`. The SIMD kernels read
/// `x[2p..2p + 2]` and `w[p * 2N..(p + 1) * 2N]` for each listed `p` without
/// bounds checks. A list [`transform_nnz`] wrote for `x` (each perspective's half
/// with its own `base`, so that the halves' pairs number `0..x.len() / 2`)
/// satisfies this. Checked by a debug assertion only, to keep the per-pair loop
/// free of checks.
#[inline]
pub(super) unsafe fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    const { assert!(N == 16) };
    let pairs = x.len() / 2;
    assert!(w.len() >= pairs * N * 2);
    debug_assert!(nnz.iter().all(|&p| usize::from(p) < pairs));
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw"
    ))]
    // SAFETY: AVX-512 F/BW is enabled at compile time; `N == 16` sizes `bias` and
    // `out`; `w` covers every pair (asserted above); every listed pair is below
    // `pairs` (this function's contract).
    unsafe {
        avx512::first_layer(x, nnz, w, bias, out)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(all(target_feature = "avx512f", target_feature = "avx512bw"))
    ))]
    // SAFETY: AVX2 is enabled at compile time; as above.
    unsafe {
        avx2::first_layer(x, nnz, w, bias, out)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: NEON is enabled at compile time; as above.
    unsafe {
        neon::first_layer(x, nnz, w, bias, out)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: WASM SIMD128 is enabled at compile time; as above.
    unsafe {
        wasm::first_layer(x, nnz, w, bias, out)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    portable::first_layer(x, nnz, w, bias, out)
}
