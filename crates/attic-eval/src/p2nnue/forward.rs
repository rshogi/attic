//! The forward pass after the accumulators: the pairwise transform and the three
//! dense layers, for the main network's stacks and the opening network's heads.
//!
//! Everything is integer and exact, so the AVX2 kernels and the portable ones give
//! the same values; the AVX2 ones are compiled when the target has AVX2.
//!
//! * Transform: `lo = clamp(a[j] + 8 t[j], 0, 2032)`, `hi = clamp(a[j + W/2] + 8 t'[j], 0, 2032)`,
//!   `out[j] = (lo * hi) >> 10` (at `126 * 32`). `t` is the threat accumulator for
//!   the first 32 columns of each half (main network only); the additions wrap in `i16`.
//! * First layer: `l1 = (32 b0 + w0 . out) >> 5`. Its last row is a skip to the output.
//! * Second layer input: for each main row `v`, `min((v*v) >> s, 508)` and
//!   `clamp(v >> s', 0, 508)` (`s, s' = 19, 5` for the main network, whose first layer
//!   is at 128; `17, 4` for the opening network's, at 64).
//! * Second layer: `clamp((b1 + w1 . in) >> 7, 0, 508)`; output: `((b2 + w2 . h + 2) >> 2) + skip`.
//!
//! Ported from `p2nnue.cpp` (`transform_x`, `propagate_bucket`) and `p2nnue_opn.h`
//! (`transform`, `propagate`).

use super::fc0;
use super::net::{
    FT, HALF, L1, L2_PAD, L3, MAIN, OPN_HALF, OPN_L1, OPN_L2, OPN_L2IN_PAD, OPN_M, OPN_W, OpnHead,
    Stack,
};
#[cfg(test)]
use super::net::{FT_CLAMP, FT_KS, FT_MS, FT_TRS};
#[cfg(test)]
use super::threat::THREAT_OUT;

const ACT_MAX: i32 = 127 << 2;
const FC1_SH: u32 = 7;

#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

/// One perspective's transform into `out[..W/2]`. `thr` (the threat columns, 64
/// of them: 32 for each half) is added to the first 32 columns of each half. The
/// evaluation uses [`fc0::transform_nnz`], which also lists the non-zero pairs;
/// this is its reference.
#[cfg(test)]
pub(super) fn transform(a: &[i16], thr: Option<&[i16; THREAT_OUT]>, out: &mut [i16]) {
    let half = a.len() / 2;
    assert!(out.len() >= half);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2::transform` checks slice lengths.
    unsafe {
        avx2::transform(a, thr, &mut out[..half]);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    transform_scalar(a, thr, &mut out[..half]);
}

#[cfg(test)]
pub(super) fn transform_scalar(a: &[i16], thr: Option<&[i16; THREAT_OUT]>, out: &mut [i16]) {
    let half = a.len() / 2;
    let t_half = THREAT_OUT / 2;
    for j in 0..half {
        let mut lo = a[j];
        let mut hi = a[j + half];
        if let Some(t) = thr
            && j < t_half
        {
            lo = lo.wrapping_add(t[j].wrapping_shl(FT_KS));
            hi = hi.wrapping_add(t[t_half + j].wrapping_shl(FT_KS));
        }
        let lo = i32::from(lo.clamp(0, FT_CLAMP));
        let hi = i32::from(hi.clamp(0, FT_CLAMP));
        out[j] = ((lo * hi) >> FT_TRS) as i16;
    }
}

/// `out[o] = (bias[o] << FT_MS + w[o] . x) >> FT_MS` for a row-major `w`: the
/// dense reference of [`fc0::first_layer`].
#[cfg(test)]
pub(super) fn first_layer_scalar<const N: usize>(
    x: &[i16],
    w: &[i8],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let inp = x.len();
    for o in 0..N {
        let row = &w[o * inp..(o + 1) * inp];
        let mut s = bias[o].wrapping_shl(FT_MS);
        for i in 0..inp {
            s = s.wrapping_add(i32::from(x[i]) * i32::from(row[i]));
        }
        out[o] = s >> FT_MS;
    }
}

/// `out[o] = bias[o] + w[o] . x` for a row-major `w` whose rows are `x.len()` long.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
fn affine_scalar<const N: usize>(x: &[i16], w: &[i8], bias: &[i32; N], out: &mut [i32; N]) {
    let inp = x.len();
    for o in 0..N {
        let row = &w[o * inp..(o + 1) * inp];
        let mut s = bias[o];
        for i in 0..inp {
            s = s.wrapping_add(i32::from(x[i]) * i32::from(row[i]));
        }
        out[o] = s;
    }
}

/// The dense layers after the first, shared by both networks: the portable
/// version, which is also the reference of the SIMD ones.
#[cfg(any(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tail_scalar<const M: usize, const OUT2: usize, const PAD: usize>(
    l1: &[i32],
    sq_shift: u32,
    lin_shift: u32,
    w1: &[i8],
    b1: &[i32; OUT2],
    w2: &[i8; OUT2],
    b2: i32,
) -> i32 {
    #[repr(C, align(64))]
    struct Aligned<const P: usize>([i16; P]);
    let mut l2in = Aligned([0i16; PAD]);
    for (i, &v) in l1.iter().take(M).enumerate() {
        let sqr = ((i64::from(v) * i64::from(v)) >> sq_shift) as i32;
        l2in.0[i] = clampi(sqr, 0, ACT_MAX) as i16;
        l2in.0[M + i] = clampi(v >> lin_shift, 0, ACT_MAX) as i16;
    }
    let mut l2out = [0i32; OUT2];
    affine_scalar::<OUT2>(&l2in.0, w1, b1, &mut l2out);
    output(&l2out, w2, b2, l1[M])
}

/// The last layer on the second one's sums, plus the skip row.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn output<const OUT2: usize>(l2out: &[i32; OUT2], w2: &[i8; OUT2], b2: i32, skip: i32) -> i32 {
    let mut out4 = b2;
    for o in 0..OUT2 {
        let h = clampi(l2out[o] >> FC1_SH, 0, ACT_MAX);
        out4 = out4.wrapping_add(h * i32::from(w2[o]));
    }
    (out4.wrapping_add(2) >> 2).wrapping_add(skip)
}

/// The dense layers after the first, shared by both networks. `SQ` and `LIN` are
/// the shifts of the second layer's input (see the module documentation).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tail<const M: usize, const OUT2: usize, const PAD: usize, const SQ: i32, const LIN: i32>(
    l1: &[i32; L1],
    w1: &[i8],
    w1_pairs: &[i16],
    b1: &[i32; OUT2],
    w2: &[i8; OUT2],
    b2: i32,
) -> i32 {
    const { assert!(M == 15 && PAD == 32 && L1 == 16 && OPN_L1 == 16) };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        let _ = w1;
        // SAFETY: x86_64 + AVX2 is enabled at compile time; `w1_pairs` is
        // `[PAD / 2][OUT2][2]` in the layout of `net::pairs_l2` (`tail` asserts its length).
        unsafe { avx2::tail::<OUT2, SQ, LIN>(l1, w1_pairs, b1, w2, b2) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = w1_pairs;
        tail_scalar::<M, OUT2, PAD>(l1, SQ as u32, LIN as u32, w1, b1, w2, b2)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        let _ = w1;
        // SAFETY: wasm32 + SIMD128 is enabled at compile time; `w1_pairs` is as above.
        unsafe { wasm::tail::<OUT2, SQ, LIN>(l1, w1_pairs, b1, w2, b2) }
    }
}

/// The main network's raw output for layer stack `s` from the transformed `tr[..FT]`,
/// whose non-zero pairs are `nnz` (see [`fc0::transform_nnz`]).
///
/// # Safety
/// Every entry of `nnz` must be below `FT / 2`, as [`fc0::first_layer`] requires.
pub(super) unsafe fn propagate_main(s: &Stack, tr: &[i16; FT], nnz: &[u16]) -> i32 {
    let mut l1 = [0i32; L1];
    // SAFETY: `nnz` is below `FT / 2 = tr.len() / 2` (this function's contract), and
    // `w0_pairs` is `[FT / 2][L1][2]`.
    unsafe { fc0::first_layer::<L1>(tr, nnz, &s.w0_pairs, &s.b0, &mut l1) };
    tail::<MAIN, L3, L2_PAD, 19, 5>(&l1, &s.w1, &s.w1_pairs, &s.b1, &s.w2, s.b2)
}

/// The opening network's raw output for head `h` from the transformed
/// `tr[..OPN_W]`, whose non-zero pairs are `nnz`.
///
/// # Safety
/// Every entry of `nnz` must be below `OPN_W / 2`, as [`fc0::first_layer`] requires.
pub(super) unsafe fn propagate_opn(h: &OpnHead, tr: &[i16; OPN_W], nnz: &[u16]) -> i32 {
    let mut l1 = [0i32; OPN_L1];
    // SAFETY: `nnz` is below `OPN_W / 2 = tr.len() / 2` (this function's contract),
    // and `w0_pairs` is `[OPN_W / 2][OPN_L1][2]`.
    unsafe { fc0::first_layer::<OPN_L1>(tr, nnz, &h.w0_pairs, &h.b0, &mut l1) };
    tail::<OPN_M, OPN_L2, OPN_L2IN_PAD, 17, 4>(&l1, &h.w1, &h.w1_pairs, &h.b1, &h.w2, h.b2)
}

const _: () = assert!(HALF * 2 == FT && OPN_HALF * 2 == OPN_W);

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(test)]
mod tests;
