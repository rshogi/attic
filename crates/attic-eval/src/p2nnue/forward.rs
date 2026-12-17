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

use super::net::{
    FT, FT_CLAMP, FT_MS, FT_TRS, HALF, L1, L2_PAD, L3, MAIN, OPN_HALF, OPN_L1, OPN_L2,
    OPN_L2IN_PAD, OPN_M, OPN_W, OpnHead, Stack,
};
use super::threat::THREAT_OUT;

const ACT_MAX: i32 = 127 << 2;
const FC1_SH: u32 = 7;

#[inline(always)]
fn clampi(v: i32, lo: i32, hi: i32) -> i32 {
    v.clamp(lo, hi)
}

/// One perspective's transform into `out[..W/2]`. `thr` (the threat columns, 64
/// of them: 32 for each half) is added to the first 32 columns of each half.
#[inline]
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

#[allow(dead_code)]
fn transform_scalar(a: &[i16], thr: Option<&[i16; THREAT_OUT]>, out: &mut [i16]) {
    let half = a.len() / 2;
    let t_half = THREAT_OUT / 2;
    for j in 0..half {
        let mut lo = a[j];
        let mut hi = a[j + half];
        if let Some(t) = thr
            && j < t_half
        {
            lo = lo.wrapping_add(t[j].wrapping_shl(FT_KS_SHIFT));
            hi = hi.wrapping_add(t[t_half + j].wrapping_shl(FT_KS_SHIFT));
        }
        let lo = i32::from(lo.clamp(0, FT_CLAMP));
        let hi = i32::from(hi.clamp(0, FT_CLAMP));
        out[j] = ((lo * hi) >> FT_TRS) as i16;
    }
}

const FT_KS_SHIFT: u32 = super::net::FT_KS;

/// `out[o] = (bias[o] << FT_MS + w[o] . x) >> FT_MS` for a row-major `w`.
#[allow(dead_code)]
fn first_layer_scalar<const N: usize>(x: &[i16], w: &[i8], bias: &[i32; N], out: &mut [i32; N]) {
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
#[allow(dead_code)]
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

/// The dense layers after the first, shared by both networks.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tail<const M: usize, const OUT2: usize, const PAD: usize>(
    l1: &[i32],
    sq_shift: u32,
    lin_shift: u32,
    w1: &[i8],
    w1_pairs: &[i16],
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
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `w1_pairs` is `[PAD / 2][OUT2][2]`.
    unsafe {
        avx2::affine_pairs::<OUT2, false>(&l2in.0, w1_pairs, b1, &mut l2out);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let _ = w1_pairs;
        affine_scalar::<OUT2>(&l2in.0, w1, b1, &mut l2out);
    }
    let _ = w1;
    let mut out4 = b2;
    for o in 0..OUT2 {
        let h = clampi(l2out[o] >> FC1_SH, 0, ACT_MAX);
        out4 = out4.wrapping_add(h * i32::from(w2[o]));
    }
    (out4.wrapping_add(2) >> 2).wrapping_add(l1[M])
}

/// The main network's raw output for layer stack `s` from the transformed `tr[..FT]`.
pub(super) fn propagate_main(s: &Stack, tr: &[i16; FT]) -> i32 {
    let mut l1 = [0i32; L1];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `w0_pairs` is `[FT / 2][L1][2]`.
    unsafe {
        avx2::affine_pairs::<L1, true>(tr, &s.w0_pairs, &s.b0, &mut l1);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    first_layer_scalar::<L1>(tr, &s.w0, &s.b0, &mut l1);
    tail::<MAIN, L3, L2_PAD>(&l1, 19, 5, &s.w1, &s.w1_pairs, &s.b1, &s.w2, s.b2)
}

/// The opening network's raw output for head `h` from the transformed `tr[..OPN_W]`.
pub(super) fn propagate_opn(h: &OpnHead, tr: &[i16; OPN_W]) -> i32 {
    let mut l1 = [0i32; OPN_L1];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `w0_pairs` is `[OPN_W / 2][OPN_L1][2]`.
    unsafe {
        avx2::affine_pairs::<OPN_L1, true>(tr, &h.w0_pairs, &h.b0, &mut l1);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    first_layer_scalar::<OPN_L1>(tr, &h.w0, &h.b0, &mut l1);
    tail::<OPN_M, OPN_L2, OPN_L2IN_PAD>(&l1, 17, 4, &h.w1, &h.w1_pairs, &h.b1, &h.w2, h.b2)
}

const _: () = assert!(HALF * 2 == FT && OPN_HALF * 2 == OPN_W);

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{FT_CLAMP, FT_MS, THREAT_OUT};

    /// The transform; see the module documentation. `mulhi(lo << 4, hi << 2)` is
    /// `(lo * hi * 64) >> 16 = (lo * hi) >> 10` exactly, both factors being in
    /// `0..=2032` so the shifted ones fit in `i16`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn transform(a: &[i16], thr: Option<&[i16; THREAT_OUT]>, out: &mut [i16]) {
        let half = a.len() / 2;
        assert!(a.len() == half * 2 && half.is_multiple_of(16) && out.len() == half);
        let ccl = _mm256_set1_epi16(FT_CLAMP);
        let zero = _mm256_setzero_si256();
        let ap = a.as_ptr();
        let op = out.as_mut_ptr();
        let t_half = THREAT_OUT / 2;
        let mut j = 0;
        while j < half {
            // SAFETY: `j + 16 <= half`, so `a[j..j+16]`, `a[half+j..half+j+16]` and
            // `out[j..j+16]` are in bounds; the threat reads are below 64.
            unsafe {
                let mut lo = _mm256_loadu_si256(ap.add(j) as *const __m256i);
                let mut hi = _mm256_loadu_si256(ap.add(half + j) as *const __m256i);
                if let Some(t) = thr
                    && j < t_half
                {
                    let tp = t.as_ptr();
                    lo = _mm256_add_epi16(
                        lo,
                        _mm256_slli_epi16::<3>(_mm256_loadu_si256(tp.add(j) as *const __m256i)),
                    );
                    hi = _mm256_add_epi16(
                        hi,
                        _mm256_slli_epi16::<3>(_mm256_loadu_si256(
                            tp.add(t_half + j) as *const __m256i
                        )),
                    );
                }
                lo = _mm256_slli_epi16::<4>(_mm256_max_epi16(_mm256_min_epi16(lo, ccl), zero));
                hi = _mm256_slli_epi16::<2>(_mm256_max_epi16(_mm256_min_epi16(hi, ccl), zero));
                _mm256_storeu_si256(op.add(j) as *mut __m256i, _mm256_mulhi_epi16(lo, hi));
            }
            j += 16;
        }
    }

    /// `out[o] = bias[o] + w[o] . x` (or `(bias[o] << FT_MS + w[o] . x) >> FT_MS`
    /// when `SHIFTED`), with `w` interleaved as `[x.len() / 2][N][2]` `i16`. Input
    /// pairs that are both zero are skipped: their products are zero, and integer
    /// addition does not depend on order.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn affine_pairs<const N: usize, const SHIFTED: bool>(
        x: &[i16],
        w: &[i16],
        bias: &[i32; N],
        out: &mut [i32; N],
    ) {
        const { assert!(N.is_multiple_of(8) && N <= 64) };
        let pairs = x.len() / 2;
        assert!(x.len() == pairs * 2 && pairs.is_multiple_of(8) && w.len() >= pairs * N * 2);
        let ng = N / 8;
        let mut acc = [_mm256_setzero_si256(); 8];
        for (g, a) in acc.iter_mut().enumerate().take(ng) {
            // SAFETY: `bias` has `N` elements.
            unsafe {
                let b = _mm256_loadu_si256(bias.as_ptr().add(g * 8) as *const __m256i);
                *a = if SHIFTED {
                    _mm256_slli_epi32::<{ FT_MS as i32 }>(b)
                } else {
                    b
                };
            }
        }
        let xp = x.as_ptr() as *const i32;
        let wp = w.as_ptr();
        // Scan 8 pairs (32 bytes) at a time for non-zero pairs.
        let mut p0 = 0;
        while p0 < pairs {
            // SAFETY: `x` has `2 * pairs` elements and `pairs` is a multiple of 8.
            let v = unsafe { _mm256_loadu_si256(xp.add(p0) as *const __m256i) };
            let nz = !(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
                v,
                _mm256_setzero_si256(),
            ))) as u32)
                & 0xff;
            let mut m = nz;
            while m != 0 {
                let p = p0 + m.trailing_zeros() as usize;
                m &= m - 1;
                // SAFETY: `p < pairs`; `read_unaligned` handles 2-byte aligned `&[i16]` slices,
                // and `w` has at least `pairs * N * 2` elements.
                unsafe {
                    let xv = _mm256_set1_epi32(std::ptr::read_unaligned(xp.add(p)));
                    let wb = wp.add(p * N * 2);
                    for (g, a) in acc.iter_mut().enumerate().take(ng) {
                        *a = _mm256_add_epi32(
                            *a,
                            _mm256_madd_epi16(
                                xv,
                                _mm256_loadu_si256(wb.add(g * 16) as *const __m256i),
                            ),
                        );
                    }
                }
            }
            p0 += 8;
        }
        for (g, &a) in acc.iter().enumerate().take(ng) {
            let r = if SHIFTED {
                _mm256_srai_epi32::<{ FT_MS as i32 }>(a)
            } else {
                a
            };
            // SAFETY: `out` has `N` elements.
            unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(g * 8) as *mut __m256i, r) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_kernels_agree() {
        let mut a = [0i16; 2 * HALF];
        let mut t = [0i16; THREAT_OUT];
        let mut x: u32 = 12345;
        let mut next = || {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((x >> 8) % 5000) as i16 - 1500
        };
        for v in &mut a {
            *v = next();
        }
        for v in &mut t {
            *v = next() / 4;
        }
        let mut o1 = [0i16; HALF];
        let mut o2 = [0i16; HALF];
        transform(&a, Some(&t), &mut o1);
        transform_scalar(&a, Some(&t), &mut o2);
        assert_eq!(o1, o2);
    }
}
