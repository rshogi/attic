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

#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2", not(test)),
    allow(dead_code)
)]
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
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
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
/// version, which is also the reference of the SIMD one.
#[cfg(any(test, not(all(target_arch = "x86_64", target_feature = "avx2"))))]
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
    let mut out4 = b2;
    for o in 0..OUT2 {
        let h = clampi(l2out[o] >> FC1_SH, 0, ACT_MAX);
        out4 = out4.wrapping_add(h * i32::from(w2[o]));
    }
    (out4.wrapping_add(2) >> 2).wrapping_add(l1[M])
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
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let _ = w1_pairs;
        tail_scalar::<M, OUT2, PAD>(l1, SQ as u32, LIN as u32, w1, b1, w2, b2)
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
mod avx2 {
    use std::arch::x86_64::*;

    #[cfg(test)]
    use super::{FT_CLAMP, THREAT_OUT};

    /// The transform; see the module documentation. `mulhi(lo << 4, hi << 2)` is
    /// `(lo * hi * 64) >> 16 = (lo * hi) >> 10` exactly, both factors being in
    /// `0..=2032` so the shifted ones fit in `i16`.
    #[cfg(test)]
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

    /// `acc + x . w` for one broadcast pair of inputs (`dpwssd` where the target has it).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn dot(acc: __m256i, x: __m256i, w: __m256i) -> __m256i {
        #[cfg(target_feature = "avxvnni")]
        // SAFETY: AVX-VNNI is enabled at compile time.
        unsafe {
            _mm256_dpwssd_avx_epi32(acc, x, w)
        }
        #[cfg(not(target_feature = "avxvnni"))]
        {
            _mm256_add_epi32(acc, _mm256_madd_epi16(x, w))
        }
    }

    /// `clamp(x, 0, ACT_MAX)` over `i16` lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn clamp_act(x: __m256i) -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(x, _mm256_setzero_si256()),
            _mm256_set1_epi16(super::ACT_MAX as i16),
        )
    }

    /// `l1[..15]` to the second layer's input, as two vectors of 16 `i16`: the squares
    /// `min((v * v) >> SQ, 508)` and the linear parts `clamp(v >> LIN, 0, 508)`.
    /// The `i32` lanes are narrowed with `packs`, which interleaves the 128-bit
    /// lanes: lane `k` of a vector holds `l1[perm(k)]`, `perm` being the identity
    /// but for swapping the second and third group of four (`net::pairs_l2`
    /// lays the weights out in that order). Lane 15 holds the skip row, whose
    /// weights are zero.
    ///
    /// The square is taken in 64 bits and truncated to 32 before the clamp, as the
    /// portable code does (`(i64 * i64) >> SQ) as i32`): the product is never
    /// negative, so a logical shift is the arithmetic one.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn second_layer_input<const SQ: i32, const LIN: i32>(
        v0: __m256i,
        v1: __m256i,
    ) -> (__m256i, __m256i) {
        let square = |v: __m256i| {
            let even = _mm256_srli_epi64::<SQ>(_mm256_mul_epi32(v, v));
            let vo = _mm256_srli_epi64::<32>(v);
            let odd = _mm256_srli_epi64::<SQ>(_mm256_mul_epi32(vo, vo));
            _mm256_blend_epi32::<0xAA>(even, _mm256_slli_epi64::<32>(odd))
        };
        // Saturating the `i32`s to `i16` before the clamp changes nothing: the clamp
        // is monotone and its bounds are inside `i16`.
        let sq = clamp_act(_mm256_packs_epi32(square(v0), square(v1)));
        let lin = clamp_act(_mm256_packs_epi32(
            _mm256_srai_epi32::<LIN>(v0),
            _mm256_srai_epi32::<LIN>(v1),
        ));
        (sq, lin)
    }

    /// The second and third layers; see [`super::tail`]. `w1_pairs` is
    /// `[16][OUT2][2]` `i16` for the input `[squares (16 lanes), linear (16 lanes)]`,
    /// the lanes in the order [`second_layer_input`] gives. All 16 pairs are summed,
    /// zeros included: that is branch-free and the same wrapping sum.
    ///
    /// # Safety
    /// The CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn tail<const OUT2: usize, const SQ: i32, const LIN: i32>(
        l1: &[i32; 16],
        w1_pairs: &[i16],
        b1: &[i32; OUT2],
        w2: &[i8; OUT2],
        b2: i32,
    ) -> i32 {
        const { assert!(OUT2.is_multiple_of(16) && OUT2 <= 64) };
        assert!(w1_pairs.len() >= 16 * OUT2 * 2);
        let ng = OUT2 / 8;
        #[repr(C, align(32))]
        struct Aligned([i16; 32]);
        let mut x = Aligned([0; 32]);
        let mut acc = [_mm256_setzero_si256(); 8];
        // SAFETY: `l1` holds 16 `i32`s, `x` 32 `i16`s, `b1` and `w2` `OUT2` entries;
        // the weight reads end at `16 * OUT2 * 2` (asserted above).
        unsafe {
            let lp = l1.as_ptr() as *const __m256i;
            let (v0, v1) = (_mm256_loadu_si256(lp), _mm256_loadu_si256(lp.add(1)));
            let (sq, lin) = second_layer_input::<SQ, LIN>(v0, v1);
            let xp = x.0.as_mut_ptr() as *mut __m256i;
            _mm256_store_si256(xp, sq);
            _mm256_store_si256(xp.add(1), lin);
            for (g, a) in acc.iter_mut().enumerate().take(ng) {
                *a = _mm256_loadu_si256(b1.as_ptr().add(g * 8) as *const __m256i);
            }
            let xi = x.0.as_ptr() as *const i32;
            let wp = w1_pairs.as_ptr();
            for p in 0..16 {
                let xv = _mm256_set1_epi32(*xi.add(p));
                let wb = wp.add(p * OUT2 * 2);
                for (g, a) in acc.iter_mut().enumerate().take(ng) {
                    *a = dot(*a, xv, _mm256_loadu_si256(wb.add(g * 16) as *const __m256i));
                }
            }
            // `h = clamp(acc >> 7, 0, 508)`, then `sum(h * w2)`: each pair of
            // products fits an `i32` and the wrapping sum does not depend on order.
            let mut sum = _mm256_setzero_si256();
            for c in 0..OUT2 / 16 {
                let h = clamp_act(_mm256_packs_epi32(
                    _mm256_srai_epi32::<{ super::FC1_SH as i32 }>(acc[2 * c]),
                    _mm256_srai_epi32::<{ super::FC1_SH as i32 }>(acc[2 * c + 1]),
                ));
                // Undo `packs`' interleaving of the 128-bit lanes.
                let h = _mm256_permute4x64_epi64::<0xD8>(h);
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                    w2.as_ptr().add(c * 16) as *const __m128i
                ));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(h, w));
            }
            let s4 = _mm_add_epi32(
                _mm256_castsi256_si128(sum),
                _mm256_extracti128_si256::<1>(sum),
            );
            let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32::<0x4E>(s4));
            let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0xB1>(s2));
            let out4 = b2.wrapping_add(_mm_cvtsi128_si32(s1));
            (out4.wrapping_add(2) >> 2).wrapping_add(l1[15])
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

    /// The tail against its portable form, over extreme `l1` (the square is taken
    /// in 64 bits and truncated), biases and weights.
    #[test]
    fn tail_kernels_agree() {
        use crate::p2nnue::net::pairs_l2;
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        fn run<const M: usize, const O: usize, const P: usize, const SQ: i32, const LIN: i32>(
            next: &mut dyn FnMut() -> u64,
        ) {
            for case in 0..4000usize {
                let mut l1 = [0i32; 16];
                for v in &mut l1 {
                    *v = match (case + next() as usize) % 8 {
                        0 => i32::MIN,
                        1 => i32::MAX,
                        2 => (next() % 4000) as i32 - 2000,
                        3 => (next() as i32) >> (next() % 32),
                        4 => (next() % 3_000_000) as i32 - 1_500_000,
                        5 => 1 << (next() % 31),
                        _ => next() as i32,
                    };
                }
                let wstyle = case % 3;
                let w1: Vec<i8> = (0..O * P)
                    .map(|_| match wstyle {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => next() as i8,
                    })
                    .collect();
                let mut b1 = [0i32; O];
                let mut w2 = [0i8; O];
                for o in 0..O {
                    b1[o] = match case % 4 {
                        0 => next() as i32,
                        1 => (next() % 20001) as i32 - 10000,
                        2 => i32::MAX,
                        _ => i32::MIN,
                    };
                    w2[o] = match wstyle {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        _ => next() as i8,
                    };
                }
                let b2 = next() as i32;
                let wp = pairs_l2(&w1, O, P);
                let want = tail_scalar::<M, O, P>(&l1, SQ as u32, LIN as u32, &w1, &b1, &w2, b2);
                let got = tail::<M, O, P, SQ, LIN>(&l1, &w1, &wp, &b1, &w2, b2);
                assert_eq!(got, want, "case {case}: {l1:?}");
            }
        }
        run::<MAIN, L3, L2_PAD, 19, 5>(&mut next);
        run::<OPN_M, OPN_L2, OPN_L2IN_PAD, 17, 4>(&mut next);
    }
}
