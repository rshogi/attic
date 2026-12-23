//! The AVX2 kernels of [`super`].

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
                    _mm256_slli_epi16::<3>(
                        _mm256_loadu_si256(tp.add(t_half + j) as *const __m256i),
                    ),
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
            let w =
                _mm256_cvtepi8_epi16(_mm_loadu_si128(w2.as_ptr().add(c * 16) as *const __m128i));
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
