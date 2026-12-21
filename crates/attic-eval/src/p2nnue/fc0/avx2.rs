//! The AVX2 kernels (with AVX-VNNI's `dpwssd` where the target has it).

use std::arch::x86_64::*;

use super::{FT_CLAMP, FT_MS, NNZ_LUT, THREAT_OUT};

/// See [`super::transform_nnz`]. `mulhi(lo << 4, hi << 2)` is
/// `(lo * hi * 64) >> 16 = (lo * hi) >> 10` exactly, both factors being in
/// `0..=2032` so the shifted ones fit in `i16`. A pair of outputs, both in
/// `0..=4032`, is a positive `i32` exactly when it is not zero.
///
/// # Safety
/// The CPU must have AVX2, and the bounds [`super::transform_nnz`] asserts must
/// hold.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    mut len: usize,
    mut base: u16,
) -> usize {
    let half = a.len() / 2;
    let ccl = _mm256_set1_epi16(FT_CLAMP);
    let zero = _mm256_setzero_si256();
    let (ap, op, ip) = (a.as_ptr(), out.as_mut_ptr(), nnz.as_mut_ptr());
    let t_half = THREAT_OUT / 2;
    let mut j = 0;
    while j < half {
        // SAFETY: `j + 16 <= half`, so `a[j..j+16]`, `a[half+j..half+j+16]` and
        // `out[j..j+16]` are in bounds; the threat reads are below 64; the
        // index store ends at `len + 8 <= nnz.len()` (the caller's bound, `len`
        // growing by at most eight per step).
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
            let v = _mm256_mulhi_epi16(lo, hi);
            _mm256_storeu_si256(op.add(j) as *mut __m256i, v);
            let mask =
                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, zero))) as usize;
            let slots = _mm_add_epi16(
                _mm_loadu_si128(NNZ_LUT[mask].as_ptr().cast()),
                _mm_set1_epi16(base as i16),
            );
            _mm_storeu_si128(ip.add(len).cast(), slots);
            len += mask.count_ones() as usize;
        }
        base += 8;
        j += 16;
    }
    len
}

/// `acc + x . w` for one broadcast pair: VNNI's fused `dpwssd` where the target
/// has it, else `madd` and `add` (the same wrapping sum).
#[cfg_attr(
    all(target_feature = "avx512f", target_feature = "avx512bw"),
    allow(dead_code)
)]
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

/// See [`super::first_layer`]; `N = 16`, two `ymm`s of outputs per pair, two
/// pairs per step into separate accumulators. (The AVX-512 kernel takes its
/// place where the target has AVX-512 F/BW.)
///
/// # Safety
/// The CPU must have AVX2; `N == 16`; `w` must hold `x.len() / 2 * 32` weights and
/// every entry of `nnz` must be below `x.len() / 2` (see [`super::first_layer`]).
#[cfg_attr(
    all(target_feature = "avx512f", target_feature = "avx512bw"),
    allow(dead_code)
)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let (xp, wp, bp) = (x.as_ptr() as *const i32, w.as_ptr(), bias.as_ptr());
    // SAFETY: `bias` and `out` hold 16 `i32`s; every listed pair `p` is below
    // `x.len() / 2` and its 32 weights are inside `w` (the caller's bounds).
    unsafe {
        let ld = |p: *const i16| _mm256_loadu_si256(p as *const __m256i);
        let bx = |p: u16| _mm256_set1_epi32(xp.add(usize::from(p)).read_unaligned());
        let mut a0 = _mm256_slli_epi32::<{ FT_MS as i32 }>(ld(bp as *const i16));
        let mut a1 = _mm256_slli_epi32::<{ FT_MS as i32 }>(ld(bp.add(8) as *const i16));
        let (mut c0, mut c1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let (pairs, rest) = nnz.as_chunks::<2>();
        for &[p0, p1] in pairs {
            let (x0, x1) = (bx(p0), bx(p1));
            let w0 = wp.add(usize::from(p0) * 32);
            let w1 = wp.add(usize::from(p1) * 32);
            a0 = dot(a0, x0, ld(w0));
            a1 = dot(a1, x0, ld(w0.add(16)));
            c0 = dot(c0, x1, ld(w1));
            c1 = dot(c1, x1, ld(w1.add(16)));
        }
        if let [p] = *rest {
            let x0 = bx(p);
            let w0 = wp.add(usize::from(p) * 32);
            a0 = dot(a0, x0, ld(w0));
            a1 = dot(a1, x0, ld(w0.add(16)));
        }
        let op = out.as_mut_ptr() as *mut __m256i;
        _mm256_storeu_si256(
            op,
            _mm256_srai_epi32::<{ FT_MS as i32 }>(_mm256_add_epi32(a0, c0)),
        );
        _mm256_storeu_si256(
            op.add(1),
            _mm256_srai_epi32::<{ FT_MS as i32 }>(_mm256_add_epi32(a1, c1)),
        );
    }
}
