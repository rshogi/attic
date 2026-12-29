//! The AVX2 kernels (with AVX-VNNI's `dpwssd` where the target has it).

use std::arch::x86_64::*;

use super::{FT_CLAMP, FT_MS, NNZ_LUT, THREAT_OUT};

/// Raw-pointer core of [`super::transform_nnz`] and [`super::transform_nnz_uninit`].
/// `mulhi(lo << 4, hi << 2)` is `(lo * hi * 64) >> 16 = (lo * hi) >> 10` exactly,
/// both factors being in `0..=2032` so the shifted ones fit in `i16`.
///
/// # Safety
/// The CPU must have AVX2, `half` must be a multiple of 16, `ap` must be valid
/// for `2 * half` reads, `op` must be valid for `half` writes, and `ip` must be
/// valid for `len + half / 2 + NNZ_SLACK` writes.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_nnz_ptr(
    ap: *const i16,
    half: usize,
    thr: Option<&[i16; THREAT_OUT]>,
    op: *mut i16,
    ip: *mut u16,
    mut len: usize,
    mut base: u16,
) -> usize {
    let ccl = _mm256_set1_epi16(FT_CLAMP);
    let zero = _mm256_setzero_si256();
    let t_half = THREAT_OUT / 2;
    let mut j = 0;

    if let Some(t) = thr {
        let tp = t.as_ptr();
        while j < t_half {
            unsafe {
                let mut lo = _mm256_loadu_si256(ap.add(j) as *const __m256i);
                let mut hi = _mm256_loadu_si256(ap.add(half + j) as *const __m256i);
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
    }

    while j < half {
        unsafe {
            let lo = _mm256_slli_epi16::<4>(_mm256_max_epi16(
                _mm256_min_epi16(_mm256_loadu_si256(ap.add(j) as *const __m256i), ccl),
                zero,
            ));
            let hi = _mm256_slli_epi16::<2>(_mm256_max_epi16(
                _mm256_min_epi16(_mm256_loadu_si256(ap.add(half + j) as *const __m256i), ccl),
                zero,
            ));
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

/// See [`super::transform_nnz`].
///
/// # Safety
/// The CPU must have AVX2, and the bounds [`super::transform_nnz`] asserts must
/// hold.
#[cfg(test)]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    len: usize,
    base: u16,
) -> usize {
    unsafe {
        transform_nnz_ptr(
            a.as_ptr(),
            a.len() / 2,
            thr,
            out.as_mut_ptr(),
            nnz.as_mut_ptr(),
            len,
            base,
        )
    }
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

/// See [`super::first_layer`]; `N = 16`, two `ymm`s of outputs per pair, four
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
        let z = _mm256_setzero_si256();
        let (mut b0, mut b1) = (z, z);
        let (mut c0, mut c1) = (z, z);
        let (mut d0, mut d1) = (z, z);
        let (quads, rem) = nnz.as_chunks::<4>();
        for &[p0, p1, p2, p3] in quads {
            let (x0, x1, x2, x3) = (bx(p0), bx(p1), bx(p2), bx(p3));
            let w0 = wp.add(usize::from(p0) * 32);
            let w1 = wp.add(usize::from(p1) * 32);
            let w2 = wp.add(usize::from(p2) * 32);
            let w3 = wp.add(usize::from(p3) * 32);
            a0 = dot(a0, x0, ld(w0));
            a1 = dot(a1, x0, ld(w0.add(16)));
            b0 = dot(b0, x1, ld(w1));
            b1 = dot(b1, x1, ld(w1.add(16)));
            c0 = dot(c0, x2, ld(w2));
            c1 = dot(c1, x2, ld(w2.add(16)));
            d0 = dot(d0, x3, ld(w3));
            d1 = dot(d1, x3, ld(w3.add(16)));
        }
        let (pairs, rest) = rem.as_chunks::<2>();
        for &[p0, p1] in pairs {
            let (x0, x1) = (bx(p0), bx(p1));
            let w0 = wp.add(usize::from(p0) * 32);
            let w1 = wp.add(usize::from(p1) * 32);
            a0 = dot(a0, x0, ld(w0));
            a1 = dot(a1, x0, ld(w0.add(16)));
            b0 = dot(b0, x1, ld(w1));
            b1 = dot(b1, x1, ld(w1.add(16)));
        }
        if let [p] = *rest {
            let x0 = bx(p);
            let w0 = wp.add(usize::from(p) * 32);
            a0 = dot(a0, x0, ld(w0));
            a1 = dot(a1, x0, ld(w0.add(16)));
        }
        let s0 = _mm256_add_epi32(_mm256_add_epi32(a0, b0), _mm256_add_epi32(c0, d0));
        let s1 = _mm256_add_epi32(_mm256_add_epi32(a1, b1), _mm256_add_epi32(c1, d1));
        let op = out.as_mut_ptr() as *mut __m256i;
        _mm256_storeu_si256(op, _mm256_srai_epi32::<{ FT_MS as i32 }>(s0));
        _mm256_storeu_si256(op.add(1), _mm256_srai_epi32::<{ FT_MS as i32 }>(s1));
    }
}
