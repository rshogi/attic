//! The AVX2 kernels of [`super`].

use std::arch::x86_64::*;

use super::{FT, THREAT_OUT};

/// # Safety
///
/// AVX2 is available; every pointer is the start of `FT` readable `i16`s.
#[inline(always)]
pub(super) unsafe fn ft_fixed<const NA: usize, const NS: usize>(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    add: &[*const i16; NA],
    sub: &[*const i16; NS],
) {
    let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
    let mut k = 0;
    while k < FT {
        // SAFETY: `k + 64 <= FT`; every buffer has `FT` elements.
        unsafe {
            let mut v0 = _mm256_loadu_si256(s.add(k) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(s.add(k + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(s.add(k + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(s.add(k + 48) as *const __m256i);
            for &r in sub {
                let p = r.add(k);
                v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(p as *const __m256i));
                v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(p.add(16) as *const __m256i));
                v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(p.add(32) as *const __m256i));
                v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            }
            for &r in add {
                let p = r.add(k);
                v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(p as *const __m256i));
                v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(p.add(16) as *const __m256i));
                v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(p.add(32) as *const __m256i));
                v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            }
            _mm256_storeu_si256(d.add(k) as *mut __m256i, v0);
            _mm256_storeu_si256(d.add(k + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(d.add(k + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(d.add(k + 48) as *mut __m256i, v3);
        }
        k += 64;
    }
}

/// # Safety
///
/// Every row `add` and `sub` name is in the table at `table`.
#[inline(always)]
pub(super) unsafe fn threat_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    table: *const i8,
    add: &[u32],
    sub: &[u32],
) {
    // SAFETY: `base` and `dst` hold 64 `i16`s; each row 64 `i8`s (the caller).
    unsafe {
        let b = base.as_ptr();
        let mut v0 = _mm256_loadu_si256(b as *const __m256i);
        let mut v1 = _mm256_loadu_si256(b.add(16) as *const __m256i);
        let mut v2 = _mm256_loadu_si256(b.add(32) as *const __m256i);
        let mut v3 = _mm256_loadu_si256(b.add(48) as *const __m256i);
        let row = |r: u32| -> [__m256i; 4] {
            let p = table.add(r as usize * THREAT_OUT);
            [
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p as *const __m128i)),
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(16) as *const __m128i)),
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(32) as *const __m128i)),
                _mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(48) as *const __m128i)),
            ]
        };
        for &r in sub {
            let w = row(r);
            v0 = _mm256_sub_epi16(v0, w[0]);
            v1 = _mm256_sub_epi16(v1, w[1]);
            v2 = _mm256_sub_epi16(v2, w[2]);
            v3 = _mm256_sub_epi16(v3, w[3]);
        }
        for &r in add {
            let w = row(r);
            v0 = _mm256_add_epi16(v0, w[0]);
            v1 = _mm256_add_epi16(v1, w[1]);
            v2 = _mm256_add_epi16(v2, w[2]);
            v3 = _mm256_add_epi16(v3, w[3]);
        }
        let d = dst.as_mut_ptr();
        _mm256_storeu_si256(d as *mut __m256i, v0);
        _mm256_storeu_si256(d.add(16) as *mut __m256i, v1);
        _mm256_storeu_si256(d.add(32) as *mut __m256i, v2);
        _mm256_storeu_si256(d.add(48) as *mut __m256i, v3);
    }
}

/// # Safety
///
/// Every feature is a row at `rows`.
#[inline(always)]
pub(super) unsafe fn i16_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    rows: *const [i16; THREAT_OUT],
    feats: &[u16],
) {
    // SAFETY: as documented; every buffer holds 64 `i16`s.
    unsafe {
        let b = base.as_ptr();
        let mut v0 = _mm256_loadu_si256(b as *const __m256i);
        let mut v1 = _mm256_loadu_si256(b.add(16) as *const __m256i);
        let mut v2 = _mm256_loadu_si256(b.add(32) as *const __m256i);
        let mut v3 = _mm256_loadu_si256(b.add(48) as *const __m256i);
        for &f in feats {
            let p = rows.add(usize::from(f)) as *const i16;
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(p as *const __m256i));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(p.add(16) as *const __m256i));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(p.add(32) as *const __m256i));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(p.add(48) as *const __m256i));
        }
        let d = dst.as_mut_ptr();
        _mm256_storeu_si256(d as *mut __m256i, v0);
        _mm256_storeu_si256(d.add(16) as *mut __m256i, v1);
        _mm256_storeu_si256(d.add(32) as *mut __m256i, v2);
        _mm256_storeu_si256(d.add(48) as *mut __m256i, v3);
    }
}
