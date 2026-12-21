//! The row sums `materialize` spends its time in, each keeping its 64 columns in
//! registers across all the rows rather than loading and storing them per row.
//! The portable forms are what the compiler vectorises for WASM SIMD128; the AVX2
//! forms spell the same sums out. Every sum is a wrapping `i16` sum, so the order
//! of the rows does not change it.

use super::super::net::{BUCKETS, FT};
use super::super::threat::THREAT_OUT;

// The AVX2 kernels below are written for 64-column rows (four `__m256i` of `i16`).
const _: () = assert!(THREAT_OUT == 64);
const _: () = assert!(FT.is_multiple_of(64));

/// The cache lines (of 64 bytes) at the head of each transformer row a catch-up
/// requests before the board scan; the hardware prefetcher follows the rest of
/// the row once the sum starts on it.
pub(in super::super) const FT_HEAD_LINES: usize = 4;
/// Prefetch each threat row (one cache line) as its index is found, before the
/// rows are summed.
pub(in super::super) const PREFETCH_THREAT_ROWS: bool = true;

/// Hint that the cache line holding `p` is about to be read. Only x86-64 has a
/// hint worth issuing; elsewhere it is nothing.
#[inline(always)]
pub(in super::super) fn prefetch<T>(p: *const T) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch is a hint: it reads nothing architecturally and cannot
    // fault, whatever the address.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(p as *const i8);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint: it reads nothing architecturally and cannot fault,
    // whatever the address.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = p;
}

/// `dst = base + Σ table[add] - Σ table[sub]`, each row 64 `i8` columns widened
/// to `i16` (`table` holds rows of [`THREAT_OUT`] columns, `add` and `sub` index
/// them).
#[inline(always)]
pub(in super::super) fn threat_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    table: &[i8],
    add: &[u32],
    sub: &[u32],
) {
    let rows = table.len() / THREAT_OUT;
    assert!(add.iter().chain(sub).all(|&r| (r as usize) < rows));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time, and every row is in `table`.
    unsafe {
        avx2::threat_rows_into(dst, base, table.as_ptr(), add, sub);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut v = *base;
        for &r in sub {
            let r = r as usize * THREAT_OUT;
            let w: &[i8; THREAT_OUT] = table[r..r + THREAT_OUT].try_into().expect("one row");
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_sub(i16::from(x));
            }
        }
        for &r in add {
            let r = r as usize * THREAT_OUT;
            let w: &[i8; THREAT_OUT] = table[r..r + THREAT_OUT].try_into().expect("one row");
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_add(i16::from(x));
            }
        }
        *dst = v;
    }
}

/// `dst = base + Σ rows[f]` over the features `feats`.
#[inline(always)]
pub(in super::super) fn i16_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    rows: &[[i16; THREAT_OUT]],
    feats: &[u16],
) {
    assert!(feats.iter().all(|&f| usize::from(f) < rows.len()));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time, and every feature is in `rows`.
    unsafe {
        avx2::i16_rows_into(dst, base, rows.as_ptr(), feats);
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut v = *base;
        for &f in feats {
            for (a, &w) in v.iter_mut().zip(&rows[usize::from(f)]) {
                *a = a.wrapping_add(w);
            }
        }
        *dst = v;
    }
}

/// `dst = src + Σ table[add] - Σ table[sub]` over transformer rows of [`FT`]
/// columns. The counts a catch-up has most (one ply: one row out and one in, a
/// capture two and two; two plies) get kernels of their own, unrolled over the
/// rows, with each block of columns in registers.
#[inline(always)]
pub(in super::super) fn ft_rows_into(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    table: &[i16],
    add: &[u32],
    sub: &[u32],
) {
    let rows = table.len() / FT;
    assert!(add.iter().chain(sub).all(|&r| (r as usize) < rows));
    let base = table.as_ptr();
    let ptrs = |rs: &[u32], out: &mut [*const i16]| {
        for (o, &r) in out.iter_mut().zip(rs) {
            // In bounds: `r < rows` (asserted above).
            *o = base.wrapping_add(r as usize * FT);
        }
    };
    macro_rules! fixed {
        ($na:literal, $ns:literal) => {{
            let mut a: [*const i16; $na] = [std::ptr::null(); $na];
            let mut s: [*const i16; $ns] = [std::ptr::null(); $ns];
            ptrs(add, &mut a);
            ptrs(sub, &mut s);
            // SAFETY: every pointer is the start of a row of `FT` columns in `table`.
            unsafe { ft_fixed::<$na, $ns>(dst, src, &a, &s) }
        }};
    }
    match (add.len(), sub.len()) {
        (1, 1) => fixed!(1, 1),
        (2, 2) => fixed!(2, 2),
        (3, 3) => fixed!(3, 3),
        (2, 1) => fixed!(2, 1),
        (1, 2) => fixed!(1, 2),
        _ => {
            let mut a: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
            let mut s: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
            for (o, &r) in a.iter_mut().zip(add) {
                *o = &table[r as usize * FT..(r as usize + 1) * FT];
            }
            for (o, &r) in s.iter_mut().zip(sub) {
                *o = &table[r as usize * FT..(r as usize + 1) * FT];
            }
            super::super::accumulator::rows_into(dst, src, &a[..add.len()], &s[..sub.len()]);
        }
    }
}

use super::MAX_ROWS;

/// [`ft_rows_into`] for `NA` rows in and `NS` out.
///
/// # Safety
///
/// Every pointer is the start of `FT` readable `i16`s.
#[inline(always)]
unsafe fn ft_fixed<const NA: usize, const NS: usize>(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    add: &[*const i16; NA],
    sub: &[*const i16; NS],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: AVX2 is enabled at compile time; the rows as the caller promises.
    unsafe {
        avx2::ft_fixed::<NA, NS>(dst, src, add, sub)
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for k in (0..FT).step_by(BLOCK) {
        let mut v: [i16; BLOCK] = src[k..k + BLOCK].try_into().expect("a whole block");
        for &r in sub {
            // SAFETY: `k + BLOCK <= FT`, and the row has `FT` elements.
            let w = unsafe { &*(r.add(k) as *const [i16; BLOCK]) };
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_sub(x);
            }
        }
        for &r in add {
            // SAFETY: as above.
            let w = unsafe { &*(r.add(k) as *const [i16; BLOCK]) };
            for (a, &x) in v.iter_mut().zip(w) {
                *a = a.wrapping_add(x);
            }
        }
        dst[k..k + BLOCK].copy_from_slice(&v);
    }
}

/// Columns the portable [`ft_fixed`] keeps in registers at a time.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
const BLOCK: usize = 64;

/// `dst = src + Σ table[add] - Σ table[sub]` over the PSQT rows, eight `i32`s
/// each, as whole arrays (one vector on AVX2, two on SIMD128).
#[inline(always)]
pub(in super::super) fn psqt_rows_into(
    dst: &mut [i32; BUCKETS],
    src: &[i32; BUCKETS],
    table: &[i32],
    add: &[u32],
    sub: &[u32],
) {
    let row = |r: u32| -> &[i32; BUCKETS] {
        let r = r as usize * BUCKETS;
        table[r..r + BUCKETS].try_into().expect("one row")
    };
    let mut v = *src;
    for &r in sub {
        let w = row(r);
        for k in 0..BUCKETS {
            v[k] = v[k].wrapping_sub(w[k]);
        }
    }
    for &r in add {
        let w = row(r);
        for k in 0..BUCKETS {
            v[k] = v[k].wrapping_add(w[k]);
        }
    }
    *dst = v;
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2 {
    use std::arch::x86_64::*;

    use super::THREAT_OUT;

    /// # Safety
    ///
    /// AVX2 is available; every pointer is the start of `FT` readable `i16`s.
    #[inline(always)]
    pub(super) unsafe fn ft_fixed<const NA: usize, const NS: usize>(
        dst: &mut [i16; super::FT],
        src: &[i16; super::FT],
        add: &[*const i16; NA],
        sub: &[*const i16; NS],
    ) {
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        let mut k = 0;
        while k < super::FT {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_the_plain_sums() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let table: Vec<i8> = (0..40 * THREAT_OUT).map(|_| next() as i8).collect();
        let rows: Vec<[i16; THREAT_OUT]> = (0..30)
            .map(|_| std::array::from_fn(|_| next() as i16))
            .collect();
        for n in 0..12 {
            let base: [i16; THREAT_OUT] = std::array::from_fn(|_| next() as i16);
            let add: Vec<u32> = (0..n).map(|_| (next() % 40) as u32).collect();
            let sub: Vec<u32> = (0..(n * 7) % 5).map(|_| (next() % 40) as u32).collect();
            let feats: Vec<u16> = (0..n).map(|_| (next() % 30) as u16).collect();
            let mut want = base;
            for &r in &sub {
                for k in 0..THREAT_OUT {
                    want[k] = want[k].wrapping_sub(i16::from(table[r as usize * THREAT_OUT + k]));
                }
            }
            for &r in &add {
                for k in 0..THREAT_OUT {
                    want[k] = want[k].wrapping_add(i16::from(table[r as usize * THREAT_OUT + k]));
                }
            }
            let mut got = [0; THREAT_OUT];
            threat_rows_into(&mut got, &base, &table, &add, &sub);
            assert_eq!(got, want);
            for &f in &feats {
                for k in 0..THREAT_OUT {
                    want[k] = want[k].wrapping_add(rows[usize::from(f)][k]);
                }
            }
            let mut got2 = [0; THREAT_OUT];
            i16_rows_into(&mut got2, &got, &rows, &feats);
            assert_eq!(got2, want);
        }
    }
}
