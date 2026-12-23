//! The row sums `materialize` spends its time in, each keeping its 64 columns in
//! registers across all the rows rather than loading and storing them per row.
//! AVX2 and WASM SIMD128 spell the sums out; the portable forms are for the
//! compiler to vectorise. Every sum is a wrapping `i16` sum, so the order
//! of the rows does not change it.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod ft;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
pub(in super::super) use ft::ft_rows_into;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(in super::super) use wasm::ft_rows_into;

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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: SIMD128 is enabled at compile time, and every row is in `table`.
    unsafe {
        wasm::threat_rows_into(dst, base, table.as_ptr(), add, sub);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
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
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: SIMD128 is enabled at compile time, and every feature is in `rows`.
    unsafe {
        wasm::i16_rows_into(dst, base, rows.as_ptr(), feats);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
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
