//! The row sums of the eager derive and the Finny tables: wrapping `i16` sums
//! over whole rows.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use avx2::{avx2_rows, avx2_rows2};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use wasm::wasm_rows;

use super::super::threat::THREAT_OUT;

#[inline(always)]
pub(super) fn add_rows_i16(acc: &mut [i16], add: &[&[i16]], sub: &[&[i16]]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2_rows` asserts `n` and row lengths.
    unsafe {
        let p = acc.as_mut_ptr();
        avx2_rows(p, p, acc.len(), add, sub);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `wasm_rows` asserts `n` and row lengths.
    unsafe {
        let p = acc.as_mut_ptr();
        wasm_rows(p, p, acc.len(), add, sub);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for k in (0..acc.len()).step_by(ROW_BLOCK) {
        let mut v = [0i16; ROW_BLOCK];
        v.copy_from_slice(&acc[k..k + ROW_BLOCK]);
        rows_block(&mut v, k, add, sub);
        acc[k..k + ROW_BLOCK].copy_from_slice(&v);
    }
}

/// `acc += Σ add - Σ sub`, the result also stored to `out`, in one pass.
#[inline(always)]
pub(super) fn add_rows_i16_out(acc: &mut [i16], out: &mut [i16], add: &[&[i16]], sub: &[&[i16]]) {
    assert_eq!(acc.len(), out.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2_rows2` asserts `n` and
    // row lengths, and `out` is as long as `acc`.
    unsafe {
        let p = acc.as_mut_ptr();
        avx2_rows2::<true>(p, p, out.as_mut_ptr(), acc.len(), add, sub);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        add_rows_i16(acc, add, sub);
        out.copy_from_slice(acc);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for k in (0..acc.len()).step_by(ROW_BLOCK) {
        let mut v = [0i16; ROW_BLOCK];
        v.copy_from_slice(&acc[k..k + ROW_BLOCK]);
        rows_block(&mut v, k, add, sub);
        acc[k..k + ROW_BLOCK].copy_from_slice(&v);
        out[k..k + ROW_BLOCK].copy_from_slice(&v);
    }
}

/// Columns the portable kernels keep in registers at a time.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
const ROW_BLOCK: usize = 64;

/// `v += Σ add[k..] - Σ sub[k..]` over one block of columns, which the compiler
/// keeps in vector registers across the rows.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
fn rows_block(v: &mut [i16; ROW_BLOCK], k: usize, add: &[&[i16]], sub: &[&[i16]]) {
    for r in sub {
        let r: &[i16; ROW_BLOCK] = r[k..k + ROW_BLOCK].try_into().expect("a whole block");
        for (a, &w) in v.iter_mut().zip(r) {
            *a = a.wrapping_sub(w);
        }
    }
    for r in add {
        let r: &[i16; ROW_BLOCK] = r[k..k + ROW_BLOCK].try_into().expect("a whole block");
        for (a, &w) in v.iter_mut().zip(r) {
            *a = a.wrapping_add(w);
        }
    }
}

/// `dst = src + Σ add - Σ sub`, in one pass.
#[inline(always)]
pub(in super::super) fn rows_into(dst: &mut [i16], src: &[i16], add: &[&[i16]], sub: &[&[i16]]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2_rows` asserts `n` and row lengths.
    unsafe {
        avx2_rows(src.as_ptr(), dst.as_mut_ptr(), dst.len(), add, sub);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `wasm_rows` asserts `n` and row lengths.
    unsafe {
        wasm_rows(src.as_ptr(), dst.as_mut_ptr(), dst.len(), add, sub);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for k in (0..dst.len()).step_by(ROW_BLOCK) {
        let mut v = [0i16; ROW_BLOCK];
        v.copy_from_slice(&src[k..k + ROW_BLOCK]);
        rows_block(&mut v, k, add, sub);
        dst[k..k + ROW_BLOCK].copy_from_slice(&v);
    }
}

#[inline(always)]
pub(in super::super) fn add_threat_row(acc: &mut [i16; THREAT_OUT], w: &[i8], sign: i16) {
    assert!(w.len() >= THREAT_OUT);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `w` has at least `THREAT_OUT` (64) elements.
    unsafe {
        use std::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        for h in 0..2 {
            let w8 = _mm256_loadu_si256(wp.add(h * 32) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w8));
            let a0 = _mm256_loadu_si256(ap.add(h * 32) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(h * 32 + 16) as *const __m256i);
            let (r0, r1) = if sign > 0 {
                (_mm256_add_epi16(a0, lo), _mm256_add_epi16(a1, hi))
            } else {
                (_mm256_sub_epi16(a0, lo), _mm256_sub_epi16(a1, hi))
            };
            _mm256_storeu_si256(ap.add(h * 32) as *mut __m256i, r0);
            _mm256_storeu_si256(ap.add(h * 32 + 16) as *mut __m256i, r1);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `w` has at least `THREAT_OUT` (64) elements.
    unsafe {
        use std::arch::wasm32::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        for h in 0..4 {
            let w8 = v128_load(wp.add(h * 16) as *const v128);
            let lo = i16x8_extend_low_i8x16(w8);
            let hi = i16x8_extend_high_i8x16(w8);
            let a0 = v128_load(ap.add(h * 16) as *const v128);
            let a1 = v128_load(ap.add(h * 16 + 8) as *const v128);
            let (r0, r1) = if sign > 0 {
                (i16x8_add(a0, lo), i16x8_add(a1, hi))
            } else {
                (i16x8_sub(a0, lo), i16x8_sub(a1, hi))
            };
            v128_store(ap.add(h * 16) as *mut v128, r0);
            v128_store(ap.add(h * 16 + 8) as *mut v128, r1);
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for (a, &x) in acc.iter_mut().zip(w.iter()) {
        *a = a.wrapping_add(i16::from(x) * sign);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both forms against the plain sum, over every row count the kernels
    /// specialise and widths that are and are not multiples of 128.
    #[test]
    fn row_kernels_match_the_plain_sum() {
        let mut x = 0x9e37_79b9u32;
        let mut row = |n: usize| -> Vec<i16> {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x as i16
                })
                .collect()
        };
        for n in [64, 128, 192, 1024, 2048] {
            for (na, ns) in (0..7).flat_map(|a| (0..7).map(move |s| (a, s))) {
                let src = row(n);
                let add: Vec<Vec<i16>> = (0..na).map(|_| row(n)).collect();
                let sub: Vec<Vec<i16>> = (0..ns).map(|_| row(n)).collect();
                let add: Vec<&[i16]> = add.iter().map(Vec::as_slice).collect();
                let sub: Vec<&[i16]> = sub.iter().map(Vec::as_slice).collect();
                let want: Vec<i16> = (0..n)
                    .map(|k| {
                        let v = add.iter().fold(src[k], |v, r| v.wrapping_add(r[k]));
                        sub.iter().fold(v, |v, r| v.wrapping_sub(r[k]))
                    })
                    .collect();
                let mut dst = vec![0; n];
                rows_into(&mut dst, &src, &add, &sub);
                assert_eq!(dst, want, "rows_into {n} {na} {ns}");
                let (mut acc, mut out) = (src.clone(), vec![0; n]);
                add_rows_i16_out(&mut acc, &mut out, &add, &sub);
                assert_eq!(acc, want, "accumulator {n} {na} {ns}");
                assert_eq!(out, want, "copy {n} {na} {ns}");
            }
        }
    }
}
