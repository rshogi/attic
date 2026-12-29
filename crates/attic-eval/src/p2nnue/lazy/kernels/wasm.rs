//! The WASM SIMD128 kernels of [`super`].

use std::arch::wasm32::*;

use super::super::super::accumulator::rows_into;
use super::super::super::net::FT;
use super::super::super::threat::THREAT_OUT;
use super::super::MAX_ROWS;

/// The main transformer's catch-up sum: the accumulator's row kernel, which has
/// its own fast paths for one and two rows each way.
#[inline(always)]
pub(in super::super::super) fn ft_rows_into(
    dst: &mut [i16; FT],
    src: &[i16; FT],
    table: &[i16],
    add: &[u32],
    sub: &[u32],
) {
    let mut a: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
    let mut s: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
    for (o, &r) in a.iter_mut().zip(add) {
        *o = &table[r as usize * FT..(r as usize + 1) * FT];
    }
    for (o, &r) in s.iter_mut().zip(sub) {
        *o = &table[r as usize * FT..(r as usize + 1) * FT];
    }
    rows_into(dst, src, &a[..add.len()], &s[..sub.len()]);
}

/// The eight vectors of a 64-column `i16` row.
///
/// # Safety
/// `p` points at 64 readable `i16`s.
#[inline]
#[target_feature(enable = "simd128")]
unsafe fn load(p: *const i16) -> [v128; 8] {
    // SAFETY: as the caller promises.
    std::array::from_fn(|k| unsafe { v128_load(p.add(k * 8) as *const v128) })
}

/// # Safety
/// `p` points at 64 writable `i16`s.
#[inline]
#[target_feature(enable = "simd128")]
unsafe fn store(p: *mut i16, v: [v128; 8]) {
    for (k, &x) in v.iter().enumerate() {
        // SAFETY: as the caller promises.
        unsafe { v128_store(p.add(k * 8) as *mut v128, x) };
    }
}

/// A 64-column `i8` row, widened.
///
/// # Safety
/// `p` points at 64 readable `i8`s.
#[inline]
#[target_feature(enable = "simd128")]
unsafe fn widen(p: *const i8) -> [v128; 8] {
    // SAFETY: as the caller promises.
    let w: [v128; 4] = std::array::from_fn(|k| unsafe { v128_load(p.add(k * 16) as *const v128) });
    [
        i16x8_extend_low_i8x16(w[0]),
        i16x8_extend_high_i8x16(w[0]),
        i16x8_extend_low_i8x16(w[1]),
        i16x8_extend_high_i8x16(w[1]),
        i16x8_extend_low_i8x16(w[2]),
        i16x8_extend_high_i8x16(w[2]),
        i16x8_extend_low_i8x16(w[3]),
        i16x8_extend_high_i8x16(w[3]),
    ]
}

/// # Safety
/// Every row `add` and `sub` name is in the table at `table`.
#[inline]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn threat_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    table: *const i8,
    add: &[u32],
    sub: &[u32],
) {
    // SAFETY: `base` and `dst` hold 64 `i16`s; each row 64 `i8`s (the caller).
    unsafe {
        let mut v = load(base.as_ptr());
        for &r in sub {
            let w = widen(table.add(r as usize * THREAT_OUT));
            for (a, x) in v.iter_mut().zip(w) {
                *a = i16x8_sub(*a, x);
            }
        }
        for &r in add {
            let w = widen(table.add(r as usize * THREAT_OUT));
            for (a, x) in v.iter_mut().zip(w) {
                *a = i16x8_add(*a, x);
            }
        }
        store(dst.as_mut_ptr(), v);
    }
}

/// # Safety
/// Every feature is a row at `rows`.
#[inline]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn i16_rows_into(
    dst: &mut [i16; THREAT_OUT],
    base: &[i16; THREAT_OUT],
    rows: *const [i16; THREAT_OUT],
    feats: &[u16],
) {
    // SAFETY: as documented; every buffer holds 64 `i16`s.
    unsafe {
        let mut v = load(base.as_ptr());
        for &f in feats {
            let w = load(rows.add(usize::from(f)) as *const i16);
            for (a, x) in v.iter_mut().zip(w) {
                *a = i16x8_add(*a, x);
            }
        }
        store(dst.as_mut_ptr(), v);
    }
}
