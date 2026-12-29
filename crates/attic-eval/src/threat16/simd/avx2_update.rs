//! AVX2 accumulator row updates, wide-row screening, and row prefetching.

use std::arch::x86_64::*;

use super::super::model::{AlignedRow, FT_WIDTH, Model};
use super::RowLists;

const NARROW_LANES: usize = 12;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn apply_narrow_avx2<const LANES: usize, const ADD: bool>(
    tile: &mut [__m256i; LANES],
    table: *const i8,
    ids: &[u32],
    offset: usize,
) {
    for &id in ids {
        unsafe {
            let row = table.add(id as usize * FT_WIDTH + offset);
            for (j, t) in tile.iter_mut().enumerate() {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * j).cast()));
                *t = if ADD {
                    _mm256_add_epi16(*t, w)
                } else {
                    _mm256_sub_epi16(*t, w)
                };
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn apply_wide_avx2<const LANES: usize, const ADD: bool>(
    tile: &mut [__m256i; LANES],
    rows: &[&AlignedRow],
    offset: usize,
) {
    for &row in rows {
        unsafe {
            let ptr = row.0.as_ptr().add(offset);
            for (j, t) in tile.iter_mut().enumerate() {
                let w = _mm256_load_si256(ptr.add(16 * j).cast());
                *t = if ADD {
                    _mm256_add_epi16(*t, w)
                } else {
                    _mm256_sub_epi16(*t, w)
                };
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn update_chunk_avx2<const LANES: usize>(
    net: &Model,
    base: &AlignedRow,
    dst: &mut AlignedRow,
    d: &RowLists<'_>,
    start: usize,
) {
    let mut tile = [_mm256_setzero_si256(); LANES];
    unsafe {
        let base_ptr = base.0.as_ptr().add(start);
        for (j, t) in tile.iter_mut().enumerate() {
            *t = _mm256_load_si256(base_ptr.add(16 * j).cast());
        }
        let threats = net.threats.as_ptr();
        let narrow = net.narrow.as_ptr();
        apply_narrow_avx2::<LANES, true>(&mut tile, threats, d.threat_plus, start);
        apply_narrow_avx2::<LANES, false>(&mut tile, threats, d.threat_minus, start);
        apply_narrow_avx2::<LANES, true>(&mut tile, narrow, d.narrow_plus, start);
        apply_narrow_avx2::<LANES, false>(&mut tile, narrow, d.narrow_minus, start);
        if !d.wide_plus.is_empty() || !d.wide_minus.is_empty() {
            apply_wide_avx2::<LANES, true>(&mut tile, d.wide_plus, start);
            apply_wide_avx2::<LANES, false>(&mut tile, d.wide_minus, start);
        }
        let dst_ptr = dst.0.as_mut_ptr().add(start);
        for (j, &t) in tile.iter().enumerate() {
            _mm256_store_si256(dst_ptr.add(16 * j).cast(), t);
        }
    }
}

/// # Safety
/// Caller must ensure AVX2 is available and all row ids in `d` are in bounds.
#[target_feature(enable = "avx2")]
pub unsafe fn update_rows(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    const STEP: usize = 16 * NARROW_LANES; // 192
    const FULL: usize = (FT_WIDTH / STEP) * STEP; // 960
    const REM_LANES: usize = (FT_WIDTH - FULL) / 16; // 4
    let mut off = 0;
    while off < FULL {
        unsafe { update_chunk_avx2::<NARROW_LANES>(net, base, dst, d, off) };
        off += STEP;
    }
    unsafe { update_chunk_avx2::<REM_LANES>(net, base, dst, d, FULL) };
}

/// # Safety
/// Caller must ensure AVX2 is available and `net.wide_count <= 16`.
#[target_feature(enable = "avx2")]
pub unsafe fn has_wide_small(net: &Model, ids: &[u32]) -> bool {
    unsafe {
        let w0 = _mm256_load_si256(net.wide_ids.0.as_ptr().cast());
        let w1 = _mm256_load_si256(net.wide_ids.0.as_ptr().add(8).cast());
        let mut hit = _mm256_setzero_si256();
        for &id in ids {
            let v = _mm256_set1_epi32(id as i32);
            hit = _mm256_or_si256(
                hit,
                _mm256_or_si256(_mm256_cmpeq_epi32(w0, v), _mm256_cmpeq_epi32(w1, v)),
            );
        }
        _mm256_testz_si256(hit, hit) == 0
    }
}

/// Prefetch narrow/threat rows at 512-byte stride, matching `evaluate.cpp`.
#[inline]
pub fn prefetch_rows(table: *const i8, ids: &[u32]) {
    for &id in ids {
        let base = table.wrapping_add(id as usize * FT_WIDTH);
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(base);
            _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add(512));
        }
    }
}
