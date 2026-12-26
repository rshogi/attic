//! AVX2 accumulator row updates, wide-row screening, and row prefetching.
#![allow(clippy::needless_range_loop)]
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::super::model::{AlignedRow, FT_WIDTH, Model};
use super::RowLists;

const NARROW_LANES: usize = 8; // 8 * 16 = 128B (2x 64B cache lines, divides 1024 evenly)
const MAX_STACK_PTRS: usize = 128;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn apply_ptr_pairs_avx2<const LANES: usize>(
    tile: &mut [__m256i; LANES],
    plus: &[*const i8],
    minus: &[*const i8],
    offset: usize,
) {
    let pairs = plus.len().min(minus.len());
    for i in 0..pairs {
        unsafe {
            let rp = (*plus.get_unchecked(i)).add(offset);
            let rm = (*minus.get_unchecked(i)).add(offset);
            for (j, t) in tile.iter_mut().enumerate() {
                let wp = _mm256_cvtepi8_epi16(_mm_loadu_si128(rp.add(16 * j).cast()));
                let wm = _mm256_cvtepi8_epi16(_mm_loadu_si128(rm.add(16 * j).cast()));
                *t = _mm256_add_epi16(*t, _mm256_sub_epi16(wp, wm));
            }
        }
    }
    for &base in &plus[pairs..] {
        unsafe {
            let row = base.add(offset);
            for (j, t) in tile.iter_mut().enumerate() {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * j).cast()));
                *t = _mm256_add_epi16(*t, w);
            }
        }
    }
    for &base in &minus[pairs..] {
        unsafe {
            let row = base.add(offset);
            for (j, t) in tile.iter_mut().enumerate() {
                let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * j).cast()));
                *t = _mm256_sub_epi16(*t, w);
            }
        }
    }
}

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

/// # Safety
/// Caller must ensure AVX2 is available and all row ids in `d` are in bounds.
#[target_feature(enable = "avx2")]
pub unsafe fn update_rows(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    const STEP: usize = 16 * NARROW_LANES; // 128
    let narrow = net.narrow.as_ptr();
    let threats = net.threats.as_ptr();
    let n_plus = d.narrow_plus.len() + d.threat_plus.len();
    let n_minus = d.narrow_minus.len() + d.threat_minus.len();
    let has_wide = !d.wide_plus.is_empty() || !d.wide_minus.is_empty();

    if n_plus <= MAX_STACK_PTRS && n_minus <= MAX_STACK_PTRS {
        let mut plus_buf = [MaybeUninit::<*const i8>::uninit(); MAX_STACK_PTRS];
        let mut minus_buf = [MaybeUninit::<*const i8>::uninit(); MAX_STACK_PTRS];
        unsafe {
            let mut p = 0usize;
            for &id in d.threat_plus {
                plus_buf
                    .get_unchecked_mut(p)
                    .write(threats.add(id as usize * FT_WIDTH));
                p += 1;
            }
            for &id in d.narrow_plus {
                plus_buf
                    .get_unchecked_mut(p)
                    .write(narrow.add(id as usize * FT_WIDTH));
                p += 1;
            }
            let mut m = 0usize;
            for &id in d.threat_minus {
                minus_buf
                    .get_unchecked_mut(m)
                    .write(threats.add(id as usize * FT_WIDTH));
                m += 1;
            }
            for &id in d.narrow_minus {
                minus_buf
                    .get_unchecked_mut(m)
                    .write(narrow.add(id as usize * FT_WIDTH));
                m += 1;
            }
            let plus = std::slice::from_raw_parts(plus_buf.as_ptr().cast::<*const i8>(), p);
            let minus = std::slice::from_raw_parts(minus_buf.as_ptr().cast::<*const i8>(), m);

            let mut off = 0;
            while off < FT_WIDTH {
                let base_ptr = base.0.as_ptr().add(off);
                let mut tile: [__m256i; NARROW_LANES] =
                    std::array::from_fn(|j| _mm256_load_si256(base_ptr.add(16 * j).cast()));
                apply_ptr_pairs_avx2::<NARROW_LANES>(&mut tile, plus, minus, off);
                if has_wide {
                    apply_wide_avx2::<NARROW_LANES, true>(&mut tile, d.wide_plus, off);
                    apply_wide_avx2::<NARROW_LANES, false>(&mut tile, d.wide_minus, off);
                }
                let dst_ptr = dst.0.as_mut_ptr().add(off);
                for (j, &t) in tile.iter().enumerate() {
                    _mm256_store_si256(dst_ptr.add(16 * j).cast(), t);
                }
                off += STEP;
            }
        }
        return;
    }

    let mut off = 0;
    while off < FT_WIDTH {
        unsafe {
            let base_ptr = base.0.as_ptr().add(off);
            let mut tile: [__m256i; NARROW_LANES] =
                std::array::from_fn(|j| _mm256_load_si256(base_ptr.add(16 * j).cast()));
            apply_narrow_avx2::<NARROW_LANES, true>(&mut tile, threats, d.threat_plus, off);
            apply_narrow_avx2::<NARROW_LANES, false>(&mut tile, threats, d.threat_minus, off);
            apply_narrow_avx2::<NARROW_LANES, true>(&mut tile, narrow, d.narrow_plus, off);
            apply_narrow_avx2::<NARROW_LANES, false>(&mut tile, narrow, d.narrow_minus, off);
            if has_wide {
                apply_wide_avx2::<NARROW_LANES, true>(&mut tile, d.wide_plus, off);
                apply_wide_avx2::<NARROW_LANES, false>(&mut tile, d.wide_minus, off);
            }
            let dst_ptr = dst.0.as_mut_ptr().add(off);
            for (j, &t) in tile.iter().enumerate() {
                _mm256_store_si256(dst_ptr.add(16 * j).cast(), t);
            }
        }
        off += STEP;
    }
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
