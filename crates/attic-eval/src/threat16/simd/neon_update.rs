//! ARM64 NEON accumulator row updates, wide-row screening, and row prefetching.
#![allow(clippy::needless_range_loop)]
use std::arch::aarch64::*;
use std::arch::asm;
use std::mem::MaybeUninit;

use super::super::model::{AlignedRow, FT_WIDTH, Model};
use super::RowLists;

const NARROW_UNITS: usize = 8; // 8 * 16 = 128B (exact Apple Silicon cache line)
const MAX_STACK_PTRS: usize = 128;

#[inline(always)]
unsafe fn prefetch_l1(ptr: *const i8) {
    unsafe {
        asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, readonly, preserves_flags))
    };
}

#[inline(always)]
pub fn prefetch_rows(table: *const i8, ids: &[u32]) {
    for &id in ids {
        unsafe {
            let row = table.add(id as usize * FT_WIDTH);
            for off in (0..512).step_by(128) {
                prefetch_l1(row.add(off));
            }
        }
    }
}

#[inline(always)]
unsafe fn apply_ptr_pairs_neon<const UNITS: usize>(
    tile: &mut [int16x8_t; 16],
    plus: &[*const i8],
    minus: &[*const i8],
    offset: usize,
) {
    // `prefetch_rows` warms `[0, 512)` ahead of time; prefetch `+512` (4 cache
    // lines ahead) during the first half to hide DRAM latency on `[512, 1024)`.
    let prefetch_next = offset + 512 < FT_WIDTH;
    let pairs = plus.len().min(minus.len());
    for i in 0..pairs {
        unsafe {
            let rp = (*plus.get_unchecked(i)).add(offset);
            let rm = (*minus.get_unchecked(i)).add(offset);
            if prefetch_next {
                prefetch_l1(rp.add(512));
                prefetch_l1(rm.add(512));
            }
            for j in 0..UNITS {
                let wp = vld1q_s8(rp.add(16 * j));
                let wm = vld1q_s8(rm.add(16 * j));
                let d_lo = vsubl_s8(vget_low_s8(wp), vget_low_s8(wm));
                let d_hi = vsubl_high_s8(wp, wm);
                tile[2 * j] = vaddq_s16(tile[2 * j], d_lo);
                tile[2 * j + 1] = vaddq_s16(tile[2 * j + 1], d_hi);
            }
        }
    }
    for &base in &plus[pairs..] {
        unsafe {
            let row = base.add(offset);
            if prefetch_next {
                prefetch_l1(row.add(512));
            }
            for j in 0..UNITS {
                let w = vld1q_s8(row.add(16 * j));
                tile[2 * j] = vaddw_s8(tile[2 * j], vget_low_s8(w));
                tile[2 * j + 1] = vaddw_high_s8(tile[2 * j + 1], w);
            }
        }
    }
    for &base in &minus[pairs..] {
        unsafe {
            let row = base.add(offset);
            if prefetch_next {
                prefetch_l1(row.add(512));
            }
            for j in 0..UNITS {
                let w = vld1q_s8(row.add(16 * j));
                tile[2 * j] = vsubw_s8(tile[2 * j], vget_low_s8(w));
                tile[2 * j + 1] = vsubw_high_s8(tile[2 * j + 1], w);
            }
        }
    }
}

#[inline(always)]
unsafe fn apply_narrow_neon<const UNITS: usize, const ADD: bool>(
    tile: &mut [int16x8_t; 16],
    table: *const i8,
    ids: &[u32],
    offset: usize,
) {
    let prefetch_next = offset + 512 < FT_WIDTH;
    for &id in ids {
        unsafe {
            let row = table.add(id as usize * FT_WIDTH + offset);
            if prefetch_next {
                prefetch_l1(row.add(512));
            }
            for j in 0..UNITS {
                let w = vld1q_s8(row.add(16 * j));
                let lo = vget_low_s8(w);
                tile[2 * j] = if ADD {
                    vaddw_s8(tile[2 * j], lo)
                } else {
                    vsubw_s8(tile[2 * j], lo)
                };
                tile[2 * j + 1] = if ADD {
                    vaddw_high_s8(tile[2 * j + 1], w)
                } else {
                    vsubw_high_s8(tile[2 * j + 1], w)
                };
            }
        }
    }
}

#[inline(always)]
unsafe fn apply_wide_neon<const UNITS: usize, const ADD: bool>(
    tile: &mut [int16x8_t; 16],
    rows: &[&AlignedRow],
    offset: usize,
) {
    for &row in rows {
        unsafe {
            let ptr = row.0.as_ptr().add(offset);
            for j in 0..(2 * UNITS) {
                let w = vld1q_s16(ptr.add(8 * j));
                tile[j] = if ADD {
                    vaddq_s16(tile[j], w)
                } else {
                    vsubq_s16(tile[j], w)
                };
            }
        }
    }
}

pub unsafe fn update_rows(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    const STEP: usize = 16 * NARROW_UNITS; // 128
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
            for &id in d.narrow_plus {
                plus_buf
                    .get_unchecked_mut(p)
                    .write(narrow.add(id as usize * FT_WIDTH));
                p += 1;
            }
            for &id in d.threat_plus {
                plus_buf
                    .get_unchecked_mut(p)
                    .write(threats.add(id as usize * FT_WIDTH));
                p += 1;
            }
            let mut m = 0usize;
            for &id in d.narrow_minus {
                minus_buf
                    .get_unchecked_mut(m)
                    .write(narrow.add(id as usize * FT_WIDTH));
                m += 1;
            }
            for &id in d.threat_minus {
                minus_buf
                    .get_unchecked_mut(m)
                    .write(threats.add(id as usize * FT_WIDTH));
                m += 1;
            }
            let plus = std::slice::from_raw_parts(plus_buf.as_ptr().cast::<*const i8>(), p);
            let minus = std::slice::from_raw_parts(minus_buf.as_ptr().cast::<*const i8>(), m);

            let mut off = 0;
            while off < FT_WIDTH {
                let base_ptr = base.0.as_ptr().add(off);
                let mut tile: [int16x8_t; 16] =
                    std::array::from_fn(|j| vld1q_s16(base_ptr.add(8 * j)));
                apply_ptr_pairs_neon::<NARROW_UNITS>(&mut tile, plus, minus, off);
                if has_wide {
                    apply_wide_neon::<NARROW_UNITS, true>(&mut tile, d.wide_plus, off);
                    apply_wide_neon::<NARROW_UNITS, false>(&mut tile, d.wide_minus, off);
                }
                let dst_ptr = dst.0.as_mut_ptr().add(off);
                for j in 0..(2 * NARROW_UNITS) {
                    vst1q_s16(dst_ptr.add(8 * j), tile[j]);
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
            let mut tile: [int16x8_t; 16] = std::array::from_fn(|j| vld1q_s16(base_ptr.add(8 * j)));
            apply_narrow_neon::<NARROW_UNITS, true>(&mut tile, narrow, d.narrow_plus, off);
            apply_narrow_neon::<NARROW_UNITS, false>(&mut tile, narrow, d.narrow_minus, off);
            if has_wide {
                apply_wide_neon::<NARROW_UNITS, true>(&mut tile, d.wide_plus, off);
                apply_wide_neon::<NARROW_UNITS, false>(&mut tile, d.wide_minus, off);
            }
            apply_narrow_neon::<NARROW_UNITS, true>(&mut tile, threats, d.threat_plus, off);
            apply_narrow_neon::<NARROW_UNITS, false>(&mut tile, threats, d.threat_minus, off);
            let dst_ptr = dst.0.as_mut_ptr().add(off);
            for j in 0..(2 * NARROW_UNITS) {
                vst1q_s16(dst_ptr.add(8 * j), tile[j]);
            }
        }
        off += STEP;
    }
}

pub unsafe fn has_wide_small(net: &Model, ids: &[u32]) -> bool {
    unsafe {
        let p = net.wide_ids.0.as_ptr();
        let w0 = vld1q_u32(p);
        let w1 = vld1q_u32(p.add(4));
        let w2 = vld1q_u32(p.add(8));
        let w3 = vld1q_u32(p.add(12));
        let mut hit = vdupq_n_u32(0);
        for &id in ids {
            let v = vdupq_n_u32(id);
            hit = vorrq_u32(
                hit,
                vorrq_u32(
                    vorrq_u32(vceqq_u32(w0, v), vceqq_u32(w1, v)),
                    vorrq_u32(vceqq_u32(w2, v), vceqq_u32(w3, v)),
                ),
            );
        }
        vmaxvq_u32(hit) != 0
    }
}
