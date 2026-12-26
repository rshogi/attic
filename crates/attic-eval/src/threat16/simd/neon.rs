//! ARM64 NEON kernels for HalfKaHmMerged + Full Threat DenseConcat 1024x16x64.
#![allow(clippy::needless_range_loop)]
use std::arch::aarch64::*;
use std::arch::asm;
use std::mem::MaybeUninit;

use super::super::model::{
    AlignedRow, CONCAT_DIM, FT_WIDTH, HALF_FT, Head, L1_GROUPS, L1_OUT, L2_IN, L2_OUT, Model,
    SPARSE_BLOCKS,
};
use super::{LocalSparse, NNZ_OFFSETS, RowLists};

const NARROW_UNITS: usize = 8;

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
unsafe fn apply_narrow_neon<const UNITS: usize, const ADD: bool>(
    tile: &mut [int16x8_t],
    table: *const i8,
    ids: &[u32],
    offset: usize,
) {
    let prefetch_next = offset + 16 * UNITS < FT_WIDTH;
    for &id in ids {
        unsafe {
            let row = table.add(id as usize * FT_WIDTH + offset);
            if prefetch_next {
                prefetch_l1(row.add(16 * UNITS));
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
    tile: &mut [int16x8_t],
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

#[inline(always)]
unsafe fn update_chunk_neon<const UNITS: usize>(
    net: &Model,
    base: &AlignedRow,
    dst: &mut AlignedRow,
    d: &RowLists<'_>,
    start: usize,
) {
    unsafe {
        let base_ptr = base.0.as_ptr().add(start);
        let mut tile: [int16x8_t; 16] = std::array::from_fn(|j| vld1q_s16(base_ptr.add(8 * j)));
        let tile = &mut tile[..2 * UNITS];
        let narrow = net.narrow.as_ptr();
        let threats = net.threats.as_ptr();
        apply_narrow_neon::<UNITS, true>(tile, narrow, d.narrow_plus, start);
        apply_narrow_neon::<UNITS, false>(tile, narrow, d.narrow_minus, start);
        if !d.wide_plus.is_empty() || !d.wide_minus.is_empty() {
            apply_wide_neon::<UNITS, true>(tile, d.wide_plus, start);
            apply_wide_neon::<UNITS, false>(tile, d.wide_minus, start);
        }
        apply_narrow_neon::<UNITS, true>(tile, threats, d.threat_plus, start);
        apply_narrow_neon::<UNITS, false>(tile, threats, d.threat_minus, start);
        let dst_ptr = dst.0.as_mut_ptr().add(start);
        for (j, &t) in tile.iter().enumerate() {
            vst1q_s16(dst_ptr.add(8 * j), t);
        }
    }
}

pub unsafe fn update_rows(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    const STEP: usize = 16 * NARROW_UNITS; // 128
    let mut off = 0;
    while off < FT_WIDTH {
        unsafe { update_chunk_neon::<NARROW_UNITS>(net, base, dst, d, off) };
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

#[inline(always)]
unsafe fn dot4(acc: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    unsafe {
        #[cfg(target_feature = "dotprod")]
        {
            vdotq_s32(acc, w, x)
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            let lo = vmull_s8(vget_low_s8(w), vget_low_s8(x));
            let hi = vmull_high_s8(w, x);
            vpadalq_s16(acc, vpaddq_s16(lo, hi))
        }
    }
}

#[inline(always)]
unsafe fn activate16(
    a0: int32x4_t,
    a1: int32x4_t,
    a2: int32x4_t,
    a3: int32x4_t,
) -> (int8x16_t, int8x16_t) {
    unsafe {
        let lo = vcombine_s16(vqmovn_s32(a0), vqmovn_s32(a1));
        let hi = vcombine_s16(vqmovn_s32(a2), vqmovn_s32(a3));
        let sq = vcombine_s8(
            vqshrn_n_s16::<4>(vqdmulhq_s16(lo, lo)),
            vqshrn_n_s16::<4>(vqdmulhq_s16(hi, hi)),
        );
        let lin = vmaxq_s8(
            vdupq_n_s8(0),
            vcombine_s8(vqshrn_n_s16::<6>(lo), vqshrn_n_s16::<6>(hi)),
        );
        (sq, lin)
    }
}

#[cold]
#[inline(never)]
unsafe fn observe_sparse(h: &Head, work: &mut LocalSparse, words: &[u32; L1_GROUPS]) {
    unsafe {
        let src = words.as_ptr().cast::<u8>();
        let one = vdupq_n_u8(1);
        for j in (0..HALF_FT).step_by(16) {
            let s0 = vminq_u8(vld1q_u8(src.add(j)), one);
            let s1 = vminq_u8(vld1q_u8(src.add(HALF_FT + j)), one);
            let seen = vaddq_u8(s0, s1);
            let dst = work.seen.as_mut_ptr().add(j);
            vst1q_u8(dst, vaddq_u8(vld1q_u8(dst), seen));
        }
        if !work.calls.is_multiple_of(32 * 32) {
            return;
        }
        for block in 0..SPARSE_BLOCKS {
            let perm = &mut work.index[block * 16..(block + 1) * 16];
            let freq = &mut work.seen[block * 16..(block + 1) * 16];
            let mut order = [0u8; 16];
            let mut n = 0usize;
            let mut left = 0xffffu32;
            for bound in [1u8, 4, 16, 32, 52, 64, 65] {
                let mut m = 0u32;
                for (i, &f) in freq.iter().enumerate() {
                    m |= u32::from(f < bound) << i;
                }
                let mut bits = m & left;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    order[n] = perm[bit];
                    n += 1;
                }
                left &= !m;
            }
            perm.copy_from_slice(&order);
            freq.fill(0);

            for side in [0, HALF_FT] {
                for j in (0..16).step_by(4) {
                    let col = |k: usize| {
                        vld1q_s8(
                            h.block_columns[side + 16 * block + usize::from(order[j + k])].as_ptr(),
                        )
                    };
                    let (a, b, c, d) = (col(0), col(1), col(2), col(3));
                    let ab0 = vreinterpretq_s16_s8(vzip1q_s8(a, b));
                    let ab1 = vreinterpretq_s16_s8(vzip2q_s8(a, b));
                    let cd0 = vreinterpretq_s16_s8(vzip1q_s8(c, d));
                    let cd1 = vreinterpretq_s16_s8(vzip2q_s8(c, d));
                    let dst = work
                        .weights
                        .as_mut_ptr()
                        .add((side + 16 * block + j) * L1_OUT);
                    vst1q_s8(dst, vreinterpretq_s8_s16(vzip1q_s16(ab0, cd0)));
                    vst1q_s8(dst.add(16), vreinterpretq_s8_s16(vzip2q_s16(ab0, cd0)));
                    vst1q_s8(dst.add(32), vreinterpretq_s8_s16(vzip1q_s16(ab1, cd1)));
                    vst1q_s8(dst.add(48), vreinterpretq_s8_s16(vzip2q_s16(ab1, cd1)));
                }
            }
        }
    }
}

pub unsafe fn sparse_forward(
    h: &Head,
    work: &mut LocalSparse,
    us: &AlignedRow,
    them: &AlignedRow,
    scale: i32,
) -> i32 {
    const BITS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    let mut words = MaybeUninit::<[u32; L1_GROUPS]>::uninit();
    let mut ids = MaybeUninit::<[u16; L1_GROUPS + 8]>::uninit();
    let mut count = 0usize;

    unsafe {
        let words_ptr = words.as_mut_ptr().cast::<u32>();
        let ids_ptr = ids.as_mut_ptr().cast::<u16>();
        let zero = vdupq_n_s8(0);
        let bits = vld1q_u16(BITS.as_ptr());
        let eight = vdupq_n_u16(8);
        let mut start = vdupq_n_u16(0);
        let mut dst = words_ptr.cast::<u8>();

        for row in [us, them] {
            let v = row.0.as_ptr();
            for off in (0..HALF_FT).step_by(32) {
                let block = |k: usize| {
                    let a = vmaxq_s8(
                        zero,
                        vcombine_s8(
                            vqmovn_s16(vld1q_s16(v.add(k))),
                            vqmovn_s16(vld1q_s16(v.add(k + 8))),
                        ),
                    );
                    let b = vcombine_s8(
                        vqmovn_s16(vld1q_s16(v.add(k + HALF_FT))),
                        vqmovn_s16(vld1q_s16(v.add(k + HALF_FT + 8))),
                    );
                    let raw = vcombine_u8(
                        vqshrun_n_s16::<7>(vmull_s8(vget_low_s8(a), vget_low_s8(b))),
                        vqshrun_n_s16::<7>(vmull_high_s8(a, b)),
                    );
                    vqtbl1q_u8(raw, vld1q_u8(work.index.as_ptr().add(k)))
                };
                let x0 = block(off);
                let x1 = block(off + 16);
                vst1q_u8(dst, x0);
                vst1q_u8(dst.add(16), x1);
                dst = dst.add(32);

                let n0 = vreinterpretq_u16_u32(vtstq_u32(
                    vreinterpretq_u32_u8(x0),
                    vreinterpretq_u32_u8(x0),
                ));
                let n1 = vreinterpretq_u16_u32(vtstq_u32(
                    vreinterpretq_u32_u8(x1),
                    vreinterpretq_u32_u8(x1),
                ));
                let mask = vaddvq_u16(vandq_u16(vuzp1q_u16(n0, n1), bits)) as usize;
                vst1q_u16(
                    ids_ptr.add(count),
                    vaddq_u16(vld1q_u16(NNZ_OFFSETS[mask].as_ptr()), start),
                );
                count += mask.count_ones() as usize;
                start = vaddq_u16(start, eight);
            }
        }

        let mut sums0: [int32x4_t; L1_OUT / 4] =
            std::array::from_fn(|r| vld1q_s32(h.b1.as_ptr().add(4 * r)));
        let mut sums1 = [vdupq_n_s32(0); L1_OUT / 4];

        let mut j = 0usize;
        while j + 1 < count {
            let idx0 = usize::from(*ids_ptr.add(j));
            let idx1 = usize::from(*ids_ptr.add(j + 1));
            let x0 = vreinterpretq_s8_u32(vld1q_dup_u32(words_ptr.add(idx0)));
            let x1 = vreinterpretq_s8_u32(vld1q_dup_u32(words_ptr.add(idx1)));
            let w0 = work.weights.as_ptr().add(idx0 * (4 * L1_OUT));
            let w1 = work.weights.as_ptr().add(idx1 * (4 * L1_OUT));
            for r in 0..(L1_OUT / 4) {
                sums0[r] = dot4(sums0[r], vld1q_s8(w0.add(16 * r)), x0);
                sums1[r] = dot4(sums1[r], vld1q_s8(w1.add(16 * r)), x1);
            }
            j += 2;
        }
        if j < count {
            let idx = usize::from(*ids_ptr.add(j));
            let x = vreinterpretq_s8_u32(vld1q_dup_u32(words_ptr.add(idx)));
            let w = work.weights.as_ptr().add(idx * (4 * L1_OUT));
            for r in 0..(L1_OUT / 4) {
                sums0[r] = dot4(sums0[r], vld1q_s8(w.add(16 * r)), x);
            }
        }

        for r in 0..(L1_OUT / 4) {
            sums0[r] = vaddq_s32(sums0[r], sums1[r]);
        }

        work.calls = work.calls.wrapping_add(1);
        if work.calls.is_multiple_of(32) {
            observe_sparse(h, work, words.assume_init_ref());
        }

        // Fused L1 activation -> L2 -> L2 activation -> L3.
        let mut concat = [vdupq_n_s8(0); CONCAT_DIM / 16];
        let (c0, c1) = activate16(sums0[0], sums0[1], sums0[2], sums0[3]);
        concat[0] = c0;
        concat[1] = c1;

        let mut acc: [int32x4_t; L2_OUT / 4] =
            std::array::from_fn(|r| vld1q_s32(h.b2.as_ptr().add(4 * r)));
        for q in 0..(L2_IN / 16) {
            let v = vreinterpretq_s32_s8(concat[q]);
            let w = h.w2.as_ptr().add(q * 16 * L2_OUT);
            let x_lanes = [
                vreinterpretq_s8_s32(vdupq_laneq_s32::<0>(v)),
                vreinterpretq_s8_s32(vdupq_laneq_s32::<1>(v)),
                vreinterpretq_s8_s32(vdupq_laneq_s32::<2>(v)),
                vreinterpretq_s8_s32(vdupq_laneq_s32::<3>(v)),
            ];
            for (k, &xk) in x_lanes.iter().enumerate() {
                let wk = w.add(k * 4 * L2_OUT);
                for r in 0..(L2_OUT / 4) {
                    acc[r] = dot4(acc[r], vld1q_s8(wk.add(16 * r)), xk);
                }
            }
        }

        const R2: usize = L2_OUT / 16;
        for r in 0..R2 {
            let (sq, lin) = activate16(acc[4 * r], acc[4 * r + 1], acc[4 * r + 2], acc[4 * r + 3]);
            concat[2 + r] = sq;
            concat[2 + R2 + r] = lin;
        }

        let mut dots = [vdupq_n_s32(0); 2];
        for (i, &c) in concat.iter().enumerate() {
            dots[i & 1] = dot4(dots[i & 1], vld1q_s8(h.w3.as_ptr().add(16 * i)), c);
        }
        let skip = (vgetq_lane_s32::<2>(sums0[3]) as u32)
            .wrapping_sub(vgetq_lane_s32::<3>(sums0[3]) as u32);
        let score = (h.b3 as u32)
            .wrapping_add(skip)
            .wrapping_add(vaddvq_s32(vaddq_s32(dots[0], dots[1])) as u32)
            as i32;
        if scale == 28 {
            score / 28
        } else {
            score / scale
        }
    }
}
