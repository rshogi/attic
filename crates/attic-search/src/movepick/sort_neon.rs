//! Explicit ARM64 NEON rank-counting sort processing up to 32 elements per pass
//! over `keys[..m]` (8 `int32x4_t` keys + 8 `uint32x4_t` rank accumulators = 16 of
//! 32 NEON registers, zero spills, zero horizontal reductions, unchecked scatter).

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use attic_state::ExtMove;

use super::{INDEX_BITS, PAD_LANES, SCORE_BIAS, SCORE_BITS, SORT_CAPACITY};

#[repr(C, align(16))]
struct AlignedRanks([u32; 32]);

/// Returns `false` if any score falls outside the packed-key window.
#[target_feature(enable = "neon")]
pub(super) unsafe fn stable_sort_desc_neon(
    a: &mut [ExtMove],
    keys: &mut [i32; SORT_CAPACITY + PAD_LANES],
    copy: &mut [ExtMove; SORT_CAPACITY],
) -> bool {
    let m = a.len();
    let a_ptr = a.as_mut_ptr();
    let kp = keys.as_mut_ptr();
    let cp = copy.as_mut_ptr();

    let mut out_of_window = 0u32;
    let mut i = 0usize;
    while i < m {
        unsafe {
            let e = *a_ptr.add(i);
            let score = e.value.wrapping_add(SCORE_BIAS) as u32;
            out_of_window |= score >> SCORE_BITS;
            *kp.add(i) = ((score << INDEX_BITS) | ((1 << INDEX_BITS) - 1 - i as u32)) as i32;
            *cp.add(i) = e;
        }
        i += 1;
    }
    if out_of_window != 0 {
        return false;
    }

    let zero = vdupq_n_u32(0);
    let mut ranks = MaybeUninit::<AlignedRanks>::uninit();
    let r_u32 = ranks.as_mut_ptr().cast::<u32>();
    let mut block = 0usize;

    // 32 elements per pass: 8 `mine` + 8 `rank` = 16 NEON regs (v0..v15), zero spills.
    while block + 16 < m {
        unsafe {
            let m0 = vld1q_s32(kp.add(block));
            let m1 = vld1q_s32(kp.add(block + 4));
            let m2 = vld1q_s32(kp.add(block + 8));
            let m3 = vld1q_s32(kp.add(block + 12));
            let m4 = vld1q_s32(kp.add(block + 16));
            let m5 = vld1q_s32(kp.add(block + 20));
            let m6 = vld1q_s32(kp.add(block + 24));
            let m7 = vld1q_s32(kp.add(block + 28));
            let (mut r0, mut r1, mut r2, mut r3) = (zero, zero, zero, zero);
            let (mut r4, mut r5, mut r6, mut r7) = (zero, zero, zero, zero);
            let mut j = 0usize;
            while j < m {
                let o = vdupq_n_s32(*kp.add(j));
                r0 = vsubq_u32(r0, vcgtq_s32(o, m0));
                r1 = vsubq_u32(r1, vcgtq_s32(o, m1));
                r2 = vsubq_u32(r2, vcgtq_s32(o, m2));
                r3 = vsubq_u32(r3, vcgtq_s32(o, m3));
                r4 = vsubq_u32(r4, vcgtq_s32(o, m4));
                r5 = vsubq_u32(r5, vcgtq_s32(o, m5));
                r6 = vsubq_u32(r6, vcgtq_s32(o, m6));
                r7 = vsubq_u32(r7, vcgtq_s32(o, m7));
                j += 1;
            }
            vst1q_u32(r_u32, r0);
            vst1q_u32(r_u32.add(4), r1);
            vst1q_u32(r_u32.add(8), r2);
            vst1q_u32(r_u32.add(12), r3);
            vst1q_u32(r_u32.add(16), r4);
            vst1q_u32(r_u32.add(20), r5);
            vst1q_u32(r_u32.add(24), r6);
            vst1q_u32(r_u32.add(28), r7);
            let rem = (m - block).min(32);
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
        block += 32;
    }

    if block + 8 < m {
        unsafe {
            let m0 = vld1q_s32(kp.add(block));
            let m1 = vld1q_s32(kp.add(block + 4));
            let m2 = vld1q_s32(kp.add(block + 8));
            let m3 = vld1q_s32(kp.add(block + 12));
            let (mut r0, mut r1, mut r2, mut r3) = (zero, zero, zero, zero);
            let mut j = 0usize;
            while j < m {
                let o = vdupq_n_s32(*kp.add(j));
                r0 = vsubq_u32(r0, vcgtq_s32(o, m0));
                r1 = vsubq_u32(r1, vcgtq_s32(o, m1));
                r2 = vsubq_u32(r2, vcgtq_s32(o, m2));
                r3 = vsubq_u32(r3, vcgtq_s32(o, m3));
                j += 1;
            }
            vst1q_u32(r_u32, r0);
            vst1q_u32(r_u32.add(4), r1);
            vst1q_u32(r_u32.add(8), r2);
            vst1q_u32(r_u32.add(12), r3);
            let rem = m - block;
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
        return true;
    }

    if block < m {
        unsafe {
            let m0 = vld1q_s32(kp.add(block));
            let m1 = vld1q_s32(kp.add(block + 4));
            let (mut r0, mut r1) = (zero, zero);
            let mut j = 0usize;
            while j < m {
                let o = vdupq_n_s32(*kp.add(j));
                r0 = vsubq_u32(r0, vcgtq_s32(o, m0));
                r1 = vsubq_u32(r1, vcgtq_s32(o, m1));
                j += 1;
            }
            vst1q_u32(r_u32, r0);
            vst1q_u32(r_u32.add(4), r1);
            let rem = m - block;
            for lane in 0..rem {
                let dst = *r_u32.add(lane) as usize;
                *a_ptr.add(dst) = *cp.add(block + lane);
            }
        }
    }

    true
}
