//! The NEON kernels.

use std::arch::aarch64::*;

use super::{FT_CLAMP, FT_MS, NNZ_LUT, THREAT_OUT};

/// See [`super::transform_nnz`]. `vqdmulh(lo << 4, hi << 1)` is
/// `(2 * 16 lo * 2 hi) >> 16 = (lo * hi) >> 10` exactly: both factors are
/// non-negative and below `2^15`, so it never saturates.
///
/// # Safety
/// The CPU must have NEON, and the bounds [`super::transform_nnz`] asserts must
/// hold.
#[target_feature(enable = "neon")]
pub(super) unsafe fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    mut len: usize,
    mut base: u16,
) -> usize {
    let half = a.len() / 2;
    let (top, zero) = (vdupq_n_s16(FT_CLAMP), vdupq_n_s16(0));
    let bits: uint32x4_t = vcombine_u32(vcreate_u32(1 | (2 << 32)), vcreate_u32(4 | (8 << 32)));
    let (ap, op, ip) = (a.as_ptr(), out.as_mut_ptr(), nnz.as_mut_ptr());
    let t_half = THREAT_OUT / 2;
    let mut j = 0;
    while j < half {
        // SAFETY: `j + 16 <= half`, so the loads stay inside `a` (and the threat
        // ones below 64) and the stores inside `out`; the index store ends at
        // `len + 8 <= nnz.len()` (the caller's bound, `len` growing by at most
        // eight per step).
        unsafe {
            let product = |k: usize| {
                let mut lo = vld1q_s16(ap.add(k));
                let mut hi = vld1q_s16(ap.add(half + k));
                if let Some(t) = thr
                    && k < t_half
                {
                    let tp = t.as_ptr();
                    lo = vaddq_s16(lo, vshlq_n_s16::<3>(vld1q_s16(tp.add(k))));
                    hi = vaddq_s16(hi, vshlq_n_s16::<3>(vld1q_s16(tp.add(t_half + k))));
                }
                let lo = vshlq_n_s16::<4>(vmaxq_s16(vminq_s16(lo, top), zero));
                let hi = vshlq_n_s16::<1>(vmaxq_s16(vminq_s16(hi, top), zero));
                vqdmulhq_s16(lo, hi)
            };
            let (v0, v1) = (product(j), product(j + 8));
            vst1q_s16(op.add(j), v0);
            vst1q_s16(op.add(j + 8), v1);
            let (w0, w1) = (vreinterpretq_u32_s16(v0), vreinterpretq_u32_s16(v1));
            let mask = vaddvq_u32(vandq_u32(vtstq_u32(w0, w0), bits))
                | (vaddvq_u32(vandq_u32(vtstq_u32(w1, w1), bits)) << 4);
            let slots = vaddq_u16(
                vld1q_u16(NNZ_LUT[mask as usize].as_ptr()),
                vdupq_n_u16(base),
            );
            vst1q_u16(ip.add(len), slots);
            len += mask.count_ones() as usize;
        }
        base += 8;
        j += 16;
    }
    len
}

/// See [`super::first_layer`]; `N = 16`. A pair's 32 weights are two
/// de-interleaving loads (each eight outputs' first and second weights), and
/// eight widening multiply-adds by the pair's two inputs.
///
/// # Safety
/// The CPU must have NEON; `N == 16`; `w` must hold `x.len() / 2 * 32` weights and
/// every entry of `nnz` must be below `x.len() / 2` (see [`super::first_layer`]).
#[target_feature(enable = "neon")]
pub(super) unsafe fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let (xp, wp, bp) = (x.as_ptr(), w.as_ptr(), bias.as_ptr());
    // SAFETY: `bias` and `out` hold 16 `i32`s; every listed pair `p` is below
    // `x.len() / 2` and its 32 weights are inside `w` (the caller's bounds).
    unsafe {
        let mut acc: [int32x4_t; 4] =
            std::array::from_fn(|k| vshlq_n_s32::<{ FT_MS as i32 }>(vld1q_s32(bp.add(4 * k))));
        for &p in nnz {
            let p = usize::from(p);
            let (x0, x1) = (*xp.add(2 * p), *xp.add(2 * p + 1));
            let lo = vld2q_s16(wp.add(p * 32));
            let hi = vld2q_s16(wp.add(p * 32 + 16));
            acc[0] = vmlal_n_s16(acc[0], vget_low_s16(lo.0), x0);
            acc[1] = vmlal_high_n_s16(acc[1], lo.0, x0);
            acc[2] = vmlal_n_s16(acc[2], vget_low_s16(hi.0), x0);
            acc[3] = vmlal_high_n_s16(acc[3], hi.0, x0);
            acc[0] = vmlal_n_s16(acc[0], vget_low_s16(lo.1), x1);
            acc[1] = vmlal_high_n_s16(acc[1], lo.1, x1);
            acc[2] = vmlal_n_s16(acc[2], vget_low_s16(hi.1), x1);
            acc[3] = vmlal_high_n_s16(acc[3], hi.1, x1);
        }
        for (k, a) in acc.into_iter().enumerate() {
            vst1q_s32(
                out.as_mut_ptr().add(4 * k),
                vshrq_n_s32::<{ FT_MS as i32 }>(a),
            );
        }
    }
}
