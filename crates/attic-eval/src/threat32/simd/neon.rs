//! NEON kernels (Apple Silicon and other `aarch64` CPUs). The dense layers and the
//! output dot product use `sdot` and need `dotprod`. See the parent module for why each
//! is bit-exact.

use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use super::super::model::{Dense, WIDTH};
use super::{Delta, NNZ_LUT};

/// `i16` columns an update keeps in registers at once: sixteen `q` accumulators.
const CHUNK: usize = 128;
const REGS: usize = CHUNK / 8;

#[inline(always)]
unsafe fn prefetch_l1(ptr: *const i8) {
    // SAFETY: `prfm pldl1keep` is a non-faulting architectural cache hint.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, preserves_flags, readonly),
        );
    }
}

/// 差分の進行度を計算する前に各行の先頭だけ先読みする。
#[inline(always)]
pub(super) fn prefetch_chunk(p16: *const i16, p8: *const i8, d: &Delta, c: usize) {
    #[cfg(target_vendor = "apple")]
    const LINE: usize = 128;
    #[cfg(not(target_vendor = "apple"))]
    const LINE: usize = 64;

    for &r in d.add_primary.iter().chain(d.sub_primary) {
        let row = p16.wrapping_add(r as usize * WIDTH + c).cast::<i8>();
        for off in (0..CHUNK * 2).step_by(LINE) {
            unsafe { prefetch_l1(row.wrapping_add(off)) };
        }
    }
    for &r in d.add_aux.iter().chain(d.sub_aux) {
        let row = p8.wrapping_add(r as usize * WIDTH + c);
        for off in (0..CHUNK).step_by(LINE) {
            unsafe { prefetch_l1(row.wrapping_add(off)) };
        }
    }
}

/// `dst = src + Σ added rows - Σ subtracted rows`, chunk by chunk: each 128 columns are
/// loaded once, take every row, and are stored once. The `i8` rows are widened by
/// `saddw` / `ssubw` on the way in.
///
/// # Safety
/// The CPU must have NEON, and every row of `d` must lie inside its table.
#[target_feature(enable = "neon")]
pub(super) unsafe fn update(
    dst: &mut [i16; WIDTH],
    src: &[i16; WIDTH],
    primary: &[i16],
    aux: &[i8],
    d: &Delta,
) {
    let (out, inp) = (dst.as_mut_ptr(), src.as_ptr());
    let (p16, p8) = (primary.as_ptr(), aux.as_ptr());
    for c in (0..WIDTH).step_by(CHUNK) {
        // SAFETY (every block below): `c + CHUNK <= WIDTH`, so each access stays inside
        // `src`, `dst` or a row of `WIDTH` columns, which the caller guarantees is
        // inside its table. NEON loads and stores need no alignment beyond the
        // element's.
        unsafe {
            let mut acc: [int16x8_t; REGS] = std::array::from_fn(|k| vld1q_s16(inp.add(c + 8 * k)));
            for &r in d.add_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = vaddq_s16(*a, vld1q_s16(row.add(8 * k)));
                }
            }
            for &r in d.sub_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = vsubq_s16(*a, vld1q_s16(row.add(8 * k)));
                }
            }
            for &r in d.add_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for k in 0..REGS / 2 {
                    let w = vld1q_s8(row.add(16 * k));
                    acc[2 * k] = vaddw_s8(acc[2 * k], vget_low_s8(w));
                    acc[2 * k + 1] = vaddw_high_s8(acc[2 * k + 1], w);
                }
            }
            for &r in d.sub_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for k in 0..REGS / 2 {
                    let w = vld1q_s8(row.add(16 * k));
                    acc[2 * k] = vsubw_s8(acc[2 * k], vget_low_s8(w));
                    acc[2 * k + 1] = vsubw_high_s8(acc[2 * k + 1], w);
                }
            }
            for (k, a) in acc.iter().enumerate() {
                vst1q_s16(out.add(c + 8 * k), *a);
            }
        }
    }
}

/// One perspective's 512 clipped products into `out`, and its non-zero groups
/// (numbered from `base`) appended to `nnz` from `len` on. Returns the new length.
///
/// # Safety
/// The CPU must have NEON, and `len + 128 <= nnz.len()` (eight indices are written
/// for every eight groups, however many of them count).
#[target_feature(enable = "neon")]
pub(super) unsafe fn transform(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [MaybeUninit<u16>],
    mut len: usize,
    base: u16,
) -> usize {
    debug_assert!(len + WIDTH / 8 <= nnz.len());
    let (zero, top) = (vdupq_n_s16(0), vdupq_n_s16(127));
    let bits_lo: uint32x4_t = vcombine_u32(vcreate_u32(1 | 2 << 32), vcreate_u32(4 | 8 << 32));
    let bits_hi = vshlq_n_u32::<4>(bits_lo);
    let (a, o, idx) = (acc.as_ptr(), out.as_mut_ptr(), nnz.as_mut_ptr());
    let mut base_vec = vdupq_n_u16(base);
    let step_vec = vdupq_n_u16(8);
    for i in (0..WIDTH / 2).step_by(32) {
        // SAFETY: `i + 32 <= WIDTH / 2`, so the loads stay inside `acc` and the stores
        // inside `out`; the eight-index store ends at `len + 8 <= nnz.len()` by the
        // caller's bound, `len` growing by at most eight per step; `mask < 256`.
        unsafe {
            let load = |at: usize| vmaxq_s16(vminq_s16(vld1q_s16(a.add(at)), top), zero);
            // Sixteen products narrowed to bytes: `a * b <= 16129`, so `>> 7` fits.
            let products = |at: usize| {
                let p0 = vreinterpretq_u16_s16(vmulq_s16(load(at), load(at + WIDTH / 2)));
                let p1 = vreinterpretq_u16_s16(vmulq_s16(load(at + 8), load(at + 8 + WIDTH / 2)));
                vshrn_high_n_u16::<7>(vshrn_n_u16::<7>(p0), p1)
            };
            let (v0, v1) = (products(i), products(i + 16));
            vst1q_u8(o.add(i), v0);
            vst1q_u8(o.add(i + 16), v1);
            let (w0, w1) = (vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
            let mask = vaddvq_u32(vandq_u32(vtstq_u32(w0, w0), bits_lo))
                | vaddvq_u32(vandq_u32(vtstq_u32(w1, w1), bits_hi));
            let slots = vaddq_u16(
                vld1q_u16(NNZ_LUT.get_unchecked(mask as usize).as_ptr()),
                base_vec,
            );
            vst1q_u16(idx.add(len).cast(), slots);
            len += mask.count_ones() as usize;
            base_vec = vaddq_u16(base_vec, step_vec);
        }
    }
    len
}

/// `biases + W x` over the listed four-byte groups of `input`, by `sdot`: each `q`
/// register of weights is four outputs' four weights, against the group's four bytes
/// broadcast.
///
/// # Safety
/// The CPU must have NEON and dotprod; every group must be below `input.len() / 4`
/// and `weights.len() >= 128 * input.len() / 4`; every byte of `input` at most 127.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn dense(
    input: &[u8],
    groups: &[u16],
    biases: &[i32; 32],
    weights: &[i8],
) -> [i32; 32] {
    let (x, w, b) = (input.as_ptr(), weights.as_ptr(), biases.as_ptr());
    let mut out = MaybeUninit::<[i32; 32]>::uninit();
    // SAFETY: the biases and `out` are 32 `i32`s, eight `q`s; each group's four input
    // bytes and 128 weights are inside `input` and `weights` by the caller's bounds.
    unsafe {
        let mut acc0: [int32x4_t; 8] = std::array::from_fn(|k| vld1q_s32(b.add(4 * k)));
        let mut acc1: [int32x4_t; 8] = [vdupq_n_s32(0); 8];
        let (pairs, rem) = groups.as_chunks::<2>();
        for &[g0, g1] in pairs {
            let (g0, g1) = (usize::from(g0), usize::from(g1));
            let xs0 =
                vreinterpretq_s8_u32(vdupq_n_u32(x.add(4 * g0).cast::<u32>().read_unaligned()));
            let xs1 =
                vreinterpretq_s8_u32(vdupq_n_u32(x.add(4 * g1).cast::<u32>().read_unaligned()));
            let (bl0, bl1) = (w.add(128 * g0), w.add(128 * g1));
            for k in 0..8 {
                acc0[k] = vdotq_s32(acc0[k], vld1q_s8(bl0.add(16 * k)), xs0);
                acc1[k] = vdotq_s32(acc1[k], vld1q_s8(bl1.add(16 * k)), xs1);
            }
        }
        if let Some(&g) = rem.first() {
            let g = usize::from(g);
            let xs = vreinterpretq_s8_u32(vdupq_n_u32(x.add(4 * g).cast::<u32>().read_unaligned()));
            let block = w.add(128 * g);
            for (k, a) in acc0.iter_mut().enumerate() {
                *a = vdotq_s32(*a, vld1q_s8(block.add(16 * k)), xs);
            }
        }
        let dst = out.as_mut_ptr().cast::<i32>();
        for k in 0..8 {
            vst1q_s32(dst.add(4 * k), vaddq_s32(acc0[k], acc1[k]));
        }
        out.assume_init()
    }
}

/// `activate` on 128-bit registers.
///
/// # Safety
/// The CPU must have NEON.
#[target_feature(enable = "neon")]
pub(super) unsafe fn activate(input: &[i32; 32], out: &mut [u8; 64]) {
    let (zero, top) = (vdupq_n_s32(0), vdupq_n_s32(127));
    let (lo, hi) = (vdupq_n_s32(-8192), vdupq_n_s32(8192));
    let mut square = [vdupq_n_u16(0); 4];
    let mut linear = [vdupq_n_u16(0); 4];
    for k in 0..4 {
        let half = |j: usize| {
            // SAFETY: `8 * k + 4 * j + 4 <= 32`.
            let x = unsafe { vld1q_s32(input.as_ptr().add(8 * k + 4 * j)) };
            let c = vminq_s32(vmaxq_s32(x, lo), hi);
            let sq = vminq_s32(
                vreinterpretq_s32_u32(vshrq_n_u32::<19>(vreinterpretq_u32_s32(vmulq_s32(c, c)))),
                top,
            );
            let lin = vminq_s32(vshrq_n_s32::<6>(vmaxq_s32(c, zero)), top);
            (
                vmovn_u32(vreinterpretq_u32_s32(sq)),
                vmovn_u32(vreinterpretq_u32_s32(lin)),
            )
        };
        let ((s0, l0), (s1, l1)) = (half(0), half(1));
        square[k] = vcombine_u16(s0, s1);
        linear[k] = vcombine_u16(l0, l1);
    }
    // SAFETY: four 16-byte stores into the 64 bytes of `out`.
    unsafe {
        for k in 0..2 {
            let o = out.as_mut_ptr();
            vst1q_u8(
                o.add(16 * k),
                vcombine_u8(vmovn_u16(square[2 * k]), vmovn_u16(square[2 * k + 1])),
            );
            vst1q_u8(
                o.add(32 + 16 * k),
                vcombine_u8(vmovn_u16(linear[2 * k]), vmovn_u16(linear[2 * k + 1])),
            );
        }
    }
}

/// `Σ x[i] * w[i]` over 128 bytes, by `sdot`.
///
/// # Safety
/// The CPU must have NEON and dotprod, and every byte of `x` must be at most 127.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    let mut sum = [vdupq_n_s32(0); 2];
    for k in 0..8 {
        // SAFETY: `16 * k + 16 <= 128`.
        let (xs, ws) = unsafe {
            (
                vld1q_u8(x.as_ptr().add(16 * k)),
                vld1q_s8(w.as_ptr().add(16 * k)),
            )
        };
        sum[k % 2] = vdotq_s32(sum[k % 2], vreinterpretq_s8_u8(xs), ws);
    }
    vaddvq_s32(vaddq_s32(sum[0], sum[1]))
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn activate_regs(v: [int32x4_t; 8]) -> [int8x16_t; 4] {
    let (zero, top) = (vdupq_n_s32(0), vdupq_n_s32(127));
    let (lo, hi) = (vdupq_n_s32(-8192), vdupq_n_s32(8192));
    let mut sq16 = [vdupq_n_u16(0); 4];
    let mut lin16 = [vdupq_n_u16(0); 4];
    for k in 0..4 {
        let half = |x: int32x4_t| {
            let c = vminq_s32(vmaxq_s32(x, lo), hi);
            let sq = vminq_s32(
                vreinterpretq_s32_u32(vshrq_n_u32::<19>(vreinterpretq_u32_s32(vmulq_s32(c, c)))),
                top,
            );
            let lin = vminq_s32(vshrq_n_s32::<6>(vmaxq_s32(c, zero)), top);
            (
                vmovn_u32(vreinterpretq_u32_s32(sq)),
                vmovn_u32(vreinterpretq_u32_s32(lin)),
            )
        };
        let ((s0, l0), (s1, l1)) = (half(v[2 * k]), half(v[2 * k + 1]));
        sq16[k] = vcombine_u16(s0, s1);
        lin16[k] = vcombine_u16(l0, l1);
    }
    [
        vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(sq16[0]), vmovn_u16(sq16[1]))),
        vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(sq16[2]), vmovn_u16(sq16[3]))),
        vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(lin16[0]), vmovn_u16(lin16[1]))),
        vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(lin16[2]), vmovn_u16(lin16[3]))),
    ]
}

/// Fused `L1 -> activate -> L2 (vdotq_laneq_s32) -> activate -> L3` in NEON registers.
///
/// # Safety
/// The CPU must have NEON and dotprod; `net.w0.len() >= 32768`, `net.w1.len() >= 2048`;
/// every group in `groups` is `< WIDTH / 4`, and every byte of `input` is `<= 127`.
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn propagate(net: &Dense, input: &[u8; WIDTH], groups: &[u16]) -> i32 {
    unsafe {
        let (x0, w0, b0) = (input.as_ptr(), net.w0.as_ptr(), net.b0.as_ptr());
        // 2-group dual-accumulator L1 sdot (16 acc regs out of 32 NEON regs, zero spills).
        let mut acc0: [int32x4_t; 8] = std::array::from_fn(|k| vld1q_s32(b0.add(4 * k)));
        let mut acc1: [int32x4_t; 8] = [vdupq_n_s32(0); 8];
        let (pairs, rem) = groups.as_chunks::<2>();
        for &[g0, g1] in pairs {
            let (g0, g1) = (usize::from(g0), usize::from(g1));
            let xs0 =
                vreinterpretq_s8_u32(vdupq_n_u32(x0.add(4 * g0).cast::<u32>().read_unaligned()));
            let xs1 =
                vreinterpretq_s8_u32(vdupq_n_u32(x0.add(4 * g1).cast::<u32>().read_unaligned()));
            let (bl0, bl1) = (w0.add(128 * g0), w0.add(128 * g1));
            for k in 0..8 {
                acc0[k] = vdotq_s32(acc0[k], vld1q_s8(bl0.add(16 * k)), xs0);
                acc1[k] = vdotq_s32(acc1[k], vld1q_s8(bl1.add(16 * k)), xs1);
            }
        }
        if let Some(&g) = rem.first() {
            let g = usize::from(g);
            let xs =
                vreinterpretq_s8_u32(vdupq_n_u32(x0.add(4 * g).cast::<u32>().read_unaligned()));
            let block = w0.add(128 * g);
            for (k, a) in acc0.iter_mut().enumerate() {
                *a = vdotq_s32(*a, vld1q_s8(block.add(16 * k)), xs);
            }
        }
        let first: [int32x4_t; 8] = std::array::from_fn(|k| vaddq_s32(acc0[k], acc1[k]));
        let shortcut = vgetq_lane_s32::<2>(first[7]).wrapping_sub(vgetq_lane_s32::<3>(first[7]));
        let front = activate_regs(first);

        let w2 = net.w2.as_ptr();
        let mut s0 = vdotq_s32(vdupq_n_s32(0), front[0], vld1q_s8(w2));
        let mut s1 = vdotq_s32(vdupq_n_s32(0), front[1], vld1q_s8(w2.add(16)));
        s0 = vdotq_s32(s0, front[2], vld1q_s8(w2.add(32)));
        s1 = vdotq_s32(s1, front[3], vld1q_s8(w2.add(48)));

        let (w1, b1) = (net.w1.as_ptr(), net.b1.as_ptr());
        let mut second: [int32x4_t; 8] = std::array::from_fn(|k| vld1q_s32(b1.add(4 * k)));
        for (q, &fv) in front.iter().enumerate() {
            let base = w1.add(q * 512);
            for (k, a) in second.iter_mut().enumerate() {
                let mut acc = vdotq_laneq_s32::<0>(*a, vld1q_s8(base.add(16 * k)), fv);
                acc = vdotq_laneq_s32::<1>(acc, vld1q_s8(base.add(128 + 16 * k)), fv);
                acc = vdotq_laneq_s32::<2>(acc, vld1q_s8(base.add(256 + 16 * k)), fv);
                *a = vdotq_laneq_s32::<3>(acc, vld1q_s8(base.add(384 + 16 * k)), fv);
            }
        }
        let back = activate_regs(second);
        s0 = vdotq_s32(s0, back[0], vld1q_s8(w2.add(64)));
        s1 = vdotq_s32(s1, back[1], vld1q_s8(w2.add(80)));
        s0 = vdotq_s32(s0, back[2], vld1q_s8(w2.add(96)));
        s1 = vdotq_s32(s1, back[3], vld1q_s8(w2.add(112)));

        let dot = vaddvq_s32(vaddq_s32(s0, s1));
        let out = net.b2.wrapping_add(shortcut).wrapping_add(dot);
        (out / 28).clamp(-31_753, 31_753)
    }
}
