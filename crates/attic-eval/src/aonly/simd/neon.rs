//! NEON kernels for every `aarch64` CPU, with `sdot` where the CPU has `dotprod`. The
//! parent module says why each is exact.

use std::arch::aarch64::*;
use std::array::from_fn;

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::{BLOCK, GROUPS, MASK_COUNT, MASK_POSITIONS, PooledInput, blocks};

/// Accumulator lanes an update keeps in registers at once, and the registers they take.
const CHUNK: usize = 128;
const REGS: usize = CHUNK / 8;

pub(crate) fn update(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    // SAFETY: NEON is part of every aarch64 target.
    unsafe {
        // A move replaces one feature, or two when it captures. Fixing those counts at
        // compile time unrolls the column loops.
        match (removed, added) {
            (&[r], &[a]) => update_fixed(dst, src, [r], [a]),
            (&[r0, r1], &[a0, a1]) => update_fixed(dst, src, [r0, r1], [a0, a1]),
            _ => update_columns(dst, src, removed, added),
        }
    }
}

#[target_feature(enable = "neon")]
fn update_fixed<const N: usize>(
    dst: &mut Column,
    src: &Column,
    removed: [&CompactColumn; N],
    added: [&CompactColumn; N],
) {
    update_columns(dst, src, &removed, &added);
}

#[inline]
#[target_feature(enable = "neon")]
fn update_columns(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    const { assert!(WIDTH.is_multiple_of(CHUNK)) };
    for c in (0..WIDTH).step_by(CHUNK) {
        // SAFETY (this loop's four blocks): `c + CHUNK <= WIDTH`, the length of every
        // column, and the registers cover exactly the lanes `c..c + CHUNK`.
        let mut acc: [int16x8_t; REGS] =
            from_fn(|k| unsafe { vld1q_s16(src.0.as_ptr().add(c + 8 * k)) });
        for column in removed {
            for (k, pair) in acc.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let w = unsafe { vld1q_s8(column.0.as_ptr().add(c + 16 * k)) };
                *pair = [vsubw_s8(pair[0], vget_low_s8(w)), vsubw_high_s8(pair[1], w)];
            }
        }
        for column in added {
            for (k, pair) in acc.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let w = unsafe { vld1q_s8(column.0.as_ptr().add(c + 16 * k)) };
                *pair = [vaddw_s8(pair[0], vget_low_s8(w)), vaddw_high_s8(pair[1], w)];
            }
        }
        for (k, &lanes) in acc.iter().enumerate() {
            unsafe { vst1q_s16(dst.0.as_mut_ptr().add(c + 8 * k), lanes) };
        }
    }
}

pub(crate) fn pool_nnz(accumulators: [&Column; 2], out: &mut PooledInput) {
    // SAFETY: NEON is part of every aarch64 target.
    unsafe { pool_nnz_neon(accumulators, out) }
}

#[target_feature(enable = "neon")]
fn pool_nnz_neon(accumulators: [&Column; 2], out: &mut PooledInput) {
    // SAFETY: the array is the register's eight lanes.
    let bits = unsafe { vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr()) };
    let bytes = out.bytes.as_mut_ptr();
    let nnz = out.nnz.as_mut_ptr();
    let (mut len, mut base) = (0, vdupq_n_u16(0));
    for (half, accumulator) in accumulators.into_iter().enumerate() {
        let lanes = accumulator.0.as_ptr();
        // Sixteen channels from `at`, clamped to `[0, 255]` by the narrowing itself.
        let factor = |at: usize| {
            debug_assert!(at + 16 <= WIDTH);
            // SAFETY: every `at` below is at most `WIDTH - 16`.
            let (lo, hi) = unsafe { (vld1q_s16(lanes.add(at)), vld1q_s16(lanes.add(at + 8))) };
            vqmovun_high_s16(vqmovun_s16(lo), hi)
        };
        let products = |at: usize| {
            let (a, b) = (factor(at), factor(at + WIDTH / 2));
            let lo = vmull_u8(vget_low_u8(a), vget_low_u8(b));
            let hi = vmull_high_u8(a, b);
            // A narrowing shift stops at 8, so the ninth bit goes separately.
            vshrq_n_u8::<1>(vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(lo), hi))
        };
        for i in (0..WIDTH / 2).step_by(32) {
            let (v0, v1) = (products(i), products(i + 16));
            let (g0, g1) = (vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
            let nonzero = vuzp1q_u16(
                vreinterpretq_u16_u32(vtstq_u32(g0, g0)),
                vreinterpretq_u16_u32(vtstq_u32(g1, g1)),
            );
            let mask = usize::from(vaddvq_u16(vandq_u16(nonzero, bits)) as u8);
            // SAFETY: the bytes end at `half * WIDTH / 2 + i + 32 <= WIDTH`. `len` grew by
            // at most eight in each earlier step, of which there are at most 31, so the
            // eight indices end at or before `GROUPS`. Each table row has eight.
            unsafe {
                let to = bytes.add(half * WIDTH / 2 + i);
                vst1q_u8(to, v0);
                vst1q_u8(to.add(16), v1);
                let positions = vld1q_u16(MASK_POSITIONS[mask].as_ptr());
                vst1q_u16(nnz.add(len), vaddq_u16(base, positions));
            }
            len += usize::from(MASK_COUNT[mask]);
            base = vaddq_u16(base, vdupq_n_u16(8));
        }
    }
    out.nnz_len = len;
}

/// Whether the CPU has `sdot`: a constant when the build enables it, else asked of the OS
/// once and cached by `std`.
#[inline]
fn has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}

pub(crate) fn dense_sparse(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; WIDTH],
    nnz: &[u16],
    out: &mut [i32; HIDDEN],
) {
    // SAFETY: NEON is part of every aarch64 target, and `dotprod` is checked.
    unsafe {
        if has_dotprod() {
            sdot::dense_sparse(weights, bias, input, nnz, out);
        } else {
            widening::dense_sparse(weights, bias, input, nnz, out);
        }
    }
}

pub(crate) fn dense_all<const IN: usize>(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; IN],
    out: &mut [i32; HIDDEN],
) {
    // SAFETY: as in `dense_sparse`.
    unsafe {
        if has_dotprod() {
            sdot::dense_all(weights, bias, input, out);
        } else {
            widening::dense_all(weights, bias, input, out);
        }
    }
}

pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
    // SAFETY: as in `dense_sparse`.
    unsafe {
        if has_dotprod() {
            sdot::dot128(weights, input)
        } else {
            widening::dot128(weights, input)
        }
    }
}

/// `sum[o] += Σ weights[4 * o + j] * input[4 * o + j]` for the four `j`, without `sdot`.
/// Both products of a pair fit an `i16` together, since `input` is at most 127.
#[inline]
#[target_feature(enable = "neon")]
fn dot4_widening(sum: int32x4_t, weights: int8x16_t, input: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(weights), vget_low_s8(input));
    let hi = vmull_high_s8(weights, input);
    vpadalq_s16(sum, vpaddq_s16(lo, hi))
}

/// The dense kernels over one four-way dot product. A macro, not a generic function: each
/// variant is compiled whole with its own CPU features, so the dot product always inlines.
/// From `$full_pass_from` listed groups on, passing over every group is the faster way.
macro_rules! dense_kernels {
    ($name:ident, $features:literal, $dot4:path, $full_pass_from:expr) => {
        pub(super) mod $name {
            use super::*;

            /// Adds the products of one input group, broadcast in `input`, to the 32 outputs.
            #[inline]
            #[target_feature(enable = $features)]
            fn add_group(sums: &mut [int32x4_t; 8], block: &[i8; BLOCK], input: uint32x4_t) {
                let input = vreinterpretq_s8_u32(input);
                for (sum, weights) in sums.iter_mut().zip(block.as_chunks::<16>().0) {
                    // SAFETY: `weights` is the register's 16 bytes.
                    *sum = $dot4(*sum, unsafe { vld1q_s8(weights.as_ptr()) }, input);
                }
            }

            #[target_feature(enable = $features)]
            pub(crate) fn dense_sparse(
                weights: &[i8],
                bias: &[i32; HIDDEN],
                input: &[u8; WIDTH],
                nnz: &[u16],
                out: &mut [i32; HIDDEN],
            ) {
                if nnz.len() >= $full_pass_from {
                    return dense_all(weights, bias, input, out);
                }
                let (blocks, groups) = (blocks(weights, WIDTH), input.as_chunks().0);
                let broadcast = |g: usize| vdupq_n_u32(u32::from_ne_bytes(groups[g]));
                // Two sets of sums, so that consecutive groups do not wait for each other.
                let (mut even, mut odd) = (load(bias), [vdupq_n_s32(0); 8]);
                let (pairs, last) = nnz.as_chunks::<2>();
                for &[g, h] in pairs {
                    let (g, h) = (usize::from(g), usize::from(h));
                    add_group(&mut even, &blocks[g], broadcast(g));
                    add_group(&mut odd, &blocks[h], broadcast(h));
                }
                for &g in last {
                    let g = usize::from(g);
                    add_group(&mut even, &blocks[g], broadcast(g));
                }
                store(out, &from_fn(|k| vaddq_s32(even[k], odd[k])));
            }

            #[target_feature(enable = $features)]
            pub(crate) fn dense_all<const IN: usize>(
                weights: &[i8],
                bias: &[i32; HIDDEN],
                input: &[u8; IN],
                out: &mut [i32; HIDDEN],
            ) {
                const { assert!(IN.is_multiple_of(16)) };
                let (mut even, mut odd) = (load(bias), [vdupq_n_s32(0); 8]);
                let blocks = blocks(weights, IN).as_chunks::<4>().0;
                for ([b0, b1, b2, b3], groups) in blocks.iter().zip(input.as_chunks::<16>().0) {
                    // One load serves four groups: `sdot` takes its group from a lane.
                    // SAFETY: `groups` is the register's 16 bytes.
                    let x = vreinterpretq_u32_u8(unsafe { vld1q_u8(groups.as_ptr()) });
                    add_group(&mut even, b0, vdupq_laneq_u32::<0>(x));
                    add_group(&mut odd, b1, vdupq_laneq_u32::<1>(x));
                    add_group(&mut even, b2, vdupq_laneq_u32::<2>(x));
                    add_group(&mut odd, b3, vdupq_laneq_u32::<3>(x));
                }
                store(out, &from_fn(|k| vaddq_s32(even[k], odd[k])));
            }

            #[target_feature(enable = $features)]
            pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
                let mut sums = [vdupq_n_s32(0); 4];
                for (k, (w, x)) in weights
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(input.as_chunks::<16>().0)
                    .enumerate()
                {
                    // SAFETY: both are the register's 16 bytes.
                    let (w, x) = unsafe { (vld1q_s8(w.as_ptr()), vld1q_u8(x.as_ptr())) };
                    sums[k % 4] = $dot4(sums[k % 4], w, vreinterpretq_s8_u8(x));
                }
                let [a, b, c, d] = sums;
                vaddvq_s32(vaddq_s32(vaddq_s32(a, b), vaddq_s32(c, d)))
            }
        }
    };
}

// With `sdot` a dense layer is bound by its loads, and a listed group costs two more of them
// (its index and its bytes) than a group of the full pass. On an M1 the full pass wins from
// about 175 groups on; real positions have a median of 235. Without `sdot` the arithmetic
// is the bound, and skipping a group always pays.
dense_kernels!(sdot, "neon,dotprod", vdotq_s32, 176);
dense_kernels!(widening, "neon", dot4_widening, GROUPS);

#[inline]
#[target_feature(enable = "neon")]
fn load(values: &[i32; HIDDEN]) -> [int32x4_t; 8] {
    // SAFETY: `4 * k + 4 <= HIDDEN` for the eight `k`.
    from_fn(|k| unsafe { vld1q_s32(values.as_ptr().add(4 * k)) })
}

#[inline]
#[target_feature(enable = "neon")]
fn store(out: &mut [i32; HIDDEN], lanes: &[int32x4_t; 8]) {
    for (k, &lanes) in lanes.iter().enumerate() {
        // SAFETY: as in `load`.
        unsafe { vst1q_s32(out.as_mut_ptr().add(4 * k), lanes) };
    }
}

pub(crate) fn activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    // SAFETY: NEON is part of every aarch64 target.
    unsafe { activate_neon::<SCALE_BITS>(input, out) }
}

#[target_feature(enable = "neon")]
fn activate_neon<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    const { assert!(SCALE_BITS == 6 || SCALE_BITS == 7) };
    let z = load(input);
    for half in 0..2 {
        let pair = |k: usize| vqmovn_high_s32(vqmovn_s32(z[k]), z[k + 1]);
        let (a, b) = (pair(4 * half), pair(4 * half + 2));
        // The doubling high half is `z^2 >> 15`; 4 or 6 more bits make the 19 or 21.
        let (a2, b2) = (vqdmulhq_s16(a, a), vqdmulhq_s16(b, b));
        let (square, linear) = if SCALE_BITS == 6 {
            (
                vqshrn_high_n_s16::<4>(vqshrn_n_s16::<4>(a2), b2),
                vqshrn_high_n_s16::<6>(vqshrn_n_s16::<6>(a), b),
            )
        } else {
            (
                vqshrn_high_n_s16::<6>(vqshrn_n_s16::<6>(a2), b2),
                vqshrn_high_n_s16::<7>(vqshrn_n_s16::<7>(a), b),
            )
        };
        let linear = vmaxq_s8(linear, vdupq_n_s8(0));
        // SAFETY: the stores end at `16 * half + 16 <= HIDDEN` and `HIDDEN` bytes later,
        // inside the `2 * HIDDEN` bytes of `out`.
        unsafe {
            let to = out.as_mut_ptr().add(16 * half);
            vst1q_u8(to, vreinterpretq_u8_s8(square));
            vst1q_u8(to.add(HIDDEN), vreinterpretq_u8_s8(linear));
        }
    }
}

pub(crate) fn backend_name() -> &'static str {
    if has_dotprod() {
        "neon-dotprod"
    } else {
        "neon"
    }
}
