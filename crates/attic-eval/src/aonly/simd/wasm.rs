//! WebAssembly SIMD128 kernels, for builds that enable `simd128`. They use no relaxed
//! instruction, so every engine computes the same values. The parent module says why the
//! pool and the activation are exact; the dense layers scale their sums, as [`add_groups`]
//! explains.

use std::arch::wasm32::*;
use std::array::from_fn;

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::{BLOCK, MASK_POSITIONS, PooledInput, blocks};

/// Accumulator lanes an update keeps in registers at once, and the registers they take.
/// Engines on `x86_64` have sixteen vector registers, some of them reserved.
const CHUNK: usize = 64;
const REGS: usize = CHUNK / 8;

/// Registers of four dense outputs summed in one pass over the input. All eight still fit
/// an `x86_64` engine's registers; four would take two passes.
const DENSE_REGS: usize = 8;
/// Input groups a scaled dense sum holds before it could overflow.
const FLUSH_GROUPS: usize = 128;

#[inline]
pub(crate) fn update(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    // A move replaces one feature, or two when it captures. Fixing those counts at compile
    // time unrolls the column loops.
    match (removed, added) {
        (&[r], &[a]) => update_columns(dst, src, &[r], &[a]),
        (&[r0, r1], &[a0, a1]) => update_columns(dst, src, &[r0, r1], &[a0, a1]),
        _ => update_columns(dst, src, removed, added),
    }
}

#[inline(always)]
fn update_columns(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    const { assert!(WIDTH.is_multiple_of(CHUNK)) };
    for c in (0..WIDTH).step_by(CHUNK) {
        // SAFETY (this loop's three blocks): `c + CHUNK <= WIDTH`, the length of every
        // column, and the registers cover exactly the lanes `c..c + CHUNK`. The loads and
        // stores take any alignment.
        let weights = |column: &CompactColumn, k: usize| unsafe {
            i16x8_load_extend_i8x8(column.0.as_ptr().add(c + 8 * k))
        };
        let mut acc: [v128; REGS] =
            from_fn(|k| unsafe { v128_load(src.0.as_ptr().add(c + 8 * k).cast()) });
        for column in removed {
            for (k, lanes) in acc.iter_mut().enumerate() {
                *lanes = i16x8_sub(*lanes, weights(column, k));
            }
        }
        for column in added {
            for (k, lanes) in acc.iter_mut().enumerate() {
                *lanes = i16x8_add(*lanes, weights(column, k));
            }
        }
        for (k, &lanes) in acc.iter().enumerate() {
            unsafe { v128_store(dst.0.as_mut_ptr().add(c + 8 * k).cast(), lanes) };
        }
    }
}

#[inline]
pub(crate) fn pool_nnz(accumulators: [&Column; 2], out: &mut PooledInput) {
    let (zero, top) = (i16x8_splat(0), i16x8_splat(255));
    let bytes = out.bytes.as_mut_ptr();
    let nnz = out.nnz.as_mut_ptr();
    let (mut len, mut base) = (0, zero);
    for (half, accumulator) in accumulators.into_iter().enumerate() {
        let lanes = accumulator.0.as_ptr();
        // Eight channels from `at`, clamped to `[0, 255]`.
        let factor = |at: usize| {
            debug_assert!(at + 8 <= WIDTH);
            // SAFETY: every `at` below is at most `WIDTH - 8`.
            let values = unsafe { v128_load(lanes.add(at).cast()) };
            i16x8_min(i16x8_max(values, zero), top)
        };
        // The low half of a product is all of it: `255 * 255` fits a `u16`.
        let products = |at: usize| u16x8_shr(i16x8_mul(factor(at), factor(at + WIDTH / 2)), 9);
        for i in (0..WIDTH / 2).step_by(32) {
            let first = u8x16_narrow_i16x8(products(i), products(i + 8));
            let second = u8x16_narrow_i16x8(products(i + 16), products(i + 24));
            // No byte has its top bit set, so a group is non-zero exactly when it is
            // positive as an `i32`.
            let nonzero = |groups| usize::from(i32x4_bitmask(i32x4_gt(groups, zero)));
            let mask = nonzero(first) | nonzero(second) << 4;
            // SAFETY: the bytes end at `half * WIDTH / 2 + i + 32 <= WIDTH`. `len` grew by
            // at most eight in each earlier step, of which there are at most 31, so the
            // eight indices end at or before `GROUPS`. Each table row has eight.
            unsafe {
                let bytes = bytes.add(half * WIDTH / 2 + i);
                v128_store(bytes.cast(), first);
                v128_store(bytes.add(16).cast(), second);
                let positions = v128_load(MASK_POSITIONS[mask].as_ptr().cast());
                v128_store(nnz.add(len).cast(), i16x8_add(base, positions));
            }
            len += mask.count_ones() as usize;
            base = i16x8_add(base, i16x8_splat(8));
        }
    }
    out.nnz_len = len;
}

/// Input bytes as `i16` lanes: those at even places, then those at odd ones.
#[inline(always)]
fn split_input(bytes: v128) -> [v128; 2] {
    let odd = i16x8_splat(0xFF00_u16 as i16);
    [v128_andnot(bytes, odd), u16x8_shr(bytes, 8)]
}

/// Adds 256 times the four-way dot products of `weights` and the split input to `sum`.
///
/// SIMD128 only multiplies `i16` lanes. Shifting or masking a pair of `i8` weights leaves
/// 256 times either one in its lane, exactly, which is cheaper than extending both.
#[inline(always)]
fn add_dot4_scaled(sum: v128, weights: v128, [even, odd]: [v128; 2]) -> v128 {
    let sum = i32x4_add(sum, i32x4_dot_i16x8(i16x8_shl(weights, 8), even));
    let high = v128_and(weights, i16x8_splat(0xFF00_u16 as i16));
    i32x4_add(sum, i32x4_dot_i16x8(high, odd))
}

/// Adds the products of at most [`FLUSH_GROUPS`] input groups to the 32 outputs.
///
/// The registers hold 256 times the sums. A group moves one by at most
/// `4 * 128 * 127 * 256`, so 128 groups stay within `[-2130706432, 2114060288]`, and
/// shifting back a multiple of 256 is exact.
#[inline(always)]
fn add_groups<'a>(
    out: &mut [i32; HIDDEN],
    groups: impl Iterator<Item = (&'a [i8; BLOCK], &'a [u8; 4])> + Clone,
) {
    const { assert!((HIDDEN / 4).is_multiple_of(DENSE_REGS)) };
    for first in (0..HIDDEN / 4).step_by(DENSE_REGS) {
        let mut sums = [i32x4_splat(0); DENSE_REGS];
        for (block, group) in groups.clone() {
            let input = split_input(u32x4_splat(u32::from_ne_bytes(*group)));
            for (k, sum) in sums.iter_mut().enumerate() {
                // SAFETY: `first + k < HIDDEN / 4`, and a block has 16 bytes for each.
                let weights = unsafe { v128_load(block.as_ptr().add(16 * (first + k)).cast()) };
                *sum = add_dot4_scaled(*sum, weights, input);
            }
        }
        for (k, &sum) in sums.iter().enumerate() {
            // SAFETY: `4 * (first + k) + 4 <= HIDDEN`.
            unsafe {
                let out = out.as_mut_ptr().add(4 * (first + k)).cast();
                v128_store(out, i32x4_add(v128_load(out), i32x4_shr(sum, 8)));
            }
        }
    }
}

#[inline]
pub(crate) fn dense_sparse(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; WIDTH],
    nnz: &[u16],
    out: &mut [i32; HIDDEN],
) {
    let (blocks, groups) = (blocks(weights, WIDTH), input.as_chunks().0);
    *out = *bias;
    for listed in nnz.chunks(FLUSH_GROUPS) {
        let pair = |&g: &u16| (&blocks[usize::from(g)], &groups[usize::from(g)]);
        add_groups(out, listed.iter().map(pair));
    }
}

#[inline]
pub(crate) fn dense_all<const IN: usize>(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; IN],
    out: &mut [i32; HIDDEN],
) {
    const { assert!(IN.is_multiple_of(16)) };
    let (blocks, groups) = (blocks(weights, IN), input.as_chunks().0);
    *out = *bias;
    for (blocks, groups) in blocks.chunks(FLUSH_GROUPS).zip(groups.chunks(FLUSH_GROUPS)) {
        add_groups(out, blocks.iter().zip(groups));
    }
}

#[inline]
pub(crate) fn activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    const { assert!(SCALE_BITS == 6 || SCALE_BITS == 7) };
    // SAFETY: `4 * k + 4 <= HIDDEN` for the eight `k`.
    let z: [v128; HIDDEN / 4] = from_fn(|k| unsafe { v128_load(input.as_ptr().add(4 * k).cast()) });
    // From `2^14` on, both scales' squares are past 127. The magnitude of `i32::MIN` reads
    // as `2^31`, which the unsigned minimum also limits. The upper half of each lane is
    // then zero, so the pairwise dot product is the square.
    let square = |v| {
        let magnitude = u32x4_min(i32x4_abs(v), u32x4_splat(1 << 14));
        u32x4_shr(i32x4_dot_i16x8(magnitude, magnitude), 2 * SCALE_BITS + 7)
    };
    for (half, z) in z.as_chunks::<4>().0.iter().enumerate() {
        // Narrowing to `i8` limits both to 127; the squares are never negative.
        let squares = i8x16_narrow_i16x8(
            i16x8_narrow_i32x4(square(z[0]), square(z[1])),
            i16x8_narrow_i32x4(square(z[2]), square(z[3])),
        );
        let linear = i8x16_narrow_i16x8(
            i16x8_shr(i16x8_narrow_i32x4(z[0], z[1]), SCALE_BITS),
            i16x8_shr(i16x8_narrow_i32x4(z[2], z[3]), SCALE_BITS),
        );
        // SAFETY: the two halves' stores fill the `2 * HIDDEN` bytes of `out`.
        unsafe {
            let out = out.as_mut_ptr().add(16 * half);
            v128_store(out.cast(), squares);
            v128_store(out.add(HIDDEN).cast(), i8x16_max(linear, i8x16_splat(0)));
        }
    }
}

#[inline]
pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
    // Scaled as in `add_groups`: the whole sum is at most `128 * 128 * 127 * 256`.
    let mut sums = [i32x4_splat(0); 2];
    let inputs = input.as_chunks::<32>().0;
    for (w, x) in weights.as_chunks::<32>().0.iter().zip(inputs) {
        for (k, sum) in sums.iter_mut().enumerate() {
            // SAFETY: `16 * k + 16 <= 32`.
            let (w, x) = unsafe {
                (
                    v128_load(w.as_ptr().add(16 * k).cast()),
                    v128_load(x.as_ptr().add(16 * k).cast()),
                )
            };
            *sum = add_dot4_scaled(*sum, w, split_input(x));
        }
    }
    let sum = i32x4_add(sums[0], sums[1]);
    let half = i32x4_add(sum, i32x4_shuffle::<2, 3, 0, 1>(sum, sum));
    let total = i32x4_add(half, i32x4_shuffle::<1, 0, 3, 2>(half, half));
    i32x4_extract_lane::<0>(total) >> 8
}

pub(crate) fn backend_name() -> &'static str {
    "wasm-simd128"
}
