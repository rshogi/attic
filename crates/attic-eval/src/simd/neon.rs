//! NEON feature-transformer kernels, for every `aarch64` CPU.
//!
//! The same operations as [`crate::simd::avx2`] on 128-bit registers: `i16` columns added to
//! and subtracted from an accumulator half, wrapping as [`crate::simd::scalar`] does, so the
//! order they are taken in does not matter.
//!
//! A half is worked through in tiles of 128 lanes. Sixteen registers hold a tile while every
//! column passes over it, the other sixteen being free for the columns, and each tile is loaded
//! and stored once however many columns there are.

use std::arch::aarch64::*;
use std::array::from_fn;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

#[cfg(test)]
mod tests;

const LANES: usize = 8;
const REGS: usize = 16;
const TILE: usize = REGS * LANES;
const _: () = assert!(HIDDEN_SIZE.is_multiple_of(TILE));

type Tile = [int16x8_t; REGS];

/// A pointer to the column of feature `idx`.
///
/// # Panics
/// Panics if `weights` has no such column.
#[inline(always)]
fn column(weights: &[i16], idx: FeatureIndex) -> *const i16 {
    let base = idx as usize * HIDDEN_SIZE;
    weights[base..base + HIDDEN_SIZE].as_ptr()
}

/// # Safety
/// `from` must be readable for `TILE` lanes.
#[inline(always)]
unsafe fn load(from: *const i16) -> Tile {
    // SAFETY: `k * LANES + LANES <= TILE`.
    from_fn(|k| unsafe { vld1q_s16(from.add(k * LANES)) })
}

/// # Safety
/// `to` must be writable for `TILE` lanes.
#[inline(always)]
unsafe fn store(to: *mut i16, tile: &Tile) {
    for (k, &lanes) in tile.iter().enumerate() {
        // SAFETY: `k * LANES + LANES <= TILE`.
        unsafe { vst1q_s16(to.add(k * LANES), lanes) };
    }
}

/// # Safety
/// `column` must be readable for `TILE` lanes.
#[inline(always)]
unsafe fn add(tile: &mut Tile, column: *const i16) {
    for (k, lanes) in tile.iter_mut().enumerate() {
        // SAFETY: `k * LANES + LANES <= TILE`.
        *lanes = unsafe { vaddq_s16(*lanes, vld1q_s16(column.add(k * LANES))) };
    }
}

/// # Safety
/// `column` must be readable for `TILE` lanes.
#[inline(always)]
unsafe fn sub(tile: &mut Tile, column: *const i16) {
    for (k, lanes) in tile.iter_mut().enumerate() {
        // SAFETY: `k * LANES + LANES <= TILE`.
        *lanes = unsafe { vsubq_s16(*lanes, vld1q_s16(column.add(k * LANES))) };
    }
}

/// `to[..] = from + sum(added) - sum(removed)` for a number of columns known when compiling.
///
/// # Safety
/// `from`, every column and every `to` must be `HIDDEN_SIZE` lanes long. `from` may be one of
/// the `to`s.
#[inline(always)]
unsafe fn derive_fixed<const A: usize, const R: usize, const D: usize>(
    from: *const i16,
    to: [*mut i16; D],
    added: [*const i16; A],
    removed: [*const i16; R],
) {
    for off in (0..HIDDEN_SIZE).step_by(TILE) {
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, the length of everything here.
        unsafe {
            let mut tile = load(from.add(off));
            for column in removed {
                sub(&mut tile, column.add(off));
            }
            for column in added {
                add(&mut tile, column.add(off));
            }
            for to in to {
                store(to.add(off), &tile);
            }
        }
    }
}

/// `to[..] = from + sum(added) - sum(removed)` for any number of columns.
///
/// # Safety
/// `from` and every `to` must be `HIDDEN_SIZE` lanes long. `from` may be one of the `to`s.
#[inline(always)]
unsafe fn derive_tiled<const D: usize>(
    from: *const i16,
    to: [*mut i16; D],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    let columns = weights.len() / HIDDEN_SIZE;
    assert!(
        added
            .iter()
            .chain(removed)
            .all(|&idx| (idx as usize) < columns),
        "feature index out of range"
    );
    let weights = weights.as_ptr();
    for off in (0..HIDDEN_SIZE).step_by(TILE) {
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, and every index names a whole column.
        unsafe {
            let mut tile = load(from.add(off));
            for &idx in removed {
                sub(&mut tile, weights.add(idx as usize * HIDDEN_SIZE + off));
            }
            for &idx in added {
                add(&mut tile, weights.add(idx as usize * HIDDEN_SIZE + off));
            }
            for to in to {
                store(to.add(off), &tile);
            }
        }
    }
}

/// Add each active feature's weight column into `out`.
#[inline]
pub fn add_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    add_sub_features(out, weights, indices, &[]);
}

/// Subtract each feature's weight column from `out`.
#[inline]
pub fn sub_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    add_sub_features(out, weights, &[], indices);
}

/// `out += sum(added) - sum(removed)`.
#[inline]
pub fn add_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    let out = out.as_mut_ptr();
    // SAFETY: `out` is `HIDDEN_SIZE` long.
    unsafe { derive_tiled(out, [out], weights, added, removed) }
}

/// `out += sum(added) - sum(removed_a) - sum(removed_b)`, for a capture: one of each.
#[inline]
pub fn add_sub_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed_a: &[FeatureIndex],
    removed_b: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    if let (&[a], &[r], &[s]) = (added, removed_a, removed_b) {
        let out = out.as_mut_ptr();
        let removed = [column(weights, r), column(weights, s)];
        // SAFETY: `out` and the columns are `HIDDEN_SIZE` long.
        unsafe { derive_fixed(out, [out], [column(weights, a)], removed) }
    } else {
        add_sub_features(out, weights, added, removed_a);
        sub_features(out, weights, removed_b);
    }
}

/// `dst = src + sum(added) - sum(removed)`.
#[inline]
pub fn derive_features(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(dst.len(), HIDDEN_SIZE);
    assert_eq!(src.len(), HIDDEN_SIZE);
    let (from, to) = (src.as_ptr(), [dst.as_mut_ptr()]);
    let col = |idx| column(weights, idx);
    // A move takes one feature off and puts one on, or two of each when it captures.
    // SAFETY: both halves and the columns are `HIDDEN_SIZE` long.
    unsafe {
        match (added, removed) {
            (&[], &[]) => derive_fixed(from, to, [], []),
            (&[a], &[]) => derive_fixed(from, to, [col(a)], []),
            (&[], &[r]) => derive_fixed(from, to, [], [col(r)]),
            (&[a], &[r]) => derive_fixed(from, to, [col(a)], [col(r)]),
            (&[a], &[r, s]) => derive_fixed(from, to, [col(a)], [col(r), col(s)]),
            (&[a, b], &[r]) => derive_fixed(from, to, [col(a), col(b)], [col(r)]),
            (&[a, b], &[r, s]) => derive_fixed(from, to, [col(a), col(b)], [col(r), col(s)]),
            _ => derive_tiled(from, to, weights, added, removed),
        }
    }
}

/// Update `entry_acc` in place with `added`/`removed` and copy it to `dst`.
#[inline]
pub fn apply_diff_and_copy(
    entry_acc: &mut [i16],
    dst: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(entry_acc.len(), HIDDEN_SIZE);
    assert_eq!(dst.len(), HIDDEN_SIZE);
    let entry = entry_acc.as_mut_ptr();
    // SAFETY: both halves are `HIDDEN_SIZE` long.
    unsafe { derive_tiled(entry, [entry, dst.as_mut_ptr()], weights, added, removed) }
}

/// Rebuild `entry_acc` from `biases` and the columns of `indices`, and copy it to `dst`.
#[inline]
pub fn refresh_and_copy(
    entry_acc: &mut [i16],
    dst: &mut [i16],
    biases: &[i16],
    weights: &[i16],
    indices: &[FeatureIndex],
) {
    assert_eq!(entry_acc.len(), HIDDEN_SIZE);
    assert_eq!(dst.len(), HIDDEN_SIZE);
    assert_eq!(biases.len(), HIDDEN_SIZE);
    let to = [entry_acc.as_mut_ptr(), dst.as_mut_ptr()];
    // SAFETY: all three are `HIDDEN_SIZE` long.
    unsafe { derive_tiled(biases.as_ptr(), to, weights, indices, &[]) }
}
