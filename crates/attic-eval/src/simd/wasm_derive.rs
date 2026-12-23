use std::arch::wasm32::*;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

use super::{
    LANES, TILE, TILE_REGS, add_features, add_sub_features, add_sub_sub_features, sub_features,
};

/// One-pass derive: `dst = src + sum(added) - sum(removed)`, per lane, wrapping.
pub fn derive_features(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(dst.len(), HIDDEN_SIZE);
    assert_eq!(src.len(), HIDDEN_SIZE);
    match (added, removed) {
        ([], []) => dst.copy_from_slice(src),
        ([a], []) => derive_fixed::<1, 0>(dst, src, weights, [*a], []),
        ([], [r]) => derive_fixed::<0, 1>(dst, src, weights, [], [*r]),
        ([a], [r]) => derive_fixed::<1, 1>(dst, src, weights, [*a], [*r]),
        ([a0, a1], [r]) => derive_fixed::<2, 1>(dst, src, weights, [*a0, *a1], [*r]),
        ([a], [r0, r1]) => derive_fixed::<1, 2>(dst, src, weights, [*a], [*r0, *r1]),
        ([a0, a1], [r0, r1]) => derive_fixed::<2, 2>(dst, src, weights, [*a0, *a1], [*r0, *r1]),
        _ => derive_tiled(dst, src, weights, added, removed),
    }
}

/// 8-register tiled fallback for [`derive_features`] when `added` or `removed`
/// has more than 2 columns.
#[inline]
fn derive_tiled(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        added
            .iter()
            .chain(removed)
            .all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(src_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &idx in removed {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_sub(*slot, w);
                }
            }
            for &idx in added {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_add(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(dst_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// [`derive_features`] for exactly `A` added and `R` removed columns, unrolled
/// across 8 `v128` registers (64 lanes = 128 bytes = 2 cache lines per step).
#[inline]
fn derive_fixed<const A: usize, const R: usize>(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: [FeatureIndex; A],
    removed: [FeatureIndex; R],
) {
    let a_cols: [*const i16; A] =
        std::array::from_fn(|k| weights[added[k] as usize * HIDDEN_SIZE..][..HIDDEN_SIZE].as_ptr());
    let r_cols: [*const i16; R] = std::array::from_fn(|k| {
        weights[removed[k] as usize * HIDDEN_SIZE..][..HIDDEN_SIZE].as_ptr()
    });
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    for block in 0..HIDDEN_SIZE / TILE {
        let off = block * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, the length of `src`, `dst`, and every column.
        unsafe {
            let mut acc = [
                v128_load(src_ptr.add(off).cast::<v128>()),
                v128_load(src_ptr.add(off + LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 2 * LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 3 * LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 4 * LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 5 * LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 6 * LANES).cast::<v128>()),
                v128_load(src_ptr.add(off + 7 * LANES).cast::<v128>()),
            ];
            for col in a_cols {
                for (k, slot) in acc.iter_mut().enumerate() {
                    *slot = i16x8_add(*slot, v128_load(col.add(off + k * LANES).cast::<v128>()));
                }
            }
            for col in r_cols {
                for (k, slot) in acc.iter_mut().enumerate() {
                    *slot = i16x8_sub(*slot, v128_load(col.add(off + k * LANES).cast::<v128>()));
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(dst_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Take the `removed` threat rows off `out` and put the `added` ones on, in place.
///
/// Each threat row is `HIDDEN_SIZE` signed `i8` bytes widened to `i16` via
/// `i16x8_extend_low_i8x16` / `i16x8_extend_high_i8x16` (one 16-byte load feeds
/// two `i16x8` accumulator registers).
#[cfg(feature = "sfnn_threat")]
pub fn apply_threat_rows(out: &mut [i16], weights: &[i8], removed: &[u32], added: &[u32]) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    if removed.is_empty() && added.is_empty() {
        return;
    }
    let rows = weights.len() / HIDDEN_SIZE;
    assert!(
        removed
            .iter()
            .chain(added)
            .all(|&row| (row as usize) < rows),
        "a threat row is out of range"
    );
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and each row slice
        // has `TILE` (64) bytes inside `weights`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(out_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &row in removed {
                let base = w_ptr.add(row as usize * HIDDEN_SIZE + off);
                for p in 0..TILE_REGS / 2 {
                    let raw = v128_load(base.add(p * 16).cast::<v128>());
                    acc[2 * p] = i16x8_sub(acc[2 * p], i16x8_extend_low_i8x16(raw));
                    acc[2 * p + 1] = i16x8_sub(acc[2 * p + 1], i16x8_extend_high_i8x16(raw));
                }
            }
            for &row in added {
                let base = w_ptr.add(row as usize * HIDDEN_SIZE + off);
                for p in 0..TILE_REGS / 2 {
                    let raw = v128_load(base.add(p * 16).cast::<v128>());
                    acc[2 * p] = i16x8_add(acc[2 * p], i16x8_extend_low_i8x16(raw));
                    acc[2 * p + 1] = i16x8_add(acc[2 * p + 1], i16x8_extend_high_i8x16(raw));
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(out_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}
