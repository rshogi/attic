//! WebAssembly SIMD128 feature-transformer accumulate/update kernels.
//!
//! Mirrors [`crate::simd::avx2`] on 128-bit `v128` vectors (8 `i16` lanes per
//! register). Tiling 8 `v128` accumulators per pass processes 64 `i16` lanes
//! (128 bytes = 2 cache lines) per tile while staying within 10 XMM registers
//! under V8/TurboFan on x86_64.
//!
//! `i16x8_add` / `i16x8_sub` wrap on overflow identically to the scalar
//! baseline and AVX2 kernels, preserving bit-identical accumulator values.

use std::arch::wasm32::*;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

const LANES: usize = 8;
const TILE_REGS: usize = 8;
const TILE: usize = TILE_REGS * LANES;
const _: () = assert!(HIDDEN_SIZE.is_multiple_of(TILE));

/// Add each active feature's FT weight column into `out`.
pub fn add_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    if indices.is_empty() {
        return;
    }
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        indices.iter().all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(out_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_add(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(out_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Subtract each feature's FT weight column from `out`.
pub fn sub_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    if indices.is_empty() {
        return;
    }
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        indices.iter().all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(out_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_sub(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(out_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Fused add/sub delta in a single 8-register tiled pass.
pub fn add_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    if added.is_empty() && removed.is_empty() {
        return;
    }
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        added
            .iter()
            .chain(removed)
            .all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(out_ptr.add(off + k * LANES).cast::<v128>());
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
                v128_store(out_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Fused single-add / double-sub delta (capture-style updates).
pub fn add_sub_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed_a: &[FeatureIndex],
    removed_b: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        added
            .iter()
            .chain(removed_a)
            .chain(removed_b)
            .all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let out_ptr = out.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(out_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &idx in added {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_add(*slot, w);
                }
            }
            for &idx in removed_a {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_sub(*slot, w);
                }
            }
            for &idx in removed_b {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_sub(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(out_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Fused Finny diff update + copy in a single 8-register tiled pass.
pub fn apply_diff_and_copy(
    entry_acc: &mut [i16],
    dst: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(entry_acc.len(), HIDDEN_SIZE);
    assert_eq!(dst.len(), HIDDEN_SIZE);
    if added.is_empty() && removed.is_empty() {
        dst.copy_from_slice(entry_acc);
        return;
    }
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        added
            .iter()
            .chain(removed)
            .all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let entry_ptr = entry_acc.as_mut_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(entry_ptr.add(off + k * LANES).cast::<v128>());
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
                v128_store(entry_ptr.add(off + k * LANES).cast::<v128>(), *slot);
                v128_store(dst_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

/// Fused Finny cold refresh + copy in a single 8-register tiled pass.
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
    let cols = weights.len() / HIDDEN_SIZE;
    assert!(
        indices.iter().all(|&idx| (idx as usize) < cols),
        "feature index out of range"
    );
    let entry_ptr = entry_acc.as_mut_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let b_ptr = biases.as_ptr();
    let w_ptr = weights.as_ptr();
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, and every `idx < cols`.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = v128_load(b_ptr.add(off + k * LANES).cast::<v128>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = v128_load(col.add(k * LANES).cast::<v128>());
                    *slot = i16x8_add(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                v128_store(entry_ptr.add(off + k * LANES).cast::<v128>(), *slot);
                v128_store(dst_ptr.add(off + k * LANES).cast::<v128>(), *slot);
            }
        }
    }
}

#[path = "wasm_derive.rs"]
mod wasm_derive;
pub use wasm_derive::*;
