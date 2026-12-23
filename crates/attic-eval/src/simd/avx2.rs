//! AVX2 feature-transformer accumulate/update kernels.
//!
//! The same four operations as [`crate::simd::avx512`], on 256-bit registers.
//! This is the backend Zen2 gets: EPYC 7742 has AVX2 but no AVX-512 at all, so
//! without these the accumulator update — the most frequent work in the whole
//! evaluation — runs scalar while the reference build it is compared against
//! runs `64AVX2`.
//!
//! The port is mechanical: these kernels are pure element-wise `i16` add/sub
//! over contiguous columns. There are no mask registers to emulate, no
//! narrowing converts, and no lane-crossing shuffles — the three things that
//! make the post-FT kernels hard. Halving the lane count is the whole change.
//!
//! Both shapes divide evenly: `1536 / 16 = 96` and `2304 / 16 = 144`, so no
//! tail handling is needed.
//!
//! `wrapping_add`/`wrapping_sub` semantics carry over: `_mm256_add_epi16` wraps
//! on overflow exactly as the scalar baseline does, which the parity tests pin.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

mod derive;
#[cfg(test)]
mod tests;

// Which kernels have a caller depends on the target features and the shape, as with the
// `dead_code` allowance on this module.
#[allow(unused_imports)]
pub use derive::*;

const LANES: usize = 16;
const TILE_REGS: usize = 8;
const TILE: usize = TILE_REGS * LANES;
const _: () = assert!(HIDDEN_SIZE.is_multiple_of(TILE));

/// # Safety
/// The running CPU must support `avx2`. `out` and every referenced weight
/// column must be `HIDDEN_SIZE` long.
#[target_feature(enable = "avx2")]
pub unsafe fn add_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// # Safety
/// See [`add_features`].
#[target_feature(enable = "avx2")]
pub unsafe fn sub_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// # Safety
/// See [`add_features`].
#[target_feature(enable = "avx2")]
pub unsafe fn add_sub_features(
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
    // 8-register tiled pass (128 lanes = 256 bytes per tile): each accumulator
    // tile is loaded once, updated across all added and removed columns in
    // registers, and stored once.
    for tile in 0..HIDDEN_SIZE / TILE {
        let off = tile * TILE;
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and every `idx < cols`.
        unsafe {
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in removed {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for &idx in added {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// # Safety
/// See [`add_features`].
#[target_feature(enable = "avx2")]
pub unsafe fn add_sub_sub_features(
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in added {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for &idx in removed_a {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for &idx in removed_b {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// Fused Finny diff update + copy: updates `entry_acc` in place with
/// `sum(added) - sum(removed)` and simultaneously writes the result to `dst`
/// in a single 8-register tiled pass.
///
/// # Safety
/// The running CPU must support `avx2`. `entry_acc` and `dst` must be
/// `HIDDEN_SIZE` long.
#[target_feature(enable = "avx2")]
pub unsafe fn apply_diff_and_copy(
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(entry_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in removed {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for &idx in added {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(entry_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
                _mm256_storeu_si256(dst_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// Fused Finny cold refresh + copy: computes `biases + sum(indices)` in a
/// single 8-register tiled pass and writes the result to both `entry_acc` and
/// `dst`.
///
/// # Safety
/// The running CPU must support `avx2`. `entry_acc`, `dst`, and `biases` must
/// be `HIDDEN_SIZE` long.
#[target_feature(enable = "avx2")]
pub unsafe fn refresh_and_copy(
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(b_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &idx in indices {
                let col = w_ptr.add(idx as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(col.add(k * LANES).cast::<__m256i>());
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(entry_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
                _mm256_storeu_si256(dst_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}
