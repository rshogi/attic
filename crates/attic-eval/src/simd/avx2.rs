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

/// One-pass derive: `dst = src + sum(added) - sum(removed)`, per lane, wrapping.
///
/// The search derives a child accumulator from its parent on every `do_move`.
/// Copying the parent and then applying the delta in place reads and writes the
/// half twice; here each 128-byte (4-YMM) block is loaded from `src` once, has
/// every column applied in registers, and is stored to `dst` once. The `i16`
/// add/sub wrap and commute, so the order of the columns does not matter and
/// the result equals the copy-then-apply form bit for bit.
///
/// A [`PerspectiveDelta`](crate::features::PerspectiveDelta) carries at most
/// two columns per side, so every combination up to 2 x 2 is its own
/// monomorphization with the column pointers resolved (and bounds-checked)
/// once, outside the chunk loop. Longer lists use an 8-register tiled single
/// pass.
///
/// # Safety
/// The running CPU must support `avx2`. `dst` and `src` must both be
/// `HIDDEN_SIZE` long (asserted).
#[target_feature(enable = "avx2")]
pub unsafe fn derive_features(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(dst.len(), HIDDEN_SIZE);
    assert_eq!(src.len(), HIDDEN_SIZE);
    // SAFETY: the callees need avx2, which this function's attribute grants.
    unsafe {
        match (added, removed) {
            ([], []) => derive_fixed::<0, 0>(dst, src, weights, [], []),
            ([a], []) => derive_fixed::<1, 0>(dst, src, weights, [*a], []),
            ([], [r]) => derive_fixed::<0, 1>(dst, src, weights, [], [*r]),
            ([a], [r]) => derive_fixed::<1, 1>(dst, src, weights, [*a], [*r]),
            ([a0, a1], [r]) => derive_fixed::<2, 1>(dst, src, weights, [*a0, *a1], [*r]),
            ([a], [r0, r1]) => derive_fixed::<1, 2>(dst, src, weights, [*a], [*r0, *r1]),
            ([a0, a1], [r0, r1]) => derive_fixed::<2, 2>(dst, src, weights, [*a0, *a1], [*r0, *r1]),
            _ => derive_tiled(dst, src, weights, added, removed),
        }
    }
}

/// 8-register tiled fallback for [`derive_features`] when `added` or `removed`
/// has more than 2 columns.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn derive_tiled(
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
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(src_ptr.add(off + k * LANES).cast::<__m256i>());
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
                _mm256_storeu_si256(dst_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

/// [`derive_features`] for exactly `A` added and `R` removed columns, unrolled
/// across 4 YMM registers (64 lanes = 128 bytes = 2 cache lines per iteration).
///
/// # Safety
/// See [`derive_features`]; `dst` and `src` are `HIDDEN_SIZE` long.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn derive_fixed<const A: usize, const R: usize>(
    dst: &mut [i16],
    src: &[i16],
    weights: &[i16],
    added: [FeatureIndex; A],
    removed: [FeatureIndex; R],
) {
    const STEP_REGS: usize = 4;
    const STEP: usize = STEP_REGS * LANES;
    const _: () = assert!(HIDDEN_SIZE.is_multiple_of(STEP));

    // Slicing checks each column against `weights` once, here, not per chunk.
    let a_cols: [*const i16; A] =
        std::array::from_fn(|k| weights[added[k] as usize * HIDDEN_SIZE..][..HIDDEN_SIZE].as_ptr());
    let r_cols: [*const i16; R] = std::array::from_fn(|k| {
        weights[removed[k] as usize * HIDDEN_SIZE..][..HIDDEN_SIZE].as_ptr()
    });
    let dst_ptr = dst.as_mut_ptr();
    let src_ptr = src.as_ptr();
    for block in 0..HIDDEN_SIZE / STEP {
        let off = block * STEP;
        // SAFETY: `off + STEP <= HIDDEN_SIZE`, the length of `src`, `dst`
        // and every column.
        unsafe {
            let mut acc = [
                _mm256_loadu_si256(src_ptr.add(off).cast::<__m256i>()),
                _mm256_loadu_si256(src_ptr.add(off + LANES).cast::<__m256i>()),
                _mm256_loadu_si256(src_ptr.add(off + 2 * LANES).cast::<__m256i>()),
                _mm256_loadu_si256(src_ptr.add(off + 3 * LANES).cast::<__m256i>()),
            ];
            for col in a_cols {
                acc[0] =
                    _mm256_add_epi16(acc[0], _mm256_loadu_si256(col.add(off).cast::<__m256i>()));
                acc[1] = _mm256_add_epi16(
                    acc[1],
                    _mm256_loadu_si256(col.add(off + LANES).cast::<__m256i>()),
                );
                acc[2] = _mm256_add_epi16(
                    acc[2],
                    _mm256_loadu_si256(col.add(off + 2 * LANES).cast::<__m256i>()),
                );
                acc[3] = _mm256_add_epi16(
                    acc[3],
                    _mm256_loadu_si256(col.add(off + 3 * LANES).cast::<__m256i>()),
                );
            }
            for col in r_cols {
                acc[0] =
                    _mm256_sub_epi16(acc[0], _mm256_loadu_si256(col.add(off).cast::<__m256i>()));
                acc[1] = _mm256_sub_epi16(
                    acc[1],
                    _mm256_loadu_si256(col.add(off + LANES).cast::<__m256i>()),
                );
                acc[2] = _mm256_sub_epi16(
                    acc[2],
                    _mm256_loadu_si256(col.add(off + 2 * LANES).cast::<__m256i>()),
                );
                acc[3] = _mm256_sub_epi16(
                    acc[3],
                    _mm256_loadu_si256(col.add(off + 3 * LANES).cast::<__m256i>()),
                );
            }
            _mm256_storeu_si256(dst_ptr.add(off).cast::<__m256i>(), acc[0]);
            _mm256_storeu_si256(dst_ptr.add(off + LANES).cast::<__m256i>(), acc[1]);
            _mm256_storeu_si256(dst_ptr.add(off + 2 * LANES).cast::<__m256i>(), acc[2]);
            _mm256_storeu_si256(dst_ptr.add(off + 3 * LANES).cast::<__m256i>(), acc[3]);
        }
    }
}

/// Take the `removed` threat rows off `out` and put the `added` ones on, in place.
///
/// A threat row is `HIDDEN_SIZE` signed bytes, widened to `i16` lane by lane
/// (`vpmovsxbw`) and added unscaled, wrapping like the feature columns. The work is tiled:
/// eight registers (128 lanes) are loaded from `out`, every row of the change goes over
/// them while they stay in registers, and they are stored back. A tile's row slice is 128
/// bytes, two cache lines, so a row is read as a handful of whole lines.
///
/// # Safety
/// The running CPU must support `avx2`. `out` must be `HIDDEN_SIZE` long, and every row in
/// `removed` and `added` must be below `weights.len() / HIDDEN_SIZE` (checked).
#[cfg(feature = "sfnn_threat")]
#[target_feature(enable = "avx2")]
pub unsafe fn apply_threat_rows(out: &mut [i16], weights: &[i8], removed: &[u32], added: &[u32]) {
    const TILE_REGS: usize = 8;
    const TILE: usize = TILE_REGS * LANES;
    const _: () = assert!(HIDDEN_SIZE.is_multiple_of(TILE));

    assert_eq!(out.len(), HIDDEN_SIZE);
    let rows = weights.len() / HIDDEN_SIZE;
    // Checked once here so that the loops below load with plain pointers.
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
        // SAFETY: `off + TILE <= HIDDEN_SIZE = out.len()`, and each row slice starts at
        // `row * HIDDEN_SIZE + off` with `row < rows`, so its `TILE` bytes (16 per register)
        // lie inside `weights`.
        unsafe {
            let mut acc = [_mm256_setzero_si256(); TILE_REGS];
            for (k, slot) in acc.iter_mut().enumerate() {
                *slot = _mm256_loadu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>());
            }
            for &row in removed {
                let base = w_ptr.add(row as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        base.add(k * LANES).cast::<__m128i>(),
                    ));
                    *slot = _mm256_sub_epi16(*slot, w);
                }
            }
            for &row in added {
                let base = w_ptr.add(row as usize * HIDDEN_SIZE + off);
                for (k, slot) in acc.iter_mut().enumerate() {
                    let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        base.add(k * LANES).cast::<__m128i>(),
                    ));
                    *slot = _mm256_add_epi16(*slot, w);
                }
            }
            for (k, slot) in acc.iter().enumerate() {
                _mm256_storeu_si256(out_ptr.add(off + k * LANES).cast::<__m256i>(), *slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::scalar;

    /// Skip unless the CPU has AVX2, so the parity checks run where they can
    /// and are skipped — not failed — elsewhere.
    macro_rules! require_avx2 {
        () => {
            if !std::arch::is_x86_feature_detected!("avx2") {
                eprintln!("skipping AVX2 parity test: avx2 unavailable");
                return;
            }
        };
    }

    const FEATURES: usize = 6;

    fn fill_weights(weights: &mut [i16], seed: i16) {
        for (i, slot) in weights.iter_mut().enumerate() {
            // Spread across the i16 range so wrapping is actually exercised.
            *slot = (i as i16)
                .wrapping_mul(31)
                .wrapping_add(seed)
                .wrapping_mul(7);
        }
    }

    fn seeded_out(seed: i16) -> Vec<i16> {
        (0..HIDDEN_SIZE)
            .map(|i| (i as i16).wrapping_mul(17).wrapping_add(seed))
            .collect()
    }

    fn corpus() -> (Vec<i16>, Vec<FeatureIndex>) {
        let mut weights = vec![0i16; FEATURES * HIDDEN_SIZE];
        fill_weights(&mut weights, 13);
        (weights, (0..FEATURES as FeatureIndex).collect())
    }

    #[test]
    fn add_features_matches_scalar() {
        require_avx2!();
        let (weights, indices) = corpus();
        let mut want = seeded_out(3);
        let mut got = want.clone();
        scalar::add_features(&mut want, &weights, &indices);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { add_features(&mut got, &weights, &indices) };
        assert_eq!(want, got);
    }

    #[test]
    fn sub_features_matches_scalar() {
        require_avx2!();
        let (weights, indices) = corpus();
        let mut want = seeded_out(5);
        let mut got = want.clone();
        scalar::sub_features(&mut want, &weights, &indices);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { sub_features(&mut got, &weights, &indices) };
        assert_eq!(want, got);
    }

    #[test]
    fn add_sub_features_matches_scalar() {
        require_avx2!();
        let (weights, indices) = corpus();
        let (added, removed) = indices.split_at(2);
        let mut want = seeded_out(7);
        let mut got = want.clone();
        scalar::add_sub_features(&mut want, &weights, added, removed);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { add_sub_features(&mut got, &weights, added, removed) };
        assert_eq!(want, got);
    }

    #[test]
    fn add_sub_sub_features_matches_scalar() {
        require_avx2!();
        let (weights, indices) = corpus();
        let (added, rest) = indices.split_at(2);
        let (removed_a, removed_b) = rest.split_at(2);
        let mut want = seeded_out(11);
        let mut got = want.clone();
        scalar::add_sub_sub_features(&mut want, &weights, added, removed_a, removed_b);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { add_sub_sub_features(&mut got, &weights, added, removed_a, removed_b) };
        assert_eq!(want, got);
    }
    #[test]
    fn derive_features_matches_copy_then_apply_for_every_arity() {
        require_avx2!();
        let (weights, indices) = corpus();
        let src = seeded_out(19);
        // Every (added, removed) length up to 3 each, so the fixed-size
        // monomorphizations and the long-list fallback are all exercised.
        for na in 0..=3usize {
            for nr in 0..=3usize {
                let added = &indices[..na];
                let removed = &indices[3..3 + nr];
                let mut want = src.clone();
                scalar::sub_features(&mut want, &weights, removed);
                scalar::add_features(&mut want, &weights, added);
                let mut got = vec![0x5555i16; HIDDEN_SIZE];
                // SAFETY: guarded by `require_avx2!`.
                unsafe { derive_features(&mut got, &src, &weights, added, removed) };
                assert_eq!(want, got, "added {na} removed {nr}");
            }
        }
    }

    /// The AVX2 threat-row kernel against the scalar one, over rows with every byte value
    /// and an accumulator near the `i16` limits, so that the widening and the wrap both
    /// matter.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn apply_threat_rows_matches_scalar() {
        require_avx2!();
        const ROWS: usize = 12;
        let weights: Vec<i8> = (0..ROWS * HIDDEN_SIZE)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as i8)
            .collect();
        assert!(weights.contains(&i8::MIN) && weights.contains(&i8::MAX));
        let init: Vec<i16> = (0..HIDDEN_SIZE)
            .map(|i| match i % 4 {
                0 => i16::MAX - (i % 7) as i16,
                1 => i16::MIN + (i % 5) as i16,
                _ => (i as i16).wrapping_mul(97),
            })
            .collect();
        let shapes: [(&[u32], &[u32]); 5] = [
            (&[], &[]),
            (&[], &[0, 3, 11]),
            (&[2, 5], &[]),
            (&[1, 4, 9], &[0, 4, 10, 11]),
            (&[7, 7], &[7, 7, 7]),
        ];
        for (removed, added) in shapes {
            let mut want = init.clone();
            scalar::apply_threat_rows(&mut want, &weights, removed, added);
            let mut got = init.clone();
            // SAFETY: guarded by `require_avx2!`.
            unsafe { apply_threat_rows(&mut got, &weights, removed, added) };
            assert_eq!(want, got, "removed {removed:?} added {added:?}");
        }
    }

    /// A row put on and taken off again leaves the accumulator as it was.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn apply_threat_rows_undoes_itself() {
        require_avx2!();
        let weights: Vec<i8> = (0..3 * HIDDEN_SIZE).map(|i| (i * 31) as i8).collect();
        let init = seeded_out(29);
        let mut got = init.clone();
        // SAFETY: guarded by `require_avx2!`.
        unsafe {
            apply_threat_rows(&mut got, &weights, &[], &[0, 1, 2]);
            apply_threat_rows(&mut got, &weights, &[2, 0, 1], &[]);
        }
        assert_eq!(got, init);
    }

    #[cfg(feature = "sfnn_threat")]
    #[test]
    #[should_panic(expected = "out of range")]
    fn apply_threat_rows_refuses_a_row_past_the_block() {
        require_avx2!();
        let weights = vec![0i8; 2 * HIDDEN_SIZE];
        let mut out = seeded_out(1);
        // SAFETY: guarded by `require_avx2!`; the call panics before touching memory.
        unsafe { apply_threat_rows(&mut out, &weights, &[], &[2]) };
    }

    /// The same column on both sides must cancel exactly, wrapping included.
    #[test]
    fn derive_features_cancels_a_column_added_and_removed() {
        require_avx2!();
        let (weights, _) = corpus();
        let src = seeded_out(23);
        let mut got = vec![0i16; HIDDEN_SIZE];
        // SAFETY: guarded by `require_avx2!`.
        unsafe { derive_features(&mut got, &src, &weights, &[4], &[4]) };
        assert_eq!(got, src);
    }
}
