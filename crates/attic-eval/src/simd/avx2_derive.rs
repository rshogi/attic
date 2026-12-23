#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

use super::{LANES, TILE, TILE_REGS};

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
