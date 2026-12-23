//! WebAssembly SIMD128 feature-transformer accumulate/update kernels.
//!
//! Every operation is `dst = src + Σ added - Σ removed` over `HIDDEN_SIZE`-lane
//! `i16` columns, with wrapping lane arithmetic (`i16x8_add` / `i16x8_sub` wrap
//! exactly like the scalar reference, and the order of columns does not matter).
//!
//! The portable build rewrites the accumulator once per feature column. Here the
//! accumulator is processed in tiles of [`TILE_VECS`] vectors: each tile is
//! loaded from `src` once, every column is applied to it in registers, and it
//! is stored to `dst` once, however many features moved. In-place updates are
//! the case `dst == src`. The Finny forms store each tile a second time, to the
//! accumulator the refreshed cache entry is copied into.

use core::arch::wasm32::*;

use crate::features::FeatureIndex;
use crate::types::HIDDEN_SIZE;

/// `i16` lanes per 128-bit vector.
const LANES: usize = 8;
/// Vectors kept in registers per tile.
const TILE_VECS: usize = 8;
const TILE: usize = TILE_VECS * LANES;

const _: () = assert!(HIDDEN_SIZE.is_multiple_of(LANES));

/// Panic unless every index names a whole column of `weights`, so the raw loads
/// below stay in bounds.
#[inline(always)]
fn check(weights: &[i16], lists: [&[FeatureIndex]; 3]) {
    let rows = weights.len() / HIDDEN_SIZE;
    for list in lists {
        for &idx in list {
            assert!((idx as usize) < rows, "feature column out of range");
        }
    }
}

/// Apply the three column lists to the `T` vectors at lane offset `off`.
///
/// # Safety
/// `dst`/`copy`/`src` are valid for `off + T * LANES` lanes, and every index in the
/// lists satisfies `idx * HIDDEN_SIZE + off + T * LANES <= weights` length.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile<const T: usize>(
    dst: *mut i16,
    copy: Option<*mut i16>,
    src: *const i16,
    weights: *const i16,
    added: &[FeatureIndex],
    removed_a: &[FeatureIndex],
    removed_b: &[FeatureIndex],
    off: usize,
) {
    // SAFETY: see the function's contract.
    unsafe {
        let mut acc = [i16x8_splat(0); T];
        for (k, a) in acc.iter_mut().enumerate() {
            *a = v128_load(src.add(off + k * LANES).cast::<v128>());
        }
        for &idx in added {
            let col = weights.add(idx as usize * HIDDEN_SIZE + off);
            for (k, a) in acc.iter_mut().enumerate() {
                *a = i16x8_add(*a, v128_load(col.add(k * LANES).cast::<v128>()));
            }
        }
        for &idx in removed_a.iter().chain(removed_b) {
            let col = weights.add(idx as usize * HIDDEN_SIZE + off);
            for (k, a) in acc.iter_mut().enumerate() {
                *a = i16x8_sub(*a, v128_load(col.add(k * LANES).cast::<v128>()));
            }
        }
        for (k, a) in acc.into_iter().enumerate() {
            v128_store(dst.add(off + k * LANES).cast::<v128>(), a);
            if let Some(copy) = copy {
                v128_store(copy.add(off + k * LANES).cast::<v128>(), a);
            }
        }
    }
}

/// [`tile`] for exactly `A` added and `R` removed columns, whose base pointers
/// were resolved once outside the tile loop.
///
/// # Safety
/// As [`tile`]; `cols` point at the start of whole `HIDDEN_SIZE` columns.
#[inline(always)]
unsafe fn tile_fixed<const T: usize, const A: usize, const R: usize>(
    dst: *mut i16,
    src: *const i16,
    added: &[*const i16; A],
    removed: &[*const i16; R],
    off: usize,
) {
    // SAFETY: see the function's contract.
    unsafe {
        let mut acc = [i16x8_splat(0); T];
        for (k, a) in acc.iter_mut().enumerate() {
            *a = v128_load(src.add(off + k * LANES).cast::<v128>());
        }
        for col in added {
            for (k, a) in acc.iter_mut().enumerate() {
                *a = i16x8_add(*a, v128_load(col.add(off + k * LANES).cast::<v128>()));
            }
        }
        for col in removed {
            for (k, a) in acc.iter_mut().enumerate() {
                *a = i16x8_sub(*a, v128_load(col.add(off + k * LANES).cast::<v128>()));
            }
        }
        for (k, a) in acc.into_iter().enumerate() {
            v128_store(dst.add(off + k * LANES).cast::<v128>(), a);
        }
    }
}

/// `dst = src + Σ added - Σ removed` for exactly `A` added and `R` removed
/// columns.
///
/// # Safety
/// `dst` and `src` are valid for `HIDDEN_SIZE` lanes (equal or disjoint), and
/// every column pointer addresses `HIDDEN_SIZE` lanes.
#[inline(always)]
unsafe fn apply_fixed<const A: usize, const R: usize>(
    dst: *mut i16,
    src: *const i16,
    weights: &[i16],
    added: [FeatureIndex; A],
    removed: [FeatureIndex; R],
) {
    let w = weights.as_ptr();
    // SAFETY: `check` has bounded every index below `weights.len() / HIDDEN_SIZE`.
    let (a, r) = unsafe {
        (
            added.map(|i| w.add(i as usize * HIDDEN_SIZE)),
            removed.map(|i| w.add(i as usize * HIDDEN_SIZE)),
        )
    };
    let mut off = 0usize;
    // SAFETY: the tile loops cover `[0, HIDDEN_SIZE)` exactly.
    unsafe {
        while off + TILE <= HIDDEN_SIZE {
            tile_fixed::<TILE_VECS, A, R>(dst, src, &a, &r, off);
            off += TILE;
        }
        while off < HIDDEN_SIZE {
            tile_fixed::<1, A, R>(dst, src, &a, &r, off);
            off += LANES;
        }
    }
}

/// `dst = src + Σ added - Σ removed_a - Σ removed_b`, any list lengths, and the
/// same to `copy` if there is one.
///
/// # Safety
/// `dst`, `copy` and `src` are valid for `HIDDEN_SIZE` lanes, every index was checked
/// against `weights` by [`check`], `dst == src` or the two do not overlap, and
/// `copy` overlaps neither.
#[inline(always)]
unsafe fn apply(
    dst: *mut i16,
    copy: Option<*mut i16>,
    src: *const i16,
    weights: &[i16],
    added: &[FeatureIndex],
    removed_a: &[FeatureIndex],
    removed_b: &[FeatureIndex],
) {
    let w = weights.as_ptr();
    let mut off = 0usize;
    // SAFETY: `off + TILE <= HIDDEN_SIZE` for the tiles, and the loop below
    // covers the rest a vector at a time; each column is `HIDDEN_SIZE` long.
    unsafe {
        while off + TILE <= HIDDEN_SIZE {
            tile::<TILE_VECS>(dst, copy, src, w, added, removed_a, removed_b, off);
            off += TILE;
        }
        while off < HIDDEN_SIZE {
            tile::<1>(dst, copy, src, w, added, removed_a, removed_b, off);
            off += LANES;
        }
    }
}

/// Dispatch the arities a move produces to [`apply_fixed`]; anything longer goes
/// through [`apply`].
///
/// # Safety
/// As [`apply`].
#[inline(always)]
unsafe fn apply_dispatch(
    dst: *mut i16,
    src: *const i16,
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    // SAFETY: forwarded contract.
    unsafe {
        match (added, removed) {
            ([a], [r]) => apply_fixed::<1, 1>(dst, src, weights, [*a], [*r]),
            ([a], [r0, r1]) => apply_fixed::<1, 2>(dst, src, weights, [*a], [*r0, *r1]),
            ([a0, a1], [r]) => apply_fixed::<2, 1>(dst, src, weights, [*a0, *a1], [*r]),
            ([a0, a1], [r0, r1]) => apply_fixed::<2, 2>(dst, src, weights, [*a0, *a1], [*r0, *r1]),
            _ => apply(dst, None, src, weights, added, removed, &[]),
        }
    }
}

/// Add each active feature's FT weight column into `out`.
#[inline]
pub fn add_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    check(weights, [indices, &[], &[]]);
    let p = out.as_mut_ptr();
    // SAFETY: `out` is `HIDDEN_SIZE` long, in place (`dst == src`); indices checked.
    unsafe { apply(p, None, p, weights, indices, &[], &[]) }
}

/// Subtract each feature's FT weight column from `out`.
#[inline]
pub fn sub_features(out: &mut [i16], weights: &[i16], indices: &[FeatureIndex]) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    check(weights, [indices, &[], &[]]);
    let p = out.as_mut_ptr();
    // SAFETY: see `add_features`.
    unsafe { apply(p, None, p, weights, &[], indices, &[]) }
}

/// Fused add / sub update, in place.
#[inline]
pub fn add_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    check(weights, [added, removed, &[]]);
    let p = out.as_mut_ptr();
    // SAFETY: see `add_features`.
    unsafe { apply_dispatch(p, p, weights, added, removed) }
}

/// Fused add / sub / sub update, in place.
#[inline]
pub fn add_sub_sub_features(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed_a: &[FeatureIndex],
    removed_b: &[FeatureIndex],
) {
    assert_eq!(out.len(), HIDDEN_SIZE);
    check(weights, [added, removed_a, removed_b]);
    let p = out.as_mut_ptr();
    // SAFETY: see `add_features`.
    unsafe {
        match (added, removed_a, removed_b) {
            ([a], [r0], [r1]) => apply_fixed::<1, 2>(p, p, weights, [*a], [*r0, *r1]),
            _ => apply(p, None, p, weights, added, removed_a, removed_b),
        }
    }
}

/// `dst = src + Σ added - Σ removed` in one pass, with no separate copy.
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
    check(weights, [added, removed, &[]]);
    // SAFETY: both slices are `HIDDEN_SIZE` long and, being a `&mut` and a `&`,
    // do not overlap; indices checked.
    unsafe { apply_dispatch(dst.as_mut_ptr(), src.as_ptr(), weights, added, removed) }
}

/// Finny diff update: apply `added`/`removed` to `entry_acc` in place and copy the result to
/// `dst`, in one pass.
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
    check(weights, [added, removed, &[]]);
    let p = entry_acc.as_mut_ptr();
    // SAFETY: as `add_features`; `dst`, a second `&mut`, overlaps neither.
    unsafe { apply(p, Some(dst.as_mut_ptr()), p, weights, added, removed, &[]) }
}

/// Finny cold refresh: `entry_acc = biases + Σ indices`, copied to `dst`, in one pass.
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
    check(weights, [indices, &[], &[]]);
    let (p, copy) = (entry_acc.as_mut_ptr(), dst.as_mut_ptr());
    // SAFETY: three distinct slices of `HIDDEN_SIZE` lanes; indices checked.
    unsafe { apply(p, Some(copy), biases.as_ptr(), weights, indices, &[], &[]) }
}

/// Take the `removed` threat rows off `out` and put the `added` ones on, in place. A row is
/// `HIDDEN_SIZE` signed bytes; one 16-byte load feeds two accumulator registers.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn apply_threat_rows(out: &mut [i16], weights: &[i8], removed: &[u32], added: &[u32]) {
    const { assert!(HIDDEN_SIZE.is_multiple_of(TILE)) };
    assert_eq!(out.len(), HIDDEN_SIZE);
    let rows = weights.len() / HIDDEN_SIZE;
    assert!(
        removed.iter().chain(added).all(|&r| (r as usize) < rows),
        "a threat row is out of range"
    );
    let (p, w) = (out.as_mut_ptr(), weights.as_ptr());
    for off in (0..HIDDEN_SIZE).step_by(TILE) {
        // SAFETY: `off + TILE <= HIDDEN_SIZE`, the length of `out` and of every row.
        unsafe {
            let mut acc = [i16x8_splat(0); TILE_VECS];
            for (k, a) in acc.iter_mut().enumerate() {
                *a = v128_load(p.add(off + k * LANES).cast::<v128>());
            }
            for &r in removed {
                let row = w.add(r as usize * HIDDEN_SIZE + off);
                for (k, a) in acc.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = v128_load(row.add(k * 16).cast::<v128>());
                    a[0] = i16x8_sub(a[0], i16x8_extend_low_i8x16(v));
                    a[1] = i16x8_sub(a[1], i16x8_extend_high_i8x16(v));
                }
            }
            for &r in added {
                let row = w.add(r as usize * HIDDEN_SIZE + off);
                for (k, a) in acc.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let v = v128_load(row.add(k * 16).cast::<v128>());
                    a[0] = i16x8_add(a[0], i16x8_extend_low_i8x16(v));
                    a[1] = i16x8_add(a[1], i16x8_extend_high_i8x16(v));
                }
            }
            for (k, a) in acc.into_iter().enumerate() {
                v128_store(p.add(off + k * LANES).cast::<v128>(), a);
            }
        }
    }
}
