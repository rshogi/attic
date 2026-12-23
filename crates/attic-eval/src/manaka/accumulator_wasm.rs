use super::{DIM, ORDER};
use crate::tokens::FeatureIndex;

#[cfg(all(
    feature = "sym_token",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn position_of_wasm(list: &[FeatureIndex], token: FeatureIndex) -> Option<usize> {
    use std::arch::wasm32::*;

    let needle = u32x4_splat(token);
    let mut at = 0;
    while at + 4 <= list.len() {
        // SAFETY: `at + 4 <= list.len()`.
        let chunk = unsafe { v128_load(list.as_ptr().add(at).cast()) };
        let mask = i32x4_bitmask(u32x4_eq(chunk, needle));
        if mask != 0 {
            return Some(at + mask.trailing_zeros() as usize);
        }
        at += 4;
    }
    for (offset, &present) in list[at..].iter().enumerate() {
        if present == token {
            return Some(at + offset);
        }
    }
    None
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const TILE_WASM: usize = {
    let groups = DIM / 4;
    let mut tile = if 8 / ORDER > 0 { 8 / ORDER } else { 1 };
    while !groups.is_multiple_of(tile) {
        tile -= 1;
    }
    tile
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn accumulate_wasm(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    use std::arch::wasm32::*;

    const LANES: usize = 4;
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    for &feature in removed.iter().chain(added) {
        assert!(
            (feature as usize + 1) * DIM <= embed.len(),
            "a feature is a row of the embedding"
        );
    }
    for tile in (0..DIM / LANES).step_by(TILE_WASM) {
        let at = tile * LANES;
        let mut sums = [[f32x4_splat(0.0); ORDER]; TILE_WASM];
        for (t, group) in sums.iter_mut().enumerate() {
            for (k, slot) in group.iter_mut().enumerate() {
                // SAFETY: `k * DIM + at + t * 4 + 4 <= ORDER * DIM`.
                *slot = unsafe { v128_load(src.as_ptr().add(k * DIM + at + t * LANES).cast()) };
            }
        }
        for (features, subtract) in [(removed, true), (added, false)] {
            for &feature in features {
                // SAFETY: `(feature + 1) * DIM <= embed.len()` asserted above.
                let row = unsafe { embed.as_ptr().add(feature as usize * DIM + at) };
                for (t, group) in sums.iter_mut().enumerate() {
                    // SAFETY: `at + (t + 1) * 4 <= DIM`.
                    let value = unsafe { v128_load(row.add(t * LANES).cast()) };
                    let mut power = value;
                    for (k, slot) in group.iter_mut().enumerate() {
                        *slot = if subtract {
                            f32x4_sub(*slot, power)
                        } else {
                            f32x4_add(*slot, power)
                        };
                        if k + 1 < ORDER {
                            power = f32x4_mul(power, value);
                        }
                    }
                }
            }
        }
        for (t, group) in sums.iter().enumerate() {
            for (k, &slot) in group.iter().enumerate() {
                // SAFETY: `k * DIM + at + t * 4 + 4 <= ORDER * DIM`.
                unsafe { v128_store(dst.as_mut_ptr().add(k * DIM + at + t * LANES).cast(), slot) };
            }
        }
    }
}
