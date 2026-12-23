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
