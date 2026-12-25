//! Every kernel against its scalar twin, on weights over the whole `i16` range so that sums
//! wrap.

use super::super::scalar;
use super::*;

const COLUMNS: usize = 48;

/// xorshift64.
fn numbers(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    }
}

fn lanes(next: &mut impl FnMut() -> u64, len: usize) -> Vec<i16> {
    (0..len).map(|_| (next() >> 20) as i16).collect()
}

/// `n` feature indices, repeats allowed, as HalfKPE9's padding is a repeat.
fn features(next: &mut impl FnMut() -> u64, n: usize) -> Vec<FeatureIndex> {
    (0..n)
        .map(|_| (next() % COLUMNS as u64) as FeatureIndex)
        .collect()
}

#[test]
fn updates_match_scalar_for_every_number_of_columns() {
    let mut next = numbers(0x9E37_79B9_7F4A_7C15);
    let weights = lanes(&mut next, COLUMNS * HIDDEN_SIZE);
    for a in 0..=20 {
        for r in 0..=20 {
            let (added, removed) = (features(&mut next, a), features(&mut next, r));
            let src = lanes(&mut next, HIDDEN_SIZE);
            let mut want = vec![0; HIDDEN_SIZE];
            scalar::derive_features(&mut want, &src, &weights, &added, &removed);

            let mut got = lanes(&mut next, HIDDEN_SIZE);
            derive_features(&mut got, &src, &weights, &added, &removed);
            assert_eq!(got, want, "derive +{a} -{r}");

            let mut got = src.clone();
            add_sub_features(&mut got, &weights, &added, &removed);
            assert_eq!(got, want, "add_sub +{a} -{r}");

            let mut got = src.clone();
            sub_features(&mut got, &weights, &removed);
            add_features(&mut got, &weights, &added);
            assert_eq!(got, want, "sub then add +{a} -{r}");

            let mut got = src.clone();
            let (first, second) = removed.split_at(r / 2);
            add_sub_sub_features(&mut got, &weights, &added, first, second);
            assert_eq!(got, want, "add_sub_sub +{a} -{r}");

            let (mut entry, mut dst) = (src.clone(), vec![0; HIDDEN_SIZE]);
            apply_diff_and_copy(&mut entry, &mut dst, &weights, &added, &removed);
            assert_eq!(entry, want, "finny entry +{a} -{r}");
            assert_eq!(dst, want, "finny copy +{a} -{r}");
        }
    }
}

#[test]
fn a_refresh_matches_scalar() {
    let mut next = numbers(0x2545_F491_4F6C_DD1D);
    let weights = lanes(&mut next, COLUMNS * HIDDEN_SIZE);
    for n in [0, 1, 2, 37, 38, 40] {
        let (biases, active) = (lanes(&mut next, HIDDEN_SIZE), features(&mut next, n));
        let mut want = biases.clone();
        scalar::add_features(&mut want, &weights, &active);
        let (mut entry, mut dst) = (vec![1; HIDDEN_SIZE], vec![2; HIDDEN_SIZE]);
        refresh_and_copy(&mut entry, &mut dst, &biases, &weights, &active);
        assert_eq!((&entry, &dst), (&want, &want), "{n} features");
    }
}

#[test]
#[should_panic(expected = "out of range")]
fn a_missing_column_is_refused() {
    let weights = vec![0; 2 * HIDDEN_SIZE];
    add_features(&mut vec![0; HIDDEN_SIZE], &weights, &[2]);
}
