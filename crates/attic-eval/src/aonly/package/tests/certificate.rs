//! Rejections by the numeric range certificate, on both sides of each bound.

use super::assert_rejected;
use super::fixture::Package;
use crate::aonly::{BUCKETS, HIDDEN, WIDTH};

#[test]
fn minus_128_is_rejected_in_feature_weights_only() {
    let mut package = Package::new();
    package.set("ft_base_weight", 2_343 * WIDTH + 1_023, &[0x80]);
    assert_rejected(package.parse(), "-128");

    let mut package = Package::new();
    package.set("fc0_weight", 0, &[0x80]);
    package.parse().unwrap();
}

#[test]
fn accumulator_bound_takes_the_forty_largest_weights_per_lane() {
    // 41 rows on one side of zero: only 40 of them can be active.
    for (weight, bound) in [(127_i8, i16::MAX - 40 * 127), (-127, i16::MIN + 40 * 127)] {
        let mut package = Package::new();
        for row in 0..41 {
            package.set("ft_base_weight", row * WIDTH + 9, &[weight.cast_unsigned()]);
        }
        package.set("ft_bias", 9 * 2, &bound.to_le_bytes());
        package.parse().unwrap();
        let beyond = bound + i16::from(weight.signum());
        package.set("ft_bias", 9 * 2, &beyond.to_le_bytes());
        assert_rejected(package.parse(), "accumulator lane 9");
    }
}

#[test]
fn psqt_sums_and_perspective_difference_must_fit() {
    let check = |values: &[i32]| {
        let mut package = Package::new();
        for (row, value) in values.iter().enumerate() {
            package.set("psqt_weight", (row * BUCKETS + 6) * 4, &value.to_le_bytes());
        }
        package.parse()
    };
    check(&[i32::MAX]).unwrap();
    check(&[-i32::MAX]).unwrap();
    assert_rejected(check(&[i32::MAX, 1]), "PSQT bucket 6");
    assert_rejected(check(&[i32::MIN, -1]), "PSQT bucket 6");
    assert_rejected(check(&[i32::MAX, -1]), "PSQT bucket 6");
    assert_rejected(check(&[i32::MIN]), "PSQT bucket 6");
    // The 41st largest weight does not count.
    let mut values = vec![i32::MAX / 40; 41];
    check(&values).unwrap();
    values[0] = i32::MAX;
    assert_rejected(check(&values), "PSQT bucket 6");
}

#[test]
fn dense_bounds_cover_the_whole_row() {
    for (name, inputs, rows) in [
        ("fc0", WIDTH, BUCKETS * HIDDEN),
        ("fc1", 64, BUCKETS * HIDDEN),
        ("fc2", 128, BUCKETS),
    ] {
        let row = rows - 1;
        // Every input of the last row, well beyond forty of them.
        for (weight, bias) in [
            (1_i8, i32::MAX - 127 * inputs as i32),
            (-1, i32::MIN + 127 * inputs as i32),
        ] {
            let mut package = Package::new();
            let weights = vec![weight.cast_unsigned(); inputs];
            package.set(&format!("{name}_weight"), row * inputs, &weights);
            let bias_name = format!("{name}_bias");
            package.set(&bias_name, row * 4, &bias.to_le_bytes());
            package.parse().unwrap();
            let beyond = bias + i32::from(weight);
            package.set(&bias_name, row * 4, &beyond.to_le_bytes());
            assert_rejected(package.parse(), &format!("{name} row {row}"));
        }
    }
}
