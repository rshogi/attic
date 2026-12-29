//! Parity of the AVX-VNNI affine kernel with the scalar baseline.

use super::*;

/// Inputs over the full byte range, 0 and 255 over-represented: unlike
/// `maddubs`, `vpdpbusd` does not care about the 7-bit bound.
fn random_full_range_inputs(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n)
        .map(|_| match rng.below(6) {
            0 => 0u8,
            1 => 255u8,
            _ => rng.next() as u8,
        })
        .collect()
}

/// Shapes the dense chain uses plus ones that exercise each of the 8-row,
/// 4-row and single-row paths and a padded stride.
const VNNI_SHAPES: [(usize, usize, usize); 11] = [
    (32, 512, 512),
    (32, 32, 32),
    (1, 32, 32),
    (7, 64, 64),
    (8, 64, 64),
    (13, 96, 128),
    (12, 32, 64),
    (4, 32, 64),
    (3, 32, 32),
    (9, 160, 160),
    (17, 224, 256),
];

#[test]
fn affine_u7_vnni_matches_scalar_on_random_data() {
    require_avxvnni!();
    let mut rng = Rng(0xC0FF_EE15_600D_F00D);
    for &(rows, in_dims, padded_in) in &VNNI_SHAPES {
        for round in 0..200 {
            let weights = random_weights(&mut rng, rows * padded_in);
            // Half the rounds use the full byte range, which `affine_u7`
            // may not be given and this kernel may.
            let input = if round % 2 == 0 {
                random_inputs(&mut rng, in_dims)
            } else {
                random_full_range_inputs(&mut rng, in_dims)
            };
            let biases = random_biases(&mut rng, rows);
            let mut want = vec![0i32; rows];
            let mut got = vec![0i32; rows];
            scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
            // SAFETY: guarded by `require_avxvnni!`.
            unsafe { affine_u7_vnni(&mut got, &biases, &weights, &input, in_dims, padded_in) };
            assert_eq!(want, got, "rows {rows} in {in_dims} padded {padded_in}");
        }
    }
}

/// Every extreme product (127 * -128, 127 * 127, 255 * -128, 255 * 127,
/// zeros) with the bias at both ends of `i32`, so the wrapping accumulate
/// is exercised on every shape.
#[test]
fn affine_u7_vnni_is_exact_at_the_extremes() {
    require_avxvnni!();
    for (w, x) in [
        (-128i8, 127u8),
        (127, 127),
        (-128, 255),
        (127, 255),
        (-128, 0),
        (127, 0),
        (-1, 255),
    ] {
        for bias in [0, i32::MAX, i32::MIN, -1, 1] {
            for &(rows, in_dims, padded_in) in &VNNI_SHAPES {
                let weights = vec![w; rows * padded_in];
                let input = vec![x; in_dims];
                let biases = vec![bias; rows];
                let mut want = vec![0i32; rows];
                let mut got = vec![0i32; rows];
                scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
                // SAFETY: guarded by `require_avxvnni!`.
                unsafe { affine_u7_vnni(&mut got, &biases, &weights, &input, in_dims, padded_in) };
                assert_eq!(
                    want, got,
                    "w {w} x {x} bias {bias} rows {rows} in {in_dims}"
                );
            }
        }
    }
}

/// Padding bytes past `in_dims` in a weight row must not reach the sum, and
/// an `in_dims` that is not a multiple of 32 must take the scalar fallback.
#[test]
fn affine_u7_vnni_ignores_padding_and_handles_ragged_widths() {
    require_avxvnni!();
    let mut rng = Rng(0x5EED_0000_1234_ABCD);
    for &(rows, in_dims, padded_in) in &[(4usize, 32usize, 64usize), (5, 48, 64), (9, 40, 64)] {
        let mut weights = random_weights(&mut rng, rows * padded_in);
        for r in 0..rows {
            for i in in_dims..padded_in {
                weights[r * padded_in + i] = 127;
            }
        }
        let input = random_inputs(&mut rng, in_dims);
        let biases = random_biases(&mut rng, rows);
        let mut want = vec![0i32; rows];
        let mut got = vec![0i32; rows];
        scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
        // SAFETY: guarded by `require_avxvnni!`.
        unsafe { affine_u7_vnni(&mut got, &biases, &weights, &input, in_dims, padded_in) };
        assert_eq!(want, got, "rows {rows} in {in_dims} padded {padded_in}");
    }
}
