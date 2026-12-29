//! Parity and length checks of the 7-bit affine kernels, dense and sparse.

use super::*;

/// Every shape the KP/HalfKP chain uses (fc_0 512 -> 32, fc_1 32 -> 32,
/// fc_2 32 -> 1), plus ones whose row count is not a multiple of four and
/// whose input is padded, so the single-row path and the padding stride are
/// both exercised.
const AFFINE_SHAPES: [(usize, usize, usize); 8] = [
    (32, 512, 512),
    (32, 32, 32),
    (1, 32, 32),
    (7, 64, 64),
    (5, 96, 128),
    (4, 32, 64),
    (3, 32, 32),
    (9, 160, 160),
];

#[test]
fn affine_u7_matches_scalar_on_random_data() {
    require_avx2!();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for &(rows, in_dims, padded_in) in &AFFINE_SHAPES {
        for _ in 0..200 {
            let weights = random_weights(&mut rng, rows * padded_in);
            let input = random_inputs(&mut rng, in_dims);
            let biases = random_biases(&mut rng, rows);
            let mut want = vec![0i32; rows];
            let mut got = vec![0i32; rows];
            scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
            // SAFETY: guarded by `require_avx2!`; the inputs are all <= 127.
            unsafe { affine_u7(&mut got, &biases, &weights, &input, in_dims, padded_in) };
            assert_eq!(want, got, "rows {rows} in {in_dims} padded {padded_in}");
        }
    }
}

/// The worst cases for `maddubs`' saturating pair sum: every product at its
/// most negative (127 * -128) and at its most positive (127 * 127), with the
/// bias at both ends of `i32` so the wrapping add is exercised too.
#[test]
fn affine_u7_is_exact_at_the_saturation_boundaries() {
    require_avx2!();
    for (w, x) in [(-128i8, 127u8), (127, 127), (-128, 0), (127, 0), (-1, 127)] {
        for bias in [0, i32::MAX, i32::MIN, -1, 1] {
            for &(rows, in_dims, padded_in) in &AFFINE_SHAPES {
                let weights = vec![w; rows * padded_in];
                let input = vec![x; in_dims];
                let biases = vec![bias; rows];
                let mut want = vec![0i32; rows];
                let mut got = vec![0i32; rows];
                scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
                // SAFETY: guarded by `require_avx2!`; the inputs are all <= 127.
                unsafe { affine_u7(&mut got, &biases, &weights, &input, in_dims, padded_in) };
                assert_eq!(
                    want, got,
                    "w {w} x {x} bias {bias} rows {rows} in {in_dims}"
                );
            }
        }
    }
}

/// `affine_u7` must read exactly `in_dims` input bytes and the matching
/// weight columns: bytes past `in_dims` in the weight rows (padding) must
/// not leak into the sum.
#[test]
fn affine_u7_ignores_weight_padding() {
    require_avx2!();
    let (rows, in_dims, padded_in) = (4usize, 32usize, 64usize);
    let mut weights = vec![0i8; rows * padded_in];
    for r in 0..rows {
        for i in 0..in_dims {
            weights[r * padded_in + i] = (r as i8 + 1) * ((i % 5) as i8 - 2);
        }
        for i in in_dims..padded_in {
            weights[r * padded_in + i] = 127;
        }
    }
    let input: Vec<u8> = (0..in_dims).map(|i| (i * 4 % 128) as u8).collect();
    let biases = vec![11i32; rows];
    let mut want = vec![0i32; rows];
    let mut got = vec![0i32; rows];
    scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
    // SAFETY: guarded by `require_avx2!`; the inputs are all <= 127.
    unsafe { affine_u7(&mut got, &biases, &weights, &input, in_dims, padded_in) };
    assert_eq!(want, got);
}

/// Weights small enough that `pair_sums_fit_i16` holds for a 512-input
/// row (which `affine_u7_wide` requires), still hitting the extremes of the
/// range the check allows.
fn random_small_weights(rng: &mut Rng, n: usize, magnitude: u64) -> Vec<i8> {
    (0..n)
        .map(|_| (rng.below(2 * magnitude + 1) as i64 - magnitude as i64) as i8)
        .collect()
}

#[test]
fn affine_u7_wide_matches_scalar_when_the_weights_qualify() {
    require_avx2!();
    let mut rng = Rng(0x0DDB_1A5E_5BAD_5EED);
    let shapes: [(usize, usize, usize); 6] = [
        (32, 512, 512),
        (32, 256, 256),
        (6, 288, 320),
        (5, 32, 32),
        (4, 64, 64),
        (1, 512, 512),
    ];
    let mut accepted = 0;
    for &(rows, in_dims, padded_in) in &shapes {
        for magnitude in [3u64, 10, 20, 40] {
            for _ in 0..100 {
                let weights = random_small_weights(&mut rng, rows * padded_in, magnitude);
                if !scalar_post_ft::pair_sums_fit_i16(&weights, rows, in_dims, padded_in) {
                    continue;
                }
                accepted += 1;
                let input = random_inputs(&mut rng, in_dims);
                let biases = random_biases(&mut rng, rows);
                let mut want = vec![0i32; rows];
                let mut got = vec![0i32; rows];
                scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
                // SAFETY: guarded by `require_avx2!`; inputs <= 127 and the
                // weights passed `pair_sums_fit_i16` just above.
                unsafe { affine_u7_wide(&mut got, &biases, &weights, &input, in_dims, padded_in) };
                assert_eq!(want, got, "rows {rows} in {in_dims} magnitude {magnitude}");
            }
        }
    }
    assert!(accepted > 500, "the generator rarely met the precondition");
}

/// The worst input for the weights the check admits: 127 where the weight is
/// positive and 0 where it is negative drives the `i16` sum to its maximum
/// (and the reverse to its minimum), so a lane sitting exactly at the limit
/// must still come out exact.
#[test]
fn affine_u7_wide_is_exact_at_the_i16_limit() {
    require_avx2!();
    let (rows, in_dims, padded_in) = (4usize, 512usize, 512usize);
    // Lane 0 of every chunk of a group carries 16 weights; 258 in total
    // (the largest sum 127 * w can hold) is 16 weights of 16 plus 2.
    for sign in [1i32, -1] {
        let mut weights = vec![0i8; rows * padded_in];
        for r in 0..rows {
            for chunk in 0..16 {
                for k in 0..2 {
                    weights[r * padded_in + chunk * 32 + k] = (sign * 16) as i8;
                }
            }
            // Two chunk groups of 16 weights each; add 2 to the first.
            weights[r * padded_in] = (sign * 18) as i8;
        }
        assert!(scalar_post_ft::pair_sums_fit_i16(
            &weights, rows, in_dims, padded_in
        ));
        for adversarial in [true, false] {
            let input: Vec<u8> = weights_row_input(&weights[..padded_in], sign, adversarial);
            let biases = vec![0, i32::MAX, i32::MIN, 7];
            let mut want = vec![0i32; rows];
            let mut got = vec![0i32; rows];
            scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, padded_in);
            // SAFETY: guarded by `require_avx2!`; inputs <= 127 and the
            // weights passed `pair_sums_fit_i16` above.
            unsafe { affine_u7_wide(&mut got, &biases, &weights, &input, in_dims, padded_in) };
            assert_eq!(want, got, "sign {sign} adversarial {adversarial}");
        }
    }
}

/// 127 on the bytes whose weight pushes the sum toward its extreme, 0
/// elsewhere (`adversarial`), or the plain all-127 vector.
fn weights_row_input(row: &[i8], sign: i32, adversarial: bool) -> Vec<u8> {
    row.iter()
        .map(|&w| {
            if !adversarial || (w as i32) * sign > 0 {
                127u8
            } else {
                0u8
            }
        })
        .collect()
}

/// The kernels read through raw pointers, so a slice shorter than the shape
/// says must stop them before the first load, in release builds too (the
/// test profile here is release). Each case below would otherwise read past
/// the end of the weights or the input.
#[test]
fn affine_kernels_refuse_inconsistent_lengths() {
    require_avx2!();
    let (rows, in_dims, padded_in) = (8usize, 64usize, 64usize);
    let weights = vec![1i8; rows * padded_in];
    let input = vec![1u8; in_dims];
    let biases = vec![0i32; rows];

    type Kernel = unsafe fn(&mut [i32], &[i32], &[i8], &[u8], usize, usize);
    type Case = (&'static str, Box<dyn Fn()>);
    let mut kernels: Vec<(&str, Kernel)> =
        vec![("affine_u7", affine_u7), ("affine_u7_wide", affine_u7_wide)];
    if std::arch::is_x86_feature_detected!("avxvnni") {
        kernels.push(("affine_u7_vnni", affine_u7_vnni));
    }

    for (name, kernel) in kernels {
        // Each closure is a malformed call; none may return.
        let cases: [Case; 4] = [
            ("short weights", {
                let (b, i) = (biases.clone(), input.clone());
                let w = weights[..weights.len() - 1].to_vec();
                Box::new(move || {
                    let mut out = vec![0i32; rows];
                    // SAFETY: avx2 checked above; the kernel must reject the call.
                    unsafe { kernel(&mut out, &b, &w, &i, in_dims, padded_in) };
                })
            }),
            ("short input", {
                let (b, w) = (biases.clone(), weights.clone());
                let i = input[..in_dims - 1].to_vec();
                Box::new(move || {
                    let mut out = vec![0i32; rows];
                    // SAFETY: as above.
                    unsafe { kernel(&mut out, &b, &w, &i, in_dims, padded_in) };
                })
            }),
            ("short biases", {
                let (w, i) = (weights.clone(), input.clone());
                let b = biases[..rows - 1].to_vec();
                Box::new(move || {
                    let mut out = vec![0i32; rows];
                    // SAFETY: as above.
                    unsafe { kernel(&mut out, &b, &w, &i, in_dims, padded_in) };
                })
            }),
            ("in_dims past padded_in", {
                let (b, w, i) = (biases.clone(), weights.clone(), input.clone());
                Box::new(move || {
                    let mut out = vec![0i32; rows];
                    // SAFETY: as above.
                    unsafe { kernel(&mut out, &b, &w, &i, in_dims + 32, padded_in) };
                })
            }),
        ];
        for (what, call) in cases {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call));
            assert!(outcome.is_err(), "{name} accepted {what}");
        }
    }
}
/// `affine_u7_sparse` must match `scalar_post_ft::affine` bit for bit across
/// all supported output/input shapes, sparsity patterns, and extreme values.
#[test]
fn affine_u7_sparse_matches_scalar() {
    require_avx2!();
    let pack_col_major = |weights_row: &[i8], rows: usize, in_dims: usize| -> Vec<i8> {
        let chunks = in_dims / 4;
        let mut col = vec![0i8; rows * in_dims];
        for c in 0..chunks {
            for r in 0..rows {
                let dst = (c * rows + r) * 4;
                let src = r * in_dims + c * 4;
                col[dst..dst + 4].copy_from_slice(&weights_row[src..src + 4]);
            }
        }
        col
    };

    let mut rng = Rng(0x5A17_F00D_CAFE_BEEF);
    for &(rows, in_dims) in &[
        (8usize, 64usize),
        (16, 32),
        (16, 768),
        (16, 1024),
        (16, 2304),
        (32, 256),
        (32, 512),
        (64, 128),
    ] {
        let weights_row = random_weights(&mut rng, rows * in_dims);
        let weights_col = pack_col_major(&weights_row, rows, in_dims);
        let biases = random_biases(&mut rng, rows);

        // Cover all-zero, sparse (~15% non-zero), dense 7-bit, and extreme 127s.
        let mut sparse_in = vec![0u8; in_dims];
        for x in &mut sparse_in {
            if (rng.next() & 7) == 0 {
                *x = (rng.next() & 0x7F) as u8;
            }
        }
        let dense_in: Vec<u8> = (0..in_dims).map(|_| (rng.next() & 0x7F) as u8).collect();
        let cases = [
            ("zeros", vec![0u8; in_dims]),
            ("sparse", sparse_in),
            ("dense", dense_in),
            ("max127", vec![127u8; in_dims]),
        ];

        for (label, input) in cases {
            let mut want = vec![0i32; rows];
            let mut got = vec![0i32; rows];
            scalar_post_ft::affine(&mut want, &biases, &weights_row, &input, in_dims, in_dims);
            // SAFETY: guarded by `require_avx2!` and shapes satisfy `affine_u7_sparse` preconditions.
            unsafe { affine_u7_sparse(&mut got, &biases, &weights_col, &input) };
            assert_eq!(want, got, "rows {rows} in {in_dims} case {label}");
        }
    }
}

/// `output.len() * padded_in` wrapping around to the weights' length must
/// not pass for a match: 2 * 2^63 wraps to 0, the length of an empty slice.
#[test]
fn affine_shape_check_rejects_a_wrapping_product() {
    let wrapped = std::panic::catch_unwind(|| {
        assert_affine_shape(2, 2, 0, 64, 32, 1usize << (usize::BITS - 1));
    });
    assert!(wrapped.is_err(), "a wrapping rows * padded_in was accepted");
    // And a consistent shape still passes.
    assert_affine_shape(32, 32, 32 * 512, 512, 512, 512);
}
