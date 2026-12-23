use super::*;

/// A fixed stream of numbers in `[-1, 1)`, with a few exact zeros.
fn stream(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            match (state >> 33) % 11 {
                0 => 0.0,
                _ => ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0,
            }
        })
        .collect()
}

/// An input as the head sees it: every entry in `[0, 1]`, a good share of them
/// on the rails.
fn clipped(count: usize, seed: u64) -> Vec<f32> {
    stream(count, seed)
        .into_iter()
        .map(|v| (v * 1.6 + 0.5).clamp(0.0, 1.0))
        .collect()
}

const WIDTHS: [usize; 8] = [16, 17, 33, 768, 800, 1196, 1200, 1];

#[test]
fn the_input_is_quantised_the_same_way_by_both_paths() {
    for n in WIDTHS {
        let x = clipped(n, 1);
        let padded = n.next_multiple_of(LANES);
        let mut want = vec![7i16; padded];
        quantize_input_scalar(&x, &mut want);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let mut got = vec![7i16; padded];
            // SAFETY: the `cfg` is the build enabling AVX2.
            unsafe { quantize_input_avx2(&x, &mut got) };
            assert_eq!(got, want, "n={n}");
        }
        assert!(
            want[n..].iter().all(|&v| v == 0),
            "the padding is zero, n={n}"
        );
        // The rails land exactly on 0 and INPUT_LEVELS.
        let mut rails = vec![0i16; 16];
        let mut x = vec![0.0f32; 16];
        x[1] = 1.0;
        quantize_input(&x, &mut rails);
        assert_eq!((rails[0], rails[1]), (0, INPUT_LEVELS as i16));
    }
}

#[test]
fn the_vector_dot_products_are_the_scalar_one_exactly() {
    for n in [16usize, 32, 768, 800, 1200] {
        let x: Vec<i16> = stream(n, 2).iter().map(|v| (v * 4096.0) as i16).collect();
        let data: Vec<i16> = stream(8 * n, 3)
            .iter()
            .map(|v| (v * 32767.0) as i16)
            .collect();
        let rows: [&[i16]; 8] = std::array::from_fn(|r| &data[r * n..(r + 1) * n]);
        let want = dots_scalar(rows, &x);
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: the build is for the host CPU, which has AVX2.
            let madd = unsafe { dots_madd(rows, &x) };
            assert_eq!(madd, want, "vpmaddwd, n={n}");
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avxvnni"))]
        {
            // SAFETY: the `cfg` is the build enabling AVX-VNNI.
            let vnni = unsafe { dots_vnni(rows, &x) };
            assert_eq!(vnni, want, "vpdpwssd, n={n}");
        }
        assert_eq!(dots(rows, &x), want, "dispatched, n={n}");
    }
}

/// The bound in `row_levels`, held to the worst input a row can be given: each
/// positive weight against 4096 and each negative one against zero, and the
/// reverse. If the row total is exact (equal to the same sum in `i64`) it did
/// not wrap, whatever the partial sums did.
#[test]
fn a_row_total_cannot_overflow_an_i32() {
    // Rows built to be hard: big weights, all one sign, a few huge outliers.
    for (name, cols, make) in [
        (
            "all positive",
            1196usize,
            (|_: usize, v: f32| v.abs()) as fn(usize, f32) -> f32,
        ),
        ("all negative", 1196, |_, v| -v.abs()),
        ("mixed", 1196, |_, v| v),
        ("outlier", 800, |i, v| if i == 5 { 40.0 } else { v * 0.01 }),
        ("narrow", 33, |_, v| v.abs()),
    ] {
        let rows = 6;
        let w: Vec<f32> = stream(rows * cols, 9)
            .iter()
            .enumerate()
            .map(|(i, &v)| make(i % cols, v))
            .collect();
        let q = QuantW1::new(&w, rows, cols);
        for row in 0..rows {
            let weights = q.weights(row);
            for sign in [1i32, -1] {
                // The input that maximises `sign · total`: full where `sign · w`
                // is positive.
                let x: Vec<i16> = (0..q.stride())
                    .map(|i| {
                        if i < cols && sign * i32::from(weights[i]) > 0 {
                            INPUT_LEVELS as i16
                        } else {
                            0
                        }
                    })
                    .collect();
                let exact: i64 = weights
                    .iter()
                    .zip(&x)
                    .map(|(&w, &x)| i64::from(w) * i64::from(x))
                    .sum();
                assert!(
                    exact.abs() <= i64::from(i32::MAX),
                    "{name} row {row}: the worst total {exact} does not fit"
                );
                assert_eq!(i64::from(q.row_total(row, &x)), exact, "{name} row {row}");
            }
        }
    }
}

/// The levels a row gets follow from its weights and nothing else: the most that
/// keep the worst total inside an `i32`, never more than an `i16` holds.
#[test]
fn a_row_gets_the_most_levels_that_fit() {
    // Small weights, a few of them: fits every level an `i16` has.
    let few = vec![0.0f32, 1.0, -1.0, 0.0];
    let q = QuantW1::new(&few, 1, 4);
    assert_eq!(
        q.weights(0).iter().map(|v| v.unsigned_abs()).max(),
        Some(32_767)
    );

    // Rows that cannot: the top level shrinks as the weights' sum grows, and the
    // worst total for it stays inside `i32` while one level more would not.
    for cols in [512usize, 800, 1196] {
        let w: Vec<f32> = stream(cols, 4)
            .iter()
            .map(|v| v.abs() * 0.1 + 0.02)
            .collect();
        let q = QuantW1::new(&w, 1, cols);
        let weights = q.weights(0);
        let top = weights.iter().map(|v| v.unsigned_abs()).max().unwrap();
        assert!((1..32_767).contains(&top), "{cols}: {top}");
        let total: i64 = weights.iter().map(|&v| i64::from(v)).sum::<i64>() * INPUT_LEVELS as i64;
        assert!(
            total <= i64::from(i32::MAX),
            "{cols}: the worst total {total} overflows"
        );
        // Within a few percent of the bound, so a row is not being given fewer
        // levels than it must (rounding takes half a level per weight off).
        assert!(
            total as f64 > 0.9 * f64::from(i32::MAX),
            "{cols}: the bound is far from tight ({total})"
        );
    }
}

#[test]
fn the_layer_is_the_f32_layer_to_within_the_two_roundings() {
    for (rows, cols) in [(32usize, 768usize), (32, 800), (32, 1196), (5, 33)] {
        let w: Vec<f32> = stream(rows * cols, 5).iter().map(|v| v * 0.08).collect();
        let bias: Vec<f32> = stream(rows, 6).iter().map(|v| v * 0.2).collect();
        let x = clipped(cols, 7);
        let q = QuantW1::new(&w, rows, cols);
        let mut got = vec![0.0f32; rows];
        q.layer_clip_any_width(&x, &bias, &mut got);
        let mut worst = 0.0f64;
        for row in 0..rows {
            let sum: f64 = (0..cols)
                .map(|i| f64::from(w[row * cols + i]) * f64::from(x[i]))
                .sum();
            let want = (f64::from(bias[row]) + sum).clamp(0.0, 1.0);
            worst = worst.max((f64::from(got[row]) - want).abs());
        }
        // Input rounding is at most half of 1/4096 per entry against weights of
        // a few hundredths, summed over `cols`; weight rounding is far smaller.
        assert!(worst < 2.0e-3, "{rows}x{cols}: worst error {worst}");
        println!("{rows}x{cols}: worst |error| {worst:.2e}");
        // The scale is what turns a total into the layer's sum.
        assert!(q.scale(0) > 0.0);
    }
}

/// The layer is its rows' scalar sums finished one at a time, to the last bit:
/// the block of eight is only a way of doing the same sums together.
#[test]
fn the_layer_is_the_scalar_rows_to_the_last_bit() {
    for (rows, cols) in [
        (32usize, 288usize),
        (32, 768),
        (32, 800),
        (16, 64),
        (8, 16),
        (13, 33),
        (5, 33),
        (1, 1),
    ] {
        for seed in 0..4u64 {
            let w: Vec<f32> = stream(rows * cols, 11 + seed)
                .iter()
                .map(|v| v * 0.3)
                .collect();
            // A bias that puts rows below zero, inside the range and above one.
            let bias: Vec<f32> = stream(rows, 21 + seed).iter().map(|v| v * 1.5).collect();
            let x = clipped(cols, 31 + seed);
            let q = QuantW1::new(&w, rows, cols);
            let mut got = vec![0.0f32; rows];
            q.layer_clip_any_width(&x, &bias, &mut got);
            let mut input = vec![0i16; q.stride()];
            quantize_input_scalar(&x, &mut input);
            for row in 0..rows {
                let sum = dots_scalar([q.weights(row)], &input)[0];
                let want = (bias[row] + sum as f32 * q.scale(row)).clamp(0.0, 1.0);
                assert_eq!(
                    got[row].to_bits(),
                    want.to_bits(),
                    "{rows}x{cols} seed {seed} row {row}"
                );
            }
        }
    }
}

#[test]
fn a_zero_row_stays_zero() {
    let w = vec![0.0f32; 2 * 32];
    let q = QuantW1::new(&w, 2, 32);
    let mut out = [9.0f32; 2];
    q.layer_clip_any_width(&clipped(32, 1), &[0.25, -0.25], &mut out);
    assert_eq!(out, [0.25, 0.0]);
}
