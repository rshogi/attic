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

const WIDTHS: [usize; 9] = [32, 33, 64, 768, 800, 1196, 1200, 1536, 1];

#[test]
fn the_input_is_quantised_the_same_way_by_both_paths() {
    for n in WIDTHS {
        let x = clipped(n, 1);
        let padded = n.next_multiple_of(LANES);
        let mut want = vec![7u8; padded];
        quantize_input_scalar(&x, &mut want);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            let mut got = vec![7u8; padded];
            // SAFETY: the `cfg` is the build enabling AVX2.
            unsafe { quantize_input_avx2(&x, &mut got) };
            assert_eq!(got, want, "n={n}");
        }
        assert!(
            want[n..].iter().all(|&v| v == 0),
            "the padding is zero, n={n}"
        );
    }
    // The rails land exactly on 0 and 127, and every value keeps its place.
    let x: Vec<f32> = (0..64).map(|i| i as f32 / 127.0).collect();
    let mut out = vec![0u8; 64];
    quantize_input(&x, &mut out);
    assert_eq!(out, (0..64).collect::<Vec<u8>>());
    let mut rails = vec![9u8; 32];
    let mut x = vec![0.0f32; 32];
    x[1] = 1.0;
    quantize_input(&x, &mut rails);
    assert_eq!((rails[0], rails[1]), (0, 127));
}

#[test]
fn the_vector_dot_products_are_the_scalar_one_exactly() {
    for n in [32usize, 64, 768, 800, 1216, 1536] {
        let x: Vec<u8> = stream(n, 2)
            .iter()
            .map(|v| (v.abs() * LEVELS) as u8)
            .collect();
        let data: Vec<i8> = stream(8 * n, 3)
            .iter()
            .map(|v| (v * LEVELS) as i8)
            .collect();
        let rows: [&[i8]; 8] = std::array::from_fn(|r| &data[r * n..(r + 1) * n]);
        let want = dots_scalar(rows, &x);
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: the build is for the host CPU, which has AVX2.
            let maddubs = unsafe { dots_maddubs(rows, &x) };
            assert_eq!(maddubs, want, "vpmaddubsw, n={n}");
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avxvnni"))]
        {
            // SAFETY: the `cfg` is the build enabling AVX-VNNI.
            let vnni = unsafe { dots_vnni(rows, &x) };
            assert_eq!(vnni, want, "vpdpbusd, n={n}");
        }
        assert_eq!(dots(rows, &x), want, "dispatched, n={n}");
    }
}

/// The worst a pair can be for `vpmaddubsw` — the input at its top and both
/// weights at the same extreme — is still the scalar sum: nothing saturates.
#[test]
fn the_extremes_do_not_saturate() {
    let n = 1536;
    let x = vec![LEVELS as u8; n];
    for w in [127i8, -127] {
        let row = vec![w; n];
        let want = i32::from(w) * 127 * n as i32;
        assert_eq!(dots_scalar([row.as_slice()], &x)[0], want);
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: the build is for the host CPU, which has AVX2.
            assert_eq!(unsafe { dots_maddubs([row.as_slice()], &x) }[0], want);
        }
        assert_eq!(dots([row.as_slice()], &x)[0], want, "dispatched, {w}");
    }
}

/// Each row's largest magnitude lands on ±127 and the rest in proportion.
#[test]
fn a_row_is_127_levels_of_its_own_largest_magnitude() {
    let w = vec![0.5f32, -2.0, 1.0, 0.004, 0.0, 0.0, 0.0, 0.0];
    let q = QuantW1I8::new(&w, 2, 4);
    assert_eq!(&q.weights(0)[..4], &[32, -127, 64, 0]);
    assert!(
        q.weights(1).iter().all(|&v| v == 0),
        "a zero row stays zero"
    );
}

#[test]
fn the_layer_is_the_f32_layer_to_within_the_two_roundings() {
    for (rows, cols) in [
        (32usize, 768usize),
        (32, 800),
        (32, 1196),
        (32, 1536),
        (5, 33),
    ] {
        let w: Vec<f32> = stream(rows * cols, 5).iter().map(|v| v * 0.08).collect();
        let bias: Vec<f32> = stream(rows, 6).iter().map(|v| v * 0.2).collect();
        let x = clipped(cols, 7);
        let q = QuantW1I8::new(&w, rows, cols);
        let mut got = vec![0.0f32; rows];
        q.layer_clip_any_width(&x, &bias, &mut got);
        for row in 0..rows {
            let src = &w[row * cols..(row + 1) * cols];
            let max = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let sum: f64 = (0..cols).map(|i| f64::from(src[i]) * f64::from(x[i])).sum();
            let want = (f64::from(bias[row]) + sum).clamp(0.0, 1.0);
            // Each product is off by at most half a weight step times one plus
            // half an input step times the weight: a bound on the sum of all of
            // them, which the real error sits well inside.
            let step = f64::from(max) / 127.0;
            let bound = cols as f64 * (step / 2.0 + f64::from(max) / 254.0);
            let error = (f64::from(got[row]) - want).abs();
            assert!(error <= bound, "{rows}x{cols} row {row}: {error} > {bound}");
            // And it is a rounding, not a different layer: a few hundredths at
            // most for weights of a few hundredths.
            assert!(error < 0.05, "{rows}x{cols} row {row}: error {error}");
        }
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
        (8, 32),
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
            let q = QuantW1I8::new(&w, rows, cols);
            let mut got = vec![0.0f32; rows];
            q.layer_clip_any_width(&x, &bias, &mut got);
            let mut input = vec![0u8; q.stride];
            quantize_input_scalar(&x, &mut input);
            for row in 0..rows {
                let sum = dots_scalar([q.weights(row)], &input)[0];
                let want = (bias[row] + sum as f32 * q.scale[row]).clamp(0.0, 1.0);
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
    let q = QuantW1I8::new(&w, 2, 32);
    let mut out = [9.0f32; 2];
    q.layer_clip_any_width(&clipped(32, 1), &[0.25, -0.25], &mut out);
    assert_eq!(out, [0.25, 0.0]);
}
