use super::*;

/// A fixed stream of values spread over a few orders of magnitude, so that a
/// regrouped sum rounds differently from the right one.
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 40) as f32) / (1u64 << 24) as f32 - 0.5;
            let scale = [1.0e-3, 1.0, 40.0][((state >> 20) % 3) as usize];
            unit * scale
        })
        .collect()
}

/// Every length the shapes use, and the awkward ones either side of a whole
/// number of lanes: the tail is where a SIMD path most easily goes wrong.
const LENGTHS: [usize; 11] = [0, 1, 7, 8, 9, 32, 33, 598, 768, 800, 1196];

#[test]
fn the_avx2_path_is_the_scalar_one_to_the_last_bit() {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    for n in LENGTHS {
        let input = values(n, 1);
        let data = values(4 * n, 2);
        let rows: [&[f32]; 4] = std::array::from_fn(|r| &data[r * n..(r + 1) * n]);
        let want = dots_scalar(rows, &input);
        // SAFETY: the `cfg` is the build enabling AVX2.
        let got = unsafe { dots_avx2(rows, &input) };
        for r in 0..4 {
            assert_eq!(got[r].to_bits(), want[r].to_bits(), "n={n} row {r}");
        }
    }
}

/// The eight rows' lanes added together are each row's own sum to the last bit,
/// at every length of whole registers, with signed zeros and large and small
/// values in the rows.
#[test]
fn the_block_of_eight_is_the_scalar_one_to_the_last_bit() {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    for n in [0usize, 8, 16, 32, 288, 800, 1192] {
        for seed in 0..6u64 {
            let mut input = values(n, 10 + seed);
            let mut data = values(8 * n, 20 + seed);
            // Exact and negative zeros, which a regrouped sum or a different
            // start would show.
            for (i, v) in data.iter_mut().enumerate() {
                match (i + seed as usize) % 11 {
                    0 => *v = 0.0,
                    1 => *v = -0.0,
                    _ => {}
                }
            }
            for (i, v) in input.iter_mut().enumerate() {
                if (i + seed as usize).is_multiple_of(13) {
                    *v = 0.0;
                }
            }
            let rows: [&[f32]; 8] = std::array::from_fn(|r| &data[r * n..(r + 1) * n]);
            let want = dots_scalar(rows, &input);
            // SAFETY: the `cfg` is the build enabling AVX2.
            let got = unsafe { dots_block_avx2(rows, &input) };
            let dispatched = dots_block(rows, &input);
            for r in 0..8 {
                assert_eq!(got[r].to_bits(), want[r].to_bits(), "n={n} row {r}");
                assert_eq!(dispatched[r].to_bits(), want[r].to_bits(), "n={n} row {r}");
            }
        }
    }
}

/// Manaka's own `dot`, typed out again so this file does not import it.
fn manaka_dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let chunks = a.len() / 8;
    for chunk in 0..chunks {
        let base = chunk * 8;
        for lane in 0..8 {
            lanes[lane] += a[base + lane] * b[base + lane];
        }
    }
    let mut total = 0.0f32;
    for lane in lanes {
        total += lane;
    }
    for index in chunks * 8..a.len() {
        total += a[index] * b[index];
    }
    total
}

#[test]
fn dot_is_manakas_grouping() {
    for n in LENGTHS {
        let (a, b) = (values(n, 3), values(n, 4));
        assert_eq!(dot(&a, &b).to_bits(), manaka_dot(&a, &b).to_bits(), "n={n}");
    }
}

/// The rows go through in blocks of eight and then one at a time, and a block
/// must not change what any row's sum is.
#[test]
fn a_layer_is_one_dot_per_row_whatever_the_block() {
    for (rows, n) in [
        (1, 33),
        (4, 8),
        (5, 768),
        (7, 40),
        (32, 768),
        (32, 32),
        (33, 9),
    ] {
        let weights = values(rows * n, 5);
        let bias = values(rows, 6);
        let input = values(n, 7);
        let mut out = vec![0.0f32; rows];
        dense_clip(&weights, &bias, &input, &mut out);
        for row in 0..rows {
            let want =
                (bias[row] + manaka_dot(&weights[row * n..(row + 1) * n], &input)).clamp(0.0, 1.0);
            assert_eq!(out[row].to_bits(), want.to_bits(), "{rows}x{n} row {row}");
        }
    }
}
