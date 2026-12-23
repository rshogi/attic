//! Parity of the EWM, threat and clipped-ReLU kernels with the scalar baseline.

use super::*;

/// The fused threat kernel against the scalar one: odd and even row counts, no rows, a
/// row repeated, and weights at both ends of the byte range, so that the paired
/// `maddubs` sum and the wrapping `i16` additions are both exercised.
#[cfg(feature = "sfnn_txd")]
#[test]
fn txd_kernel_matches_scalar() {
    require_avx2!();
    use crate::threat_txd::THREAT_WIDTH;
    let n_rows = 64usize;
    let mut x = 0x1234_5678u32;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    let weights: Vec<i8> = (0..n_rows * THREAT_WIDTH)
        .map(|i| match i % 97 {
            0 => -128,
            1 => 127,
            _ => rnd() as i8,
        })
        .collect();
    let mut perm_weights = weights.clone();
    permute_threat_weights_avx2(&mut perm_weights);
    for count in [0usize, 1, 2, 3, 7, 30, 31, 64, 200] {
        let rows: Vec<u32> = (0..count)
            .map(|_| (rnd() as usize % n_rows) as u32)
            .collect();
        for seed in [0i16, 3, 91] {
            let half = seeded_half(seed);
            let mut want = vec![0u8; EWM_HALF];
            let mut got = vec![0u8; EWM_HALF];
            scalar_post_ft::ewm_one_perspective_txd(&half, &weights, &rows, &mut want);
            // SAFETY: avx2 checked above; `perm_weights` is pre-permuted.
            unsafe { ewm_one_perspective_txd(&half, &perm_weights, &rows, &mut got) };
            assert_eq!(got, want, "{count} rows, seed {seed}");
        }
    }
}

/// Values spanning the clamp boundaries in both directions, so the test
/// covers the saturating and the pass-through paths rather than a middle
/// band where every implementation agrees.
fn seeded_half(seed: i16) -> Vec<i16> {
    (0..HIDDEN_SIZE)
        .map(|i| {
            let v = (i as i32 * 37 + seed as i32) % 700 - 200;
            v as i16
        })
        .collect()
}

#[test]
fn ewm_matches_scalar() {
    require_avx2!();
    for seed in [0i16, 13, 101] {
        let half = seeded_half(seed);
        let mut want = vec![0u8; EWM_HALF];
        let mut got = vec![0u8; EWM_HALF];
        scalar_post_ft::ewm_one_perspective(&half, &mut want);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { ewm_one_perspective(&half, &mut got) };
        assert_eq!(want, got, "seed {seed}");
    }
}

/// The file-scale transform against the scalar one: every pair of accumulator values
/// across the clamp at 127 (and well beyond it, and below zero) must agree.
#[cfg(feature = "sfnn_threat")]
#[test]
fn ewm_file_scale_matches_scalar() {
    require_avx2!();
    for seed in [0i16, 13, 101] {
        let half = seeded_half(seed);
        let mut want = vec![0u8; EWM_HALF];
        let mut got = vec![0u8; EWM_HALF];
        scalar_post_ft::ewm_one_perspective_file_scale(&half, &mut want);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { ewm_one_perspective_file_scale(&half, &mut got) };
        assert_eq!(want, got, "seed {seed}");
    }
    // Every (a, b) in 0..=130 x 0..=130, plus the extremes, laid across the lanes.
    let mut half = vec![0i16; HIDDEN_SIZE];
    let mut pairs = Vec::new();
    for a in -3i16..=130 {
        for b in -3i16..=130 {
            pairs.push((a, b));
        }
    }
    pairs.extend([
        (i16::MAX, i16::MAX),
        (i16::MIN, i16::MAX),
        (i16::MAX, i16::MIN),
    ]);
    for chunk in pairs.chunks(EWM_HALF) {
        half.fill(0);
        for (j, &(a, b)) in chunk.iter().enumerate() {
            half[j] = a;
            half[j + EWM_HALF] = b;
        }
        let mut want = vec![0u8; EWM_HALF];
        let mut got = vec![0u8; EWM_HALF];
        scalar_post_ft::ewm_one_perspective_file_scale(&half, &mut want);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { ewm_one_perspective_file_scale(&half, &mut got) };
        assert_eq!(want, got);
    }
}

#[test]
fn clipped_relu_matches_scalar() {
    require_avx2!();
    // Spans both clamp boundaries and the shift's sign behaviour, and
    // includes a length that is not a multiple of 16 to exercise the tail.
    for len in [16usize, 32, 64, 19] {
        let input: Vec<i32> = (0..len)
            .map(|i| (i as i32 * 977 - 4000).wrapping_mul(13))
            .collect();
        let mut want = vec![0u8; len];
        let mut got = vec![0u8; len];
        scalar_post_ft::clipped_relu(&input, &mut want);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { clipped_relu(&input, &mut got) };
        assert_eq!(want, got, "len {len}");
    }
}

/// The pack reorder is the easiest thing to get wrong and the hardest to
/// see, so pin it directly: a pattern whose every byte is distinct fails
/// loudly if the 64-bit groups come back in the wrong order.
#[test]
fn pack_lane_fix_produces_straight_concatenation() {
    require_avx2!();
    let a: [i16; 16] = std::array::from_fn(|i| i as i16);
    let b: [i16; 16] = std::array::from_fn(|i| (i + 16) as i16);
    // SAFETY: guarded by `require_avx2!`.
    let got: [u8; 32] = unsafe {
        let va = _mm256_loadu_si256(a.as_ptr().cast::<__m256i>());
        let vb = _mm256_loadu_si256(b.as_ptr().cast::<__m256i>());
        let packed = fix_pack_lanes(_mm256_packus_epi16(va, vb));
        let mut out = [0u8; 32];
        _mm256_storeu_si256(out.as_mut_ptr().cast::<__m256i>(), packed);
        out
    };
    let want: [u8; 32] = std::array::from_fn(|i| i as u8);
    assert_eq!(got, want);
}

#[test]
fn clipped_relu_matches_scalar_on_random_i32() {
    require_avx2!();
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for len in [16usize, 19, 32, 33, 48, 64, 100] {
        for round in 0..200 {
            let input: Vec<i32> = (0..len)
                .map(|_| match rng.below(8) {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => 127 << 6,
                    3 => (127 << 6) - 1,
                    4 => -1,
                    // Around the clamp, where the shift and both packs
                    // decide the answer.
                    5 => (rng.below(300) as i32 - 100) << 6,
                    _ => rng.next() as i32,
                })
                .collect();
            let mut want = vec![0u8; len];
            let mut got = vec![0u8; len];
            scalar_post_ft::clipped_relu(&input, &mut want);
            // SAFETY: guarded by `require_avx2!`.
            unsafe { clipped_relu(&input, &mut got) };
            assert_eq!(want, got, "len {len} round {round}");
        }
    }
}

#[test]
fn sqr_clipped_relu_matches_scalar_on_edge_and_random_inputs() {
    require_avx2!();
    let edges: &[i32] = &[
        i32::MIN,
        -100_000,
        -8_192,
        -8_191,
        -8_160,
        -8_159,
        -725,
        -724,
        -1,
        0,
        1,
        724,
        725,
        8_159,
        8_160,
        8_191,
        8_192,
        100_000,
        i32::MAX,
    ];
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
        let mut input = vec![0i32; len];
        for (i, x) in input.iter_mut().enumerate() {
            *x = edges[i % edges.len()];
        }
        let mut want = vec![0u8; len];
        let mut got = vec![0xAAu8; len];
        scalar_post_ft::sqr_clipped_relu(&input, &mut want);
        // SAFETY: guarded by `require_avx2!`.
        unsafe { sqr_clipped_relu(&input, &mut got) };
        assert_eq!(want, got, "sqr_clipped_relu mismatch at len {len}");
    }
}

#[test]
fn sqr_and_clipped_relu_into_matches_scalar_for_sfnn_widths() {
    require_avx2!();
    let edges: &[i32] = &[
        i32::MIN,
        -100_000,
        -8_192,
        -8_191,
        -725,
        -724,
        -64,
        -1,
        0,
        1,
        63,
        64,
        724,
        725,
        8_127,
        8_128,
        8_159,
        8_160,
        8_191,
        8_192,
        100_000,
        i32::MAX,
    ];
    for &(hidden1, fc0_len) in &[(15usize, 16usize), (8, 8), (12, 16)] {
        for offset in 0..edges.len() {
            let fc_0_out: Vec<i32> = (0..fc0_len)
                .map(|i| edges[(i + offset) % edges.len()])
                .collect();
            let mut want = [0u8; 32];
            scalar_post_ft::sqr_clipped_relu(&fc_0_out[..hidden1], &mut want[..hidden1]);
            scalar_post_ft::clipped_relu(&fc_0_out[..hidden1], &mut want[hidden1..2 * hidden1]);
            let mut got = [0xFFu8; 32];
            // SAFETY: guarded by `require_avx2!`.
            unsafe { sqr_and_clipped_relu_into(&fc_0_out, &mut got, hidden1) };
            assert_eq!(
                want, got,
                "fused mismatch hidden1={hidden1} offset={offset}"
            );
        }
    }
}
