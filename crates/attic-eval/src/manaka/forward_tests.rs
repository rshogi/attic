use super::*;

/// The Newton identities as they were written with the channel as the outer
/// loop, then the gain and the clip as a pass of their own: the form the
/// fused pass replaced, kept to hold it to the same bits.
fn channel_outer(p: &[f32], gamma: &[f32]) -> [f32; ORDER * DIM] {
    let mut out = [0.0f32; ORDER * DIM];
    for channel in 0..DIM {
        let mut e = [1.0f32; ORDER + 1];
        for k in 1..=ORDER {
            let mut acc = 0.0f32;
            let mut sign = 1.0f32;
            for j in 1..=k {
                acc += sign * e[k - j] * p[(j - 1) * DIM + channel];
                sign = -sign;
            }
            e[k] = acc / k as f32;
            let at = (k - 1) * DIM + channel;
            out[at] = (e[k] * gamma[at]).clamp(0.0, 1.0);
        }
    }
    out
}

#[test]
fn the_fused_blocks_are_the_channel_at_a_time_ones_to_the_last_bit() {
    let mut state = 9u64;
    let mut next = |scale: f32| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Sums over forty tokens, so a few units either way, with the
        // occasional exact zero and negative zero.
        match (state >> 33) % 17 {
            0 => 0.0,
            1 => -0.0,
            _ => ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale,
        }
    };
    for round in 0..50 {
        let p: Vec<f32> = (0..ORDER * DIM).map(|_| next(12.0)).collect();
        let gamma: Vec<f32> = (0..ORDER * DIM).map(|_| next(3.0)).collect();
        let want = channel_outer(&p, &gamma);
        let mut scalar = [0.0f32; ORDER * DIM];
        power_blocks_scalar(&p, &gamma, &mut scalar);
        let mut dispatched = [0.0f32; ORDER * DIM];
        power_blocks(&p, &gamma, &mut dispatched);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let avx2 = {
            let mut out = [0.0f32; ORDER * DIM];
            // SAFETY: the `cfg` is the build enabling AVX2.
            unsafe { power_blocks_avx2(&p, &gamma, &mut out) };
            out
        };
        for (at, w) in want.iter().enumerate() {
            assert_eq!(
                scalar[at].to_bits(),
                w.to_bits(),
                "scalar, round {round} entry {at}"
            );
            assert_eq!(
                dispatched[at].to_bits(),
                w.to_bits(),
                "dispatched, round {round} entry {at}"
            );
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            assert_eq!(
                avx2[at].to_bits(),
                w.to_bits(),
                "avx2, round {round} entry {at}"
            );
        }
    }
}
