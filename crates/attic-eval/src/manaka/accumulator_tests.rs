use super::*;

/// One feature at a time over the whole row, with the order as the inner loop:
/// the form the grouped pass replaced, kept to hold it to the same bits.
fn one_at_a_time(sums: &mut [f32], embed: &[f32], feature: FeatureIndex, sign: f32) {
    let row = &embed[feature as usize * DIM..(feature as usize + 1) * DIM];
    for (channel, &value) in row.iter().enumerate() {
        let mut power = value;
        for k in 0..ORDER {
            sums[k * DIM + channel] += sign * power;
            power *= value;
        }
    }
}

#[cfg(feature = "sym_token")]
#[test]
fn the_position_of_a_token_is_where_iter_position_finds_it() {
    let mut state = 3u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as FeatureIndex % 2400
    };
    for len in 0..=48usize {
        for _ in 0..50 {
            let mut list: Vec<FeatureIndex> = Vec::new();
            while list.len() < len {
                let t = next();
                if !list.contains(&t) {
                    list.push(t);
                }
            }
            for token in list.iter().copied().chain([next(), 0, 2399]) {
                assert_eq!(
                    position_of(&list, token),
                    list.iter().position(|&p| p == token),
                    "len {len} token {token}"
                );
            }
        }
    }
}

#[test]
fn a_batch_of_features_is_the_features_one_at_a_time_to_the_last_bit() {
    // A table of values of the size the embeddings have, spread either side of
    // zero; a feature is a row of it.
    let tokens = 64;
    let mut state = 11u64;
    let embed: Vec<f32> = (0..tokens * DIM)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 1.2
        })
        .collect();
    let mut pick = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as usize % tokens) as FeatureIndex
    };
    for round in 0..200 {
        let removed: Vec<FeatureIndex> = (0..round % 3).map(|_| pick()).collect();
        let added: Vec<FeatureIndex> = (0..round % 5).map(|_| pick()).collect();
        let start = vec![0.25f32; ORDER * DIM];
        let mut want = start.clone();
        // Whatever the destination held is overwritten, not added to.
        let mut got = vec![f32::NAN; ORDER * DIM];
        for &feature in &removed {
            one_at_a_time(&mut want, &embed, feature, -1.0);
        }
        for &feature in &added {
            one_at_a_time(&mut want, &embed, feature, 1.0);
        }
        accumulate(&start, &mut got, &embed, &removed, &added);
        let mut grouped = vec![f32::NAN; ORDER * DIM];
        accumulate_groups(&start, &mut grouped, &embed, &removed, &added);
        for (at, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "round {round} entry {at}");
            assert_eq!(
                grouped[at].to_bits(),
                w.to_bits(),
                "grouped, round {round} entry {at}"
            );
        }
    }
}
