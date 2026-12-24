//! The power sums: a derive's rows taken out of its parent's sums and put in, `ORDER` powers of each.

use super::super::{DIM, ORDER, POWER_LEN};
use super::FeatureIndex;

/// What a half's power sums start from when they are built rather than derived.
pub(super) static ZERO_SUMS: [f32; POWER_LEN] = [0.0; POWER_LEN];

/// Write into `dst` the power sums `src` holds with the powers of the `removed`
/// features' rows taken out and the `added` ones put in, in that order.
///
/// `src` and `dst` are separate, so a derive reads its parent's sums and writes
/// its own in the same pass and never copies the parent's first; a rebuild
/// passes [`ZERO_SUMS`] as `src`.
///
/// The subtraction is not exact: `add` then `sub` of the same row restores the
/// sum only up to f32 rounding. Every shape composes these deltas from the
/// parent's accumulator at every node (a HalfKP half whose king moved starts
/// again from zero), and the search seeds the root with a fresh
/// [`Accumulator::refresh`](super::Accumulator::refresh) at the start of every search, which is what bounds
/// the drift to a search's depth.
///
/// Eight channels at a time, each group's sums read once from `src`, taken
/// through every feature in turn and written once to `dst`, where doing a
/// feature at a time reads and writes all of the sums for each. A channel sees
/// what it always saw — for each feature in order, `sums_k += sign · v^k` and
/// then the power raised by one more multiplication by `v`, `k` from one to
/// `ORDER` — so the sums are the same bits as copying `src` and updating it in
/// place.
pub(super) fn accumulate(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { accumulate_avx2(src, dst, embed, removed, added) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        accumulate_groups(src, dst, embed, removed, added);
    }
}

/// How many groups of eight channels [`accumulate_avx2`] carries through the
/// features at once: as many as keep their `ORDER` sums, and the row being added, in
/// the sixteen registers, and a whole number of them to a row. Eight for the first
/// order, whose sums are one register a group, and fewer for the higher ones.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const TILE: usize = {
    let groups = DIM / 8;
    let mut tile = if 8 / ORDER > 0 { 8 / ORDER } else { 1 };
    while !groups.is_multiple_of(tile) {
        tile -= 1;
    }
    tile
};

/// [`accumulate_groups`] with a tile of groups taken through the features together,
/// so that a feature's row is found once for the tile where the group at a time
/// finds it again for every group, and the vector instructions are the whole of the
/// loop's body.
///
/// A channel sees what it always saw — for each feature in order, `sums_k += sign ·
/// v^k` and then the power raised by one more multiplication by `v`, `k` from one to
/// `ORDER` — and channels do not read each other, so the sums are the same bits.
///
/// # Safety
/// The running CPU must support AVX2. The `cfg` that compiles this in names it,
/// and the build is for the host CPU, so it does.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    use std::arch::x86_64::*;

    const LANES: usize = 8;
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    // Every row read is `feature · DIM` in, `DIM` long; the check is once per
    // feature and not once per group.
    for &feature in removed.iter().chain(added) {
        assert!(
            (feature as usize + 1) * DIM <= embed.len(),
            "a feature is a row of the embedding"
        );
    }
    for tile in (0..DIM / LANES).step_by(TILE) {
        let at = tile * LANES;
        // `sums[t][k]`: group `t` of the tile, order `k + 1`.
        let mut sums = [[_mm256_setzero_ps(); ORDER]; TILE];
        for (t, group) in sums.iter_mut().enumerate() {
            for (k, slot) in group.iter_mut().enumerate() {
                // SAFETY: `k · DIM + at + t · 8 + 8 <= ORDER · DIM`, which is what
                // `src` holds (asserted above); the load is unaligned.
                *slot = unsafe { _mm256_loadu_ps(src.as_ptr().add(k * DIM + at + t * LANES)) };
            }
        }
        for (features, subtract) in [(removed, true), (added, false)] {
            for &feature in features {
                // SAFETY: the row is `DIM` floats from `feature · DIM`, inside
                // `embed` (asserted above); `at + TILE · 8 <= DIM`.
                let row = unsafe { embed.as_ptr().add(feature as usize * DIM + at) };
                for (t, group) in sums.iter_mut().enumerate() {
                    // SAFETY: as above; the load is unaligned.
                    let value = unsafe { _mm256_loadu_ps(row.add(t * LANES)) };
                    let mut power = value;
                    for (k, slot) in group.iter_mut().enumerate() {
                        *slot = if subtract {
                            _mm256_sub_ps(*slot, power)
                        } else {
                            _mm256_add_ps(*slot, power)
                        };
                        if k + 1 < ORDER {
                            power = _mm256_mul_ps(power, value);
                        }
                    }
                }
            }
        }
        for (t, group) in sums.iter().enumerate() {
            for (k, &slot) in group.iter().enumerate() {
                // SAFETY: as for the loads from `src`, on `dst`.
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(k * DIM + at + t * LANES), slot) };
            }
        }
    }
}

/// [`accumulate`], a group of eight channels at a time; see there. What the AVX2
/// form is held to.
#[allow(dead_code)]
fn accumulate_groups(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    const LANES: usize = 8;
    const _: () = assert!(
        DIM.is_multiple_of(LANES),
        "channels come in whole groups of eight"
    );
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    let row = |feature: FeatureIndex, at: usize| -> [f32; LANES] {
        let base = feature as usize * DIM + at;
        embed[base..base + LANES]
            .try_into()
            .expect("a group of eight")
    };
    for at in (0..DIM).step_by(LANES) {
        let mut group = [[0.0f32; LANES]; ORDER];
        for (k, sum) in group.iter_mut().enumerate() {
            sum.copy_from_slice(&src[k * DIM + at..k * DIM + at + LANES]);
        }
        for (features, sign) in [(removed, -1.0f32), (added, 1.0f32)] {
            for &feature in features {
                let value = row(feature, at);
                let mut power = value;
                for sum in &mut group {
                    for lane in 0..LANES {
                        sum[lane] += sign * power[lane];
                    }
                    for lane in 0..LANES {
                        power[lane] *= value[lane];
                    }
                }
            }
        }
        for (k, sum) in group.iter().enumerate() {
            dst[k * DIM + at..k * DIM + at + LANES].copy_from_slice(sum);
        }
    }
}

#[cfg(test)]
mod tests {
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
}
