//! A load-time renumbering of the transformer lanes that leaves fc_0's sparse input with fewer
//! non-zero chunks.
//!
//! The sparse fc_0 ([`affine_u7_sparse`](crate::simd)) skips its input four bytes at a time:
//! a 4-byte chunk costs a broadcast, the chunk's weight loads and the multiplies whenever any
//! one of its bytes is non-zero. In the networks as trained, a quarter of the bytes are
//! non-zero but they are spread so that two thirds of the chunks hold one. Which lane pair
//! sits at which byte is arbitrary, though: renumber the pairs (the biases' and every weight
//! row's lanes, and fc_0's input columns with them) and each evaluation computes the same sums
//! in another order. fc_0 accumulates in wrapping `i32`, the transformer in wrapping `i16`
//! lane by lane, so the result is the same bit for bit whatever the order
//! (`NnueNetwork::reorder_ft_lanes`).
//!
//! The order is picked so that bytes that are non-zero in the same positions share chunks:
//! the bytes are measured over a fixed set of positions (a seeded random playout from the
//! start, the same at every load), sorted by how often they are non-zero, and then improved by
//! swapping bytes between chunks while that lowers the count of non-zero chunks over the set.
//! On the 1024 network this takes the non-zero chunks of a held-out set from 172 to about 133
//! of 256. The order only ever changes how fast an evaluation is.
//!
//! Under Rijin's shape the threat rows are added onto the first `threat_txd::HALF_WIDTH`
//! pairs alone, and the kernel that adds them reads those pairs in place, so they are ordered
//! among themselves and the other pairs among themselves; the rows' columns move with their
//! pairs.
//! The bytes are measured with the threats added, as the evaluation sees them.

use attic_state::{Move, Position};

use crate::transformer::{Accumulator, FT_OUTPUT_DIMS};
use crate::types::NnueNetwork;

/// Lane pairs per half, one fc_0 input byte each.
const HALF: usize = FT_OUTPUT_DIMS / 2;
/// Bytes of one fc_0 input chunk.
const CHUNK: usize = 4;
/// Playouts and their length: about 3,800 positions, so 7,600 halves.
const GAMES: usize = 32;
const PLIES: usize = 120;
/// Swap attempts of the local search.
const SWAPS: usize = 150_000;
/// Pairs `0..FIXED` are ordered among themselves (Rijin's threat pairs), the rest among
/// themselves.
#[cfg(feature = "sfnn_txd")]
const FIXED: usize = crate::threat_txd::HALF_WIDTH;
#[cfg(not(feature = "sfnn_txd"))]
const FIXED: usize = 0;
const _: () = assert!(FIXED.is_multiple_of(CHUNK) && FIXED < HALF);

/// `net` with its lanes in the order [`choose`] finds.
pub(crate) fn reorder(net: NnueNetwork) -> NnueNetwork {
    // The order would be the identity, and finding that out takes a debug build tens of seconds.
    if transformer_is_zero(&net) {
        return net;
    }
    let order = choose(&net);
    net.reorder_ft_lanes(&order)
}

/// Whether every transformer parameter is zero, as in a placeholder network. Every byte
/// [`activity`] samples is then zero, so all pairs tie and no swap lowers the cost.
fn transformer_is_zero(net: &NnueNetwork) -> bool {
    // Whole slices are compared, which stays fast without optimisation.
    fn zero<T: Copy + Default + Eq>(values: &[T]) -> bool {
        let zeros = [T::default(); 1024];
        values.chunks(zeros.len()).all(|c| c == &zeros[..c.len()])
    }
    #[cfg(feature = "sfnn_txd")]
    if !zero(&net.threat_weights) {
        return false;
    }
    zero(&net.ft_biases) && zero(&net.ft_weights)
}

/// For each lane pair, a bitset over the sample halves of whether its fc_0 input byte is
/// non-zero, as `[pair][word]`, with the word count.
fn activity(net: &NnueNetwork) -> (Vec<u64>, usize) {
    let mut halves: Vec<[u8; FT_OUTPUT_DIMS]> = Vec::with_capacity(GAMES * PLIES);
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut acc = Accumulator::new();
    let mut legal: Vec<Move> = Vec::new();
    let mut captures: Vec<Move> = Vec::new();
    for _ in 0..GAMES {
        let mut pos = Position::startpos();
        for _ in 0..PLIES {
            legal.clear();
            pos.generate_legal_all(&mut legal);
            if legal.is_empty() {
                break;
            }
            // Every third move a capture where there is one, so that material comes off.
            captures.clear();
            captures.extend(
                legal
                    .iter()
                    .filter(|m| !m.is_drop() && pos.board().get(m.to_sq()).is_some()),
            );
            let pool = if !captures.is_empty() && next() % 3 == 0 {
                &captures
            } else {
                &legal
            };
            let mv = pool[(next() % pool.len() as u64) as usize];
            pos.do_move(mv);
            acc.refresh(net, &pos);
            let mut out = [0u8; FT_OUTPUT_DIMS];
            #[cfg(feature = "sfnn_txd")]
            acc.output_transform_txd(net, &pos, &mut out);
            #[cfg(not(feature = "sfnn_txd"))]
            acc.output_transform(pos.side_to_move(), &mut out);
            halves.push(out);
        }
    }

    let samples = 2 * halves.len();
    let words = samples.div_ceil(64);
    let mut bits = vec![0u64; HALF * words];
    for (k, out) in halves.iter().enumerate() {
        for (side, half) in out.as_chunks::<HALF>().0.iter().enumerate() {
            let s = 2 * k + side;
            for (pair, &byte) in half.iter().enumerate() {
                if byte != 0 {
                    bits[pair * words + s / 64] |= 1 << (s % 64);
                }
            }
        }
    }
    (bits, words)
}

/// The lane order: new pair `j` is old pair `order[j]`.
// `FIXED` is zero outside Rijin's shape, where the group test is constant.
#[allow(clippy::absurd_extreme_comparisons)]
fn choose(net: &NnueNetwork) -> Vec<usize> {
    let (bits, words) = activity(net);
    let row = |pair: usize| &bits[pair * words..][..words];
    let count = |pair: usize| row(pair).iter().map(|w| w.count_ones()).sum::<u32>();

    // Within each group, most often non-zero first; ties by index, so the order is the same
    // on every load.
    let mut order: Vec<usize> = (0..HALF).collect();
    order[..FIXED].sort_by_key(|&p| (std::cmp::Reverse(count(p)), p));
    order[FIXED..].sort_by_key(|&p| (std::cmp::Reverse(count(p)), p));

    // Non-zero chunks over the samples for chunk `c` under `order`.
    let chunk_cost = |order: &[usize], c: usize| -> u32 {
        let members = &order[c * CHUNK..][..CHUNK];
        (0..words)
            .map(|w| {
                members
                    .iter()
                    .fold(0u64, |acc, &p| acc | bits[p * words + w])
                    .count_ones()
            })
            .sum()
    };
    let mut cost: Vec<u32> = (0..HALF / CHUNK).map(|c| chunk_cost(&order, c)).collect();
    let mut rng = 0x1234_5678_9ABC_DEF1_u64;
    for _ in 0..SWAPS {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let a = (rng % HALF as u64) as usize;
        let b = ((rng >> 32) % HALF as u64) as usize;
        let (ca, cb) = (a / CHUNK, b / CHUNK);
        if ca == cb || (a < FIXED) != (b < FIXED) {
            continue;
        }
        order.swap(a, b);
        let (na, nb) = (chunk_cost(&order, ca), chunk_cost(&order, cb));
        if na + nb < cost[ca] + cost[cb] {
            cost[ca] = na;
            cost[cb] = nb;
        } else {
            order.swap(a, b);
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::MoveDelta;
    use crate::network::evaluate_with;
    use crate::types::{HIDDEN_SIZE, NetDims, NnueNetworkBuilder};

    /// A network whose every parameter is a hash of its position, so that a misplaced lane or
    /// column shows in the evaluation.
    fn hashed_net() -> NnueNetwork {
        let dims = NetDims::STANDARD;
        let header = crate::types::NetHeader {
            version: 0,
            hash: 0,
            arch_id: String::new(),
        };
        let mut b = NnueNetworkBuilder::with_dims(header, [0; 32], &dims);
        let h = |i: usize, salt: u64| {
            let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt;
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^ (x >> 32)
        };
        for (i, v) in b.ft_biases_mut().iter_mut().enumerate() {
            *v = (h(i, 1) % 160) as i16 - 20;
        }
        for (i, v) in b.ft_weights_mut().iter_mut().enumerate() {
            *v = (h(i, 2) % 41) as i16 - 20;
        }
        #[cfg(feature = "sfnn_txd")]
        for (i, v) in b.threat_weights_mut().iter_mut().enumerate() {
            *v = (h(i, 99) % 9) as i8 - 4;
        }
        for s in 0..dims.layer_stacks {
            for (i, v) in b.fc_0_biases_mut(s).iter_mut().enumerate() {
                *v = (h(i, 3 + s as u64) % 20_000) as i32 - 10_000;
            }
            for (i, v) in b.fc_0_weights_mut(s).iter_mut().enumerate() {
                *v = h(i, 13 + s as u64) as i8;
            }
            for (i, v) in b.fc_1_biases_mut(s).iter_mut().enumerate() {
                *v = (h(i, 23 + s as u64) % 2_000) as i32 - 1_000;
            }
            for (i, v) in b.fc_1_weights_mut(s).iter_mut().enumerate() {
                *v = h(i, 33 + s as u64) as i8;
            }
            for (i, v) in b.fc_2_biases_mut(s).iter_mut().enumerate() {
                *v = (h(i, 43 + s as u64) % 2_000) as i32 - 1_000;
            }
            for (i, v) in b.fc_2_weights_mut(s).iter_mut().enumerate() {
                *v = h(i, 53 + s as u64) as i8;
            }
        }
        b.build()
    }

    #[test]
    fn reordered_network_evaluates_the_same() {
        let net = hashed_net();
        let twin = hashed_net();
        let order = choose(&twin);
        assert_ne!(
            order,
            (0..HALF).collect::<Vec<_>>(),
            "the order should move lanes"
        );
        let reordered = twin.reorder_ft_lanes(&order);

        // The lanes moved: the biases differ as stored.
        assert_ne!(&net.ft_biases[..], &reordered.ft_biases[..]);

        let mut pos = Position::startpos();
        let (mut a, mut b) = (Accumulator::new(), Accumulator::new());
        a.refresh(&net, &pos);
        b.refresh(&reordered, &pos);
        let mut rng = 0x5151_7777_u64;
        let mut legal = Vec::new();
        let mut nonzero = 0;
        for ply in 0..300 {
            legal.clear();
            pos.generate_legal_all(&mut legal);
            if legal.is_empty() {
                pos = Position::startpos();
                a.refresh(&net, &pos);
                b.refresh(&reordered, &pos);
                continue;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mv = legal[(rng % legal.len() as u64) as usize];
            let delta = MoveDelta::from_move(&pos, mv);
            pos.do_move(mv);
            let (mut a2, mut b2) = (Accumulator::new(), Accumulator::new());
            let mut cache = crate::finny::FinnyCache::new();
            Accumulator::derive_into_cached(&a, &mut a2, &net, &pos, &delta, &mut cache);
            let mut cache = crate::finny::FinnyCache::new();
            Accumulator::derive_into_cached(&b, &mut b2, &reordered, &pos, &delta, &mut cache);
            (a, b) = (a2, b2);
            let want = evaluate_with(&net, &a, &pos);
            assert_eq!(want, evaluate_with(&reordered, &b, &pos), "ply {ply}");
            assert_eq!(
                want,
                crate::network::evaluate(&reordered, &pos),
                "ply {ply}"
            );
            nonzero += usize::from(want != 0);
        }
        assert!(nonzero > 200, "{nonzero}");
        let _ = HIDDEN_SIZE;
    }

    #[cfg(feature = "sfnn_txd")]
    #[test]
    #[should_panic(expected = "a threat pair moved")]
    fn a_threat_pair_must_stay_in_the_threat_lanes() {
        let mut order: Vec<usize> = (0..HALF).collect();
        order.swap(0, FIXED);
        let _ = hashed_net().reorder_ft_lanes(&order);
    }

    #[test]
    #[should_panic(expected = "not a permutation")]
    fn a_repeated_lane_is_refused() {
        let mut order: Vec<usize> = (0..HALF).collect();
        order[1] = 0;
        let _ = hashed_net().reorder_ft_lanes(&order);
    }
}
