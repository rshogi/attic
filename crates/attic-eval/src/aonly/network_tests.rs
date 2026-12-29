use attic_state::{Color, Position, parse_sfen};

use super::network::{AOnlyNetwork, PROGRESS_THRESHOLDS, bucket};
use super::package::ParsedPackage;
use super::{
    Accumulator, BASE_INPUTS, BUCKETS, Column, CompactColumn, FC1_INPUTS, HIDDEN, PROGRESS_INPUTS,
    WIDTH, evaluate, evaluate_with, layer_stack_index, simd,
};

pub(super) struct Rng(pub(super) u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    pub(super) fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn within(&mut self, limit: i32) -> i32 {
        self.below(2 * limit as usize + 1) as i32 - limit
    }

    fn bytes(&mut self, len: usize) -> Vec<i8> {
        (0..len).map(|_| self.next() as i8).collect()
    }
}

/// Random weights that keep every sum of a legal position in range while reaching both
/// clips of the pool and every progress bucket.
pub(super) fn synthetic_network(seed: u64) -> AOnlyNetwork {
    let mut rng = Rng(seed | 1);
    let rng = &mut rng;
    AOnlyNetwork::from_package(ParsedPackage {
        digest: [0; 32],
        ft_base_weight: (0..BASE_INPUTS)
            .map(|_| CompactColumn(std::array::from_fn(|_| rng.within(40) as i8)))
            .collect(),
        ft_bias: Column(std::array::from_fn(|_| 130 + rng.within(90) as i16)),
        psqt_weight: (0..BASE_INPUTS)
            .map(|_| std::array::from_fn(|_| rng.within(3_000)))
            .collect(),
        progress_weights: (0..PROGRESS_INPUTS).map(|_| rng.within(20_000)).collect(),
        fc0: (0..BUCKETS).map(|_| rng.bytes(WIDTH * HIDDEN)).collect(),
        fc0_bias: (0..BUCKETS)
            .map(|_| std::array::from_fn(|_| rng.within(8_000)))
            .collect(),
        fc1: (0..BUCKETS)
            .map(|_| rng.bytes(FC1_INPUTS * HIDDEN))
            .collect(),
        fc1_bias: (0..BUCKETS)
            .map(|_| std::array::from_fn(|_| rng.within(8_000)))
            .collect(),
        fc2: (0..BUCKETS)
            .map(|_| std::array::from_fn(|_| rng.next() as i8))
            .collect(),
        fc2_bias: (0..BUCKETS).map(|_| rng.within(8_000)).collect(),
    })
}

#[test]
fn buckets_change_at_their_thresholds() {
    for (i, &start) in PROGRESS_THRESHOLDS.iter().enumerate() {
        assert_eq!((bucket(start - 1), bucket(start)), (i, i + 1));
    }
    assert_eq!((bucket(i64::MIN), bucket(i64::MAX)), (0, 7));
}

/// The reference's vectors: signed truncation, the shortcut-free positional term and both
/// clamps.
#[test]
fn output_scale_rounds_toward_zero_and_clamps() {
    let mut net = synthetic_network(0x16);
    for stack in &mut net.stacks {
        stack.fc0.fill(0);
        stack.fc0_bias.fill(0);
        stack.fc1.fill(0);
        stack.fc1_bias.fill(0);
        stack.fc2.fill(0);
    }
    for (bias, linear, expected) in [
        (16_384, 3_230, 700),
        (-16_384, -3_230, -700),
        (0, 3_230, 100),
        (0, -3_230, -100),
        (0, i32::MAX, 31_753),
        (0, i32::MIN, -31_753),
    ] {
        for stack in &mut net.stacks {
            stack.fc2_bias = bias;
        }
        let ft = [&Column::ZERO, &Column::ZERO];
        let psqt = [&[linear; BUCKETS], &[0; BUCKETS]];
        assert_eq!(net.forward(ft, psqt, 0), expected);
        assert_eq!(net.forward_scalar(ft, psqt, 0), expected);
    }
}

/// Written from the definition, one output at a time, with none of the kernels.
#[test]
fn forward_matches_an_independent_computation() {
    let net = synthetic_network(0x1234_5678);
    let ft: [Column; 2] = std::array::from_fn(|p| {
        Column(std::array::from_fn(|i| {
            ((i * 37 + p * 71) % 750) as i16 - 200
        }))
    });
    let mut input = Vec::new();
    for column in &ft {
        for i in 0..WIDTH / 2 {
            let clip = |v: i16| i64::from(v.clamp(0, 255));
            input.push(clip(column.0[i]) * clip(column.0[i + WIDTH / 2]) / 512);
        }
    }
    let dense = |weights: &[i8], bias: &[i32; HIDDEN], input: &[i64]| -> Vec<i64> {
        (0..HIDDEN)
            .map(|o| {
                let terms = input.iter().enumerate();
                let weight = |i: usize| i64::from(weights[(i / 4 * HIDDEN + o) * 4 + i % 4]);
                i64::from(bias[o]) + terms.map(|(i, &v)| weight(i) * v).sum::<i64>()
            })
            .collect()
    };
    let activate = |z: &[i64], shift: u32| -> Vec<i64> {
        let squares = z.iter().map(|v| ((v * v) >> (2 * shift + 7)).min(127));
        squares
            .chain(z.iter().map(|v| (v >> shift).clamp(0, 127)))
            .collect()
    };
    let starts = PROGRESS_THRESHOLDS.iter().flat_map(|&t| [t - 1, t]);
    for (i, progress) in starts.enumerate() {
        let k = i.div_ceil(2);
        let stack = &net.stacks[k];
        let z0 = dense(&stack.fc0, &stack.fc0_bias, &input);
        let mut last = activate(&z0, 7);
        let z1 = dense(&stack.fc1, &stack.fc1_bias, &last);
        last.extend(activate(&z1, 6));
        let fc2: i64 = last
            .iter()
            .zip(&stack.fc2)
            .map(|(v, &w)| v * i64::from(w))
            .sum();
        let sum = i64::from(stack.fc2_bias) + fc2 + z0[30] - z0[31];
        // The PSQT of the stack picked only: another column would show.
        let psqt = [1_397, -413].map(|v| std::array::from_fn(|b| v * (b as i32 + 1)));
        let linear = (1_397 + 413) * (k as i64 + 1) / 2;
        let expected = ((sum * 9_600 / 16_384 + linear) / 16).clamp(-31_753, 31_753) as i32;
        let (ft, psqt) = ([&ft[0], &ft[1]], [&psqt[0], &psqt[1]]);
        assert_eq!(net.forward(ft, psqt, progress), expected, "{progress}");
        assert_eq!(net.forward_scalar(ft, psqt, progress), expected);
    }
}

#[test]
fn negative_values_square_to_positive_activations() {
    let mut z = [0; HIDDEN];
    z[0] = -4_096;
    for activate in [simd::activate::<7>, simd::scalar::activate::<7>] {
        let mut out = [0; FC1_INPUTS];
        activate(&z, &mut out);
        assert_eq!((out[0], out[HIDDEN]), (8, 0));
    }
}

/// Every way to evaluate `pos` agrees; returns the score.
fn agree(net: &AOnlyNetwork, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    assert!(!acc.is_materialized());
    acc.refresh(net, pos);
    assert!(acc.is_materialized());
    let score = evaluate(net, pos);
    assert_eq!(evaluate_with(net, &acc, pos), score);
    assert_eq!(net.evaluate_scalar_for_bench(pos), score);
    score
}

#[test]
fn a_missing_king_leaves_only_its_side_out_of_the_progress() {
    let net = synthetic_network(7);
    let both = parse_sfen("4k4/9/9/3+R5/9/9/9/9/4K4 b G2p 1").unwrap();
    let black = parse_sfen("9/9/9/3+R5/9/9/9/9/4K4 b G2p 1").unwrap();
    let white = parse_sfen("4k4/9/9/3+R5/9/9/9/9/9 b G2p 1").unwrap();
    let none = parse_sfen("9/9/9/3+R5/9/9/9/9/9 b G2p 1").unwrap();
    let progress = [&both, &black, &white, &none].map(|pos| {
        agree(&net, pos);
        net.progress_of(pos).unwrap()
    });
    assert_eq!(progress[0], progress[1] + progress[2]);
    assert_eq!(progress[3], 0);
    assert_eq!(layer_stack_index(&net, &none), 4);
}

#[test]
fn a_position_with_too_many_pieces_is_zero() {
    let net = synthetic_network(9);
    let board = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
    let mut pos = parse_sfen(&format!("{board} b 2P 1")).unwrap();
    assert_eq!(agree(&net, &pos), 0);
    assert_eq!(layer_stack_index(&net, &pos), 0);
    // The accumulator is as good as new for the next position.
    let mut acc = Accumulator::new();
    acc.refresh(&net, &pos);
    pos = Position::startpos();
    acc.refresh(&net, &pos);
    assert_eq!(evaluate_with(&net, &acc, &pos), agree(&net, &pos));
}

#[test]
fn the_side_to_move_is_read_from_the_position() {
    let net = synthetic_network(11);
    let mut pos = parse_sfen("4k4/9/4+B4/9/9/9/4K4/9/9 w 2RG2gs2n3p 2").unwrap();
    let mut acc = Accumulator::new();
    acc.refresh(&net, &pos);
    let white = agree(&net, &pos);
    pos.set_side_to_move(Color::Black);
    assert_eq!(evaluate_with(&net, &acc, &pos), agree(&net, &pos));
    assert_ne!(white, agree(&net, &pos));
}

#[test]
fn a_replica_is_the_same_network() {
    let net = synthetic_network(13);
    let replica = net.replicate();
    let pos = Position::startpos();
    assert_eq!(evaluate(&replica, &pos), evaluate(&net, &pos));
    assert_eq!(replica.digest(), net.digest());
    assert!(!net.backend_name().is_empty());
}
