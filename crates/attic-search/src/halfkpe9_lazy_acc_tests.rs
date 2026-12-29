//! HalfKPE9's lazy accumulators, driven as the search drives them: a random walk of moves,
//! null moves and undos over [`QSearch`]'s stack that evaluates only some of its nodes. Every
//! evaluation must equal a full one, whether its accumulator came from an ancestor several
//! plies up, at a node popped back to, or from the child [`QSearch::restore_pending`] reads.
//!
//! Any network does for that, so this one is made up.

use std::sync::LazyLock;

use attic_eval::{
    HIDDEN_SIZE, NUM_FEATURES, NetHeader, NnueNetwork, NnueNetworkBuilder, evaluate, evaluate_with,
};
use attic_state::{Move, Position, Undo, format_sfen, parse_sfen};
use attic_storage::TranspositionTable;

use super::{MoveDelta, QSearch};

const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
];

/// xorshift64: deterministic, so a failure reproduces.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

/// A network whose every weight counts: small transformer weights that keep the lanes inside
/// the clipped range, and dense layers that pass them on. It takes half a gigabyte, so the
/// tests share it.
static NET: LazyLock<NnueNetwork> = LazyLock::new(|| {
    let header = NetHeader {
        version: 0,
        hash: 0,
        arch_id: "made up".to_string(),
    };
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut builder = NnueNetworkBuilder::new(header, [0; 32]);
    // One block of weights over and over, of a length that shares no factor with a column's.
    let block: Vec<i16> = (0..65_537).map(|_| rng.below(17) as i16 - 8).collect();
    let weights = builder.ft_weights_mut();
    assert_eq!(weights.len(), NUM_FEATURES * HIDDEN_SIZE);
    for chunk in weights.chunks_mut(block.len()) {
        chunk.copy_from_slice(&block[..chunk.len()]);
    }
    builder.ft_biases_mut().fill(40);
    let mut fill = |weights: &mut [i8], most: u64| {
        for w in weights {
            *w = (rng.below(2 * most + 1) as i64 - most as i64) as i8;
        }
    };
    fill(builder.fc_0_weights_mut(0), 12);
    fill(builder.fc_1_weights_mut(0), 60);
    fill(builder.fc_2_weights_mut(0), 120);
    builder.fc_0_biases_mut(0).fill(2_000);
    builder.fc_1_biases_mut(0).fill(2_000);
    builder.build()
});

/// What the walk exercised.
#[derive(Default, Debug)]
struct Seen {
    evals: u64,
    /// Evaluations whose nearest materialized ancestor was two or more plies up.
    jumps: u64,
    /// Evaluations at a node popped back to before it was materialized.
    pop_backs: u64,
    null_evals: u64,
    /// Parents made from a child on the way up.
    restored: u64,
    scores: std::collections::HashSet<i32>,
}

fn check(q: &mut QSearch<'_>, pos: &Position, seen: &mut Seen, popped_back: bool) {
    let target = q.acc_depth;
    let jump = target - usize::from(q.acc_nearest_valid[target]);
    q.ensure_accumulator(pos);
    assert_eq!(usize::from(q.acc_nearest_valid[target]), target);
    let want = evaluate(q.net, pos);
    assert_eq!(
        evaluate_with(q.net, q.acc(), pos),
        want,
        "`{}`: the accumulator made {jump} plies on is not a refreshed one",
        format_sfen(pos),
    );
    seen.evals += 1;
    seen.jumps += u64::from(jump >= 2);
    seen.pop_backs += u64::from(popped_back && jump >= 1);
    seen.scores.insert(want);
}

#[test]
#[cfg_attr(miri, ignore)]
fn lazy_accumulators_match_full_evaluations() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let mut seen = Seen::default();
    for (i, sfen) in FIXTURES.iter().enumerate() {
        let mut pos = parse_sfen(sfen).expect("fixture parses");
        let mut q = QSearch::new(&NET, &tt);
        q.seed_accumulator(&pos);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1));
        let mut path: Vec<(Move, Undo)> = Vec::new();
        let mut legal = Vec::new();
        let mut popped_back = false;
        for _ in 0..4_000 {
            match rng.below(100) {
                0..20 => {
                    check(&mut q, &pos, &mut seen, popped_back);
                    popped_back = false;
                }
                // A null move: the child evaluates through the same slot.
                20..24 if !pos.in_check() => {
                    pos.do_null_move();
                    check(&mut q, &pos, &mut seen, false);
                    seen.null_evals += 1;
                    pos.undo_null_move();
                    popped_back = false;
                }
                24..64 if path.len() < 16 => {
                    legal.clear();
                    pos.generate_legal_all(&mut legal);
                    if legal.is_empty() {
                        continue;
                    }
                    let mv = legal[rng.below(legal.len() as u64) as usize];
                    let delta = MoveDelta::from_move(&pos, mv);
                    let undo = pos.do_move(mv);
                    q.push_accumulator(&pos, &delta);
                    path.push((mv, undo));
                    popped_back = false;
                }
                _ => {
                    let Some((mv, undo)) = path.pop() else {
                        continue;
                    };
                    pos.undo_move(mv, undo);
                    let parent = q.acc_depth - 1;
                    let before = q.acc_nearest_valid[parent];
                    q.restore_pending(&pos);
                    q.pop_accumulator();
                    if before != q.acc_nearest_valid[parent] {
                        seen.restored += 1;
                        assert_eq!(evaluate_with(q.net, q.acc(), &pos), evaluate(q.net, &pos));
                    }
                    popped_back = true;
                }
            }
            assert_eq!(q.acc_depth, path.len());
        }
    }
    assert!(seen.scores.len() > 100, "the network tells positions apart");
    seen.scores.clear();
    eprintln!("{seen:?}");
    assert!(seen.jumps > 0, "nothing derived across skipped plies");
    assert!(seen.pop_backs > 0, "nothing at a popped-back node");
    assert!(seen.null_evals > 0, "nothing under a null move");
    assert!(seen.restored > 0, "no parent made from its child");
}

/// A whole search that compares the accumulator with a refreshed one wherever it evaluates.
#[test]
#[cfg_attr(miri, ignore)]
fn a_search_evaluates_from_exact_accumulators() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    for sfen in FIXTURES {
        let mut pos = parse_sfen(sfen).expect("fixture parses");
        let mut q = QSearch::new(&NET, &tt);
        q.set_verify_accumulator(true);
        let infinite = super::VALUE_INFINITE;
        q.run_search(&mut pos, -infinite, infinite, 5, false, true);
    }
}
