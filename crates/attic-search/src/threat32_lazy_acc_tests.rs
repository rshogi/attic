//! threat32's lazy accumulator materialization, driven directly: a seeded random walk
//! of `do_move` / `undo_move` / null moves over [`QSearch`]'s accumulator stack, which
//! evaluates only some of the nodes it visits. Every evaluation must equal a full
//! `evaluate` of the position, including the ones the walk is built to reach: a node
//! derived from an ancestor several plies up (the plies between never evaluated), and a
//! node popped back to before it was ever materialized, and a board with a second king.
//!
//! Gated on `ATTIC_THREAT32_MODEL` (the `EvalDir` holding `nn.bin`, or the file itself);
//! without it the test prints a notice and passes.

use std::path::PathBuf;

use attic_eval::{evaluate, evaluate_with, load_network};
use attic_state::{Move, Position, Undo, format_sfen, parse_sfen};
use attic_storage::TranspositionTable;

use super::{MoveDelta, QSearch};

const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
    // Two Black kings: the features skip every king, as attacker and as target.
    "4k4/9/4r4/3p5/4K4/3P5/4L4/9/4K4 b G 1",
];

/// xorshift64: deterministic, so a failure reproduces.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// What the walk exercised.
#[derive(Default, Debug)]
struct Seen {
    evals: u64,
    /// Evaluations whose nearest materialized ancestor was two or more plies up.
    jumps: u64,
    /// Evaluations at a node popped back to before it was materialized.
    pop_backs: u64,
    null_evals: u64,
    max_jump: usize,
    restored: usize,
}

fn check(q: &mut QSearch<'_>, pos: &Position, seen: &mut Seen, popped_back: bool) {
    let target = q.acc_depth;
    let jump = target - usize::from(q.acc_nearest_valid[target]);
    q.ensure_accumulator(pos);
    assert_eq!(usize::from(q.acc_nearest_valid[target]), target);
    assert_eq!(
        evaluate_with(q.net, q.acc(), pos),
        evaluate(q.net, pos),
        "`{}`: the lazily materialized accumulator (jump {jump}) diverged from a full evaluation",
        format_sfen(pos),
    );
    seen.evals += 1;
    seen.jumps += u64::from(jump >= 2);
    seen.pop_backs += u64::from(popped_back && jump >= 1);
    seen.max_jump = seen.max_jump.max(jump);
}

#[test]
#[cfg_attr(miri, ignore)]
fn lazy_accumulator_matches_a_full_evaluation_after_jumps_and_pop_backs() {
    let Some(path) = std::env::var_os("ATTIC_THREAT32_MODEL").map(PathBuf::from) else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipping the threat32 lazy accumulator test");
        return;
    };
    let path = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    let net = load_network(&path).expect("load the threat32 model");
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let mut seen = Seen::default();
    for (i, sfen) in FIXTURES.iter().enumerate() {
        let mut pos = parse_sfen(sfen).expect("fixture parses");
        let before = (format_sfen(&pos), pos.key());
        let mut q = QSearch::new(&net, &tt);
        q.seed_accumulator(&pos);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (i as u64 + 1));
        let mut path: Vec<(Move, Undo)> = Vec::new();
        let mut legal = Vec::new();
        let mut popped_back = false;
        for _ in 0..4000 {
            match rng.below(100) {
                // Evaluate the current node (rarely enough that most plies are skipped).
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
                // Descend.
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
                // Ascend.
                _ => {
                    if let Some((mv, undo)) = path.pop() {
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
            }
            assert_eq!(q.acc_depth, path.len());
        }
        while let Some((mv, undo)) = path.pop() {
            pos.undo_move(mv, undo);
            q.pop_accumulator();
        }
        check(&mut q, &pos, &mut seen, false);
        assert_eq!((format_sfen(&pos), pos.key()), before, "`{sfen}`: undo");
    }
    eprintln!("threat32 lazy accumulator: {seen:?}");
    assert!(seen.restored > 0);
    assert!(seen.jumps > 0, "no evaluation derived across skipped plies");
    assert!(
        seen.pop_backs > 0,
        "no evaluation at a popped-back unmaterialized node"
    );
    assert!(seen.null_evals > 0, "no evaluation under a null move");
}
