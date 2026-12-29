//! p2nnue's accumulator stack, over a synthetic network (see
//! `attic_eval::p2nnue::synthetic_network`): a full search with the self-check
//! armed at every evaluation, a fixed-depth signature (nodes, score, move) that any
//! change to an evaluation would move, and a timing run.

use std::time::Instant;

use attic_eval::p2nnue::synthetic_network;
use attic_eval::{NnueNetwork, evaluate_with};
use attic_state::{Position, format_usi_move, parse_sfen};
use attic_storage::TranspositionTable;

use super::{MoveDelta, QSearch, VALUE_INFINITE};

const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "ln1g3nl/1r3kg2/p2pppsp1/2ps2p1p/1p7/2P1P1P1P/PPSP1PS2/2G4R1/LN2KG1NL b Bb 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
];

fn net() -> &'static NnueNetwork {
    static NET: std::sync::OnceLock<NnueNetwork> = std::sync::OnceLock::new();
    NET.get_or_init(|| synthetic_network(0x5EED))
}

fn tt() -> TranspositionTable {
    let mut t = TranspositionTable::new();
    t.resize(16);
    t
}

/// Run `go depth` on each fixture from a fresh table; `(nodes, score, move)` each.
fn signature(depth: i32) -> Vec<(u64, i32, String)> {
    FIXTURES
        .iter()
        .map(|sfen| {
            let pos = parse_sfen(sfen).expect("fixture parses");
            let tt = tt();
            let mut q = QSearch::new(net(), &tt);
            let r = q.run_root(&pos, depth);
            (r.nodes, r.score, format_usi_move(r.best_move))
        })
        .collect()
}

#[test]
#[cfg_attr(
    any(miri, debug_assertions),
    ignore = "the search overflows `see_quiet * lmr_depth * lmr_depth` in debug builds (pre-existing)"
)]
fn accumulator_matches_a_rebuild_at_every_evaluation() {
    for sfen in FIXTURES {
        let mut p: Position = parse_sfen(sfen).expect("fixture parses");
        let tt = tt();
        let mut q = QSearch::new(net(), &tt);
        q.set_verify_accumulator(true);
        q.run_search(&mut p, -VALUE_INFINITE, VALUE_INFINITE, 6, false, true);
        assert_eq!(
            evaluate_with(q.net, q.acc(), &p),
            attic_eval::evaluate(q.net, &p)
        );
    }
}

/// `(nodes, score, best move)` per fixture, recorded from the eager accumulator
/// stack before the lazy one replaced it. Any change to any evaluation the search
/// reads moves the node counts.
const SIGNATURE_9: [(u64, i32, &str); 6] = [
    (8604, 38, "4g4f"),
    (10829, 16, "B*2b"),
    (18026, 115, "2h2c+"),
    (31831, 24, "N*4g"),
    (1105, 31999, "8d9b+"),
    (17213, 209, "B*7c"),
];
const SIGNATURE_13: [(u64, i32, &str); 6] = [
    (34846, 3, "5i5h"),
    (51103, 13, "5i4h"),
    (161383, 208, "B*4a"),
    (102463, 9, "N*4g"),
    (1105, 31999, "8d9b+"),
    (172447, 227, "B*4f"),
];

fn assert_signature(depth: i32, expected: &[(u64, i32, &str)]) {
    let sig = signature(depth);
    let got: Vec<(u64, i32, &str)> = sig.iter().map(|(n, v, m)| (*n, *v, m.as_str())).collect();
    assert_eq!(got, expected, "depth {depth}");
}

#[test]
#[cfg_attr(
    any(miri, debug_assertions),
    ignore = "the search overflows `see_quiet * lmr_depth * lmr_depth` in debug builds (pre-existing)"
)]
fn search_signature_is_unchanged_at_depth_9() {
    assert_signature(9, &SIGNATURE_9);
}

#[test]
#[cfg_attr(
    any(miri, debug_assertions),
    ignore = "the search overflows `see_quiet * lmr_depth * lmr_depth` in debug builds (pre-existing)"
)]
fn search_signature_is_unchanged_at_depth_13() {
    assert_signature(13, &SIGNATURE_13);
}

/// `cargo test --release ... p2nnue_tests::bench -- --ignored --nocapture`
#[test]
#[ignore = "timing run"]
fn bench() {
    let depth: i32 = std::env::var("P2_BENCH_DEPTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(13);
    let _ = net();
    let t = Instant::now();
    let sig = signature(depth);
    let ms = t.elapsed().as_millis().max(1);
    let nodes: u64 = sig.iter().map(|s| s.0).sum();
    eprintln!("{sig:?}");
    eprintln!("nodes {nodes} ms {ms} nps {}", nodes as u128 * 1000 / ms);
}

/// What the walk below exercised.
#[derive(Default, Debug)]
struct Seen {
    evals: u64,
    /// Evaluations whose nearest materialized ancestor was two or more plies up.
    jumps: u64,
    max_jump: usize,
    /// ... at a node reached by a pop back and a different move.
    sibling_after_pop: u64,
    /// ... with a king move inside the jump.
    king_in_jump: u64,
    /// ... where λ went from 256 to 0, or from 0 to 256, inside the jump.
    lam_up: u64,
    lam_down: u64,
    /// ... where the threat table changed inside the jump.
    group_change: u64,
    null_evals: u64,
}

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

/// The threat group of a progress bucket in the synthetic network.
fn group(bucket: usize) -> usize {
    usize::from(bucket >= 3)
}

/// Evaluate the lazy stack's current node and compare it with the eager one.
fn check(
    q: &mut QSearch<'_>,
    eager: &[attic_eval::Accumulator],
    pos: &Position,
    seen: &mut Seen,
    sibling: bool,
) {
    let d = q.acc_depth;
    let (prog, bucket, lam) = q.acc().progress_state();
    let (eprog, ebucket, elam) = eager[d].progress_state();
    assert_eq!(
        (prog.to_bits(), bucket, lam),
        (eprog.to_bits(), ebucket, elam),
        "`{}`: the progress sum diverged",
        attic_state::format_sfen(pos)
    );
    // The deepest ancestor whose evaluation was materialized.
    let src = (0..d)
        .rev()
        .find(|&i| {
            let (_, _, l) = q.acc_stack[i].progress_state();
            q.acc_stack[i].is_materialized_for(l)
        })
        .unwrap_or(0);
    let jump = d - src;
    q.ensure_accumulator(pos);
    let lazy = evaluate_with(q.net, q.acc(), pos);
    let want = evaluate_with(q.net, &eager[d], pos);
    assert_eq!(
        lazy,
        want,
        "`{}`: lazy (jump {jump}) and eager accumulators disagree",
        attic_state::format_sfen(pos)
    );
    assert_eq!(
        lazy,
        attic_eval::p2nnue::evaluate_refreshed(q.net, q.acc(), pos)
    );
    seen.evals += 1;
    if jump >= 2 {
        seen.jumps += 1;
        seen.max_jump = seen.max_jump.max(jump);
        seen.sibling_after_pop += u64::from(sibling);
        let deltas = &q.acc_deltas[src + 1..=d];
        seen.king_in_jump += u64::from(deltas.iter().any(|m| m.king_moved().is_some()));
        let (_, sb, sl) = q.acc_stack[src].progress_state();
        seen.lam_up += u64::from(sl == 256 && lam == 0);
        seen.lam_down += u64::from(sl == 0 && lam == 256);
        seen.group_change += u64::from(group(sb) != group(bucket));
    }
}

/// A seeded random walk of moves, takebacks and null moves over the search's lazy
/// stack, beside an eager stack derived at every move: at the nodes it evaluates
/// (a few, so most are skipped), the two must agree on the progress sum and the
/// evaluation, including after multi-ply jumps across king moves, λ crossings and
/// threat-table changes.
#[test]
#[cfg_attr(miri, ignore)]
fn lazy_accumulator_matches_the_eager_one() {
    let tt = tt();
    let mut seen = Seen::default();
    for (i, sfen) in FIXTURES.iter().enumerate() {
        let mut pos = parse_sfen(sfen).expect("fixture parses");
        let mut q = QSearch::new(net(), &tt);
        q.seed_accumulator(&pos);
        let mut eager: Vec<attic_eval::Accumulator> = (0..40).map(|_| Default::default()).collect();
        eager[0].refresh(q.net, &pos);
        let mut cache = attic_eval::FinnyCache::new();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (i as u64 + 1));
        let mut path: Vec<(attic_state::Move, attic_state::Undo)> = Vec::new();
        let mut legal = Vec::new();
        let mut sibling = false;
        for _ in 0..30_000 {
            match rng.below(100) {
                0..12 => {
                    check(&mut q, &eager, &pos, &mut seen, sibling);
                    sibling = false;
                }
                12..15 if !pos.in_check() => {
                    pos.do_null_move();
                    check(&mut q, &eager, &pos, &mut seen, false);
                    seen.null_evals += 1;
                    pos.undo_null_move();
                }
                15..62 if path.len() < 24 => {
                    legal.clear();
                    pos.generate_legal_all(&mut legal);
                    if legal.is_empty() {
                        continue;
                    }
                    // Prefer captures and drops, which move progress.
                    let pick = |rng: &mut Rng, legal: &[attic_state::Move], pos: &Position| {
                        for _ in 0..3 {
                            let m = legal[rng.below(legal.len() as u64) as usize];
                            if m.is_drop() || pos.board().get(m.to_sq()).is_some() {
                                return m;
                            }
                        }
                        legal[rng.below(legal.len() as u64) as usize]
                    };
                    let mv = pick(&mut rng, &legal, &pos);
                    let delta = MoveDelta::from_move(&pos, mv);
                    let undo = pos.do_move(mv);
                    q.push_accumulator(&pos, &delta);
                    let d = path.len() + 1;
                    let (parent, child) = eager.split_at_mut(d);
                    attic_eval::Accumulator::derive_into_cached(
                        &parent[d - 1],
                        &mut child[0],
                        q.net,
                        &pos,
                        &delta,
                        &mut cache,
                    );
                    path.push((mv, undo));
                }
                _ => {
                    if let Some((mv, undo)) = path.pop() {
                        pos.undo_move(mv, undo);
                        q.pop_accumulator();
                        sibling = true;
                    }
                }
            }
            assert_eq!(q.acc_depth, path.len());
        }
    }
    eprintln!("{seen:?}");
    assert!(seen.jumps > 1000 && seen.max_jump >= 6, "{seen:?}");
    assert!(seen.sibling_after_pop > 100, "{seen:?}");
    assert!(seen.king_in_jump > 50, "{seen:?}");
    assert!(seen.lam_up > 5 && seen.lam_down > 5, "{seen:?}");
    assert!(seen.group_change > 20, "{seen:?}");
    assert!(seen.null_evals > 1000, "{seen:?}");
}
