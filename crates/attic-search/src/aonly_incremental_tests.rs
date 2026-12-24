//! The A-only shape under the search: its lazily materialized accumulator against a full
//! `evaluate`, at every evaluation of a real search and along walks built to reach the
//! awkward cases (a king that leaves its square and returns before anything evaluates,
//! nodes popped back to before they were materialized, siblings, null moves).
//!
//! Gated on `ATTIC_AONLY_MODEL` (the `EvalDir` holding `nn.bin`, or the file itself);
//! without it each test prints a notice and passes:
//!
//! ```text
//! ATTIC_AONLY_MODEL=/path/to/nn.bin cargo test --release -p attic-search \
//!   --no-default-features --features aonly_1024_i8_progress8 --lib aonly -- --nocapture
//! ```

use std::path::PathBuf;

use attic_eval::{NnueNetwork, evaluate, evaluate_with, load_network};
use attic_state::{Move, Position, Undo, format_sfen, format_usi_move, parse_sfen, parse_usi_move};
use attic_storage::TranspositionTable;

use super::{MoveDelta, QSearch};
use crate::qsearch::VALUE_INFINITE;
use crate::root::RootKind;
use crate::{NullInfoSink, Search, SearchLimits};

/// Opening, drop-heavy, promotion-zone, open-slider and king-exposed positions.
const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
    "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
    "ln1g1g1nl/1ks2r3/1pppp1bpp/p3spp2/9/P1P1P1P1P/1PBPSP3/2K1G2R1/LNSG3NL b Pp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
];

fn load() -> Option<NnueNetwork> {
    let Some(path) = std::env::var_os("ATTIC_AONLY_MODEL").map(PathBuf::from) else {
        eprintln!("ATTIC_AONLY_MODEL is not set; skipping the A-only search test");
        return None;
    };
    let path = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    Some(load_network(&path).expect("load the A-only model"))
}

fn fresh_tt() -> TranspositionTable {
    let mut t = TranspositionTable::new();
    t.resize(16);
    t
}

/// What undo must restore.
fn fingerprint(pos: &Position) -> (String, u64) {
    (format_sfen(pos), pos.key())
}

#[test]
#[cfg_attr(miri, ignore)]
fn main_search_accumulator_matches_a_full_evaluation_at_every_node() {
    let Some(net) = load() else { return };
    let tt = fresh_tt();
    for sfen in FIXTURES {
        for depth in 1..=4 {
            for (pv, cut) in [(true, false), (false, true)] {
                let mut pos = parse_sfen(sfen).expect("fixture parses");
                let before = fingerprint(&pos);
                let mut q = QSearch::new(&net, &tt);
                q.set_verify_accumulator(true);
                let (alpha, beta) = if pv {
                    (-VALUE_INFINITE, VALUE_INFINITE)
                } else {
                    (-1, 0)
                };
                q.run_search(&mut pos, alpha, beta, depth, cut, pv);
                assert_eq!(
                    fingerprint(&pos),
                    before,
                    "`{sfen}` depth {depth} pv {pv}: the search left the position changed"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn quiescence_accumulator_matches_a_full_evaluation_at_every_node() {
    let Some(net) = load() else { return };
    let tt = fresh_tt();
    for sfen in FIXTURES {
        for read_tt in [false, true] {
            let mut pos = parse_sfen(sfen).expect("fixture parses");
            let before = fingerprint(&pos);
            let mut q = QSearch::new(&net, &tt);
            q.set_verify_accumulator(true);
            q.run(&mut pos, -VALUE_INFINITE, VALUE_INFINITE, true, read_tt);
            assert_eq!(fingerprint(&pos), before, "`{sfen}` read_tt {read_tt}");
        }
    }
}

/// One single-threaded `go depth` from a fresh table: everything a different evaluation
/// anywhere in the tree would move.
fn tree(net: &NnueNetwork, sfen: &str, depth: i32, refresh: bool) -> (u64, i32, Vec<String>) {
    let pos = parse_sfen(sfen).expect("fixture parses");
    let tt = fresh_tt();
    let mut q = QSearch::new(net, &tt);
    q.force_refresh = refresh;
    let out = q.run_root(&pos, depth);
    assert_eq!(out.kind, RootKind::Normal, "`{sfen}`");
    let pv = out.pv.iter().map(|&mv| format_usi_move(mv)).collect();
    (out.nodes, out.score, pv)
}

#[test]
#[cfg_attr(
    any(miri, debug_assertions),
    ignore = "deep searches overflow `see_quiet * lmr_depth * lmr_depth` in debug builds (pre-existing)"
)]
fn lazy_and_refreshed_accumulators_search_the_same_tree() {
    let Some(net) = load() else { return };
    for sfen in FIXTURES {
        let lazy = tree(&net, sfen, 10, false);
        assert_eq!(lazy, tree(&net, sfen, 10, true), "`{sfen}`");
        eprintln!("`{sfen}`: {} nodes, score {}", lazy.0, lazy.1);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn greedy_choice_matches_a_full_refresh_argmax() {
    let Some(net) = load() else { return };
    let search = Search::new(net);
    for sfen in FIXTURES {
        let mut pos = parse_sfen(sfen).expect("fixture parses");
        let got = search.go(&pos, &SearchLimits::default(), &mut NullInfoSink);
        let mut legal = Vec::new();
        pos.generate_legal_all(&mut legal);
        let mut best: Option<(i32, Move)> = None;
        for mv in legal {
            let undo = pos.do_move(mv);
            let score = -evaluate(search.network(), &pos);
            pos.undo_move(mv, undo);
            if best.is_none_or(|(b, _)| score > b) {
                best = Some((score, mv));
            }
        }
        let (score, mv) = best.expect("fixture has legal moves");
        assert_eq!((got.best_move, got.score_cp), (Some(mv), score), "`{sfen}`");
    }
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

/// What a walk exercised.
#[derive(Default, Debug)]
struct Seen {
    evals: u64,
    /// Evaluations whose nearest materialized ancestor was two or more plies up.
    jumps: u64,
    max_jump: usize,
    /// Evaluations at a node popped back to before it was materialized.
    pop_backs: u64,
    /// Evaluations of a node reached by a pop and then another move.
    siblings: u64,
    /// Jumps in which a king left a square and came back to it.
    king_returns: u64,
    null_evals: u64,
}

/// A walk over the search's own accumulator stack, evaluating only where it is told to.
struct Walk<'a> {
    q: QSearch<'a>,
    pos: Position,
    path: Vec<(Move, Undo)>,
    /// King squares of every position on the path, the root's first.
    kings: Vec<[Option<attic_state::Square>; 2]>,
    popped: bool,
    sibling: bool,
}

fn kings(pos: &Position) -> [Option<attic_state::Square>; 2] {
    use attic_state::Color::{Black, White};
    [pos.king_square(Black), pos.king_square(White)]
}

impl<'a> Walk<'a> {
    fn new(net: &'a NnueNetwork, tt: &'a TranspositionTable, sfen: &str) -> Self {
        let pos = parse_sfen(sfen).expect("fixture parses");
        let mut q = QSearch::new(net, tt);
        q.seed_accumulator(&pos);
        Self {
            q,
            kings: vec![kings(&pos)],
            pos,
            path: Vec::new(),
            popped: false,
            sibling: false,
        }
    }

    fn descend(&mut self, mv: Move) {
        let delta = MoveDelta::from_move(&self.pos, mv);
        let undo = self.pos.do_move(mv);
        self.q.push_accumulator(&self.pos, &delta);
        self.path.push((mv, undo));
        self.kings.push(kings(&self.pos));
        self.sibling = self.popped;
        self.popped = false;
        assert!(!self.q.acc().is_materialized(), "a push must stay lazy");
    }

    fn ascend(&mut self) {
        if let Some((mv, undo)) = self.path.pop() {
            self.pos.undo_move(mv, undo);
            self.q.pop_accumulator();
            self.kings.pop();
            self.popped = true;
        }
    }

    fn check(&mut self, seen: &mut Seen) {
        let d = self.q.acc_depth;
        assert_eq!(d, self.path.len());
        let src = (0..=d)
            .rev()
            .find(|&i| self.q.acc_stack[i].is_materialized())
            .expect("the root is materialized");
        self.q.ensure_accumulator(&self.pos);
        assert!(self.q.acc().is_materialized());
        assert_eq!(
            evaluate_with(self.q.net, self.q.acc(), &self.pos),
            evaluate(self.q.net, &self.pos),
            "`{}`: the accumulator derived over {} plies diverged from a full evaluation",
            format_sfen(&self.pos),
            d - src,
        );
        let jump = d - src;
        seen.evals += 1;
        seen.jumps += u64::from(jump >= 2);
        seen.max_jump = seen.max_jump.max(jump);
        seen.pop_backs += u64::from(self.popped && jump >= 1);
        seen.siblings += u64::from(self.sibling);
        seen.king_returns += u64::from((0..2).any(|p| {
            let span = &self.kings[src..=d];
            span[0][p] == span[jump][p] && span.iter().any(|k| k[p] != span[0][p])
        }));
        self.sibling = false;
    }

    fn check_null(&mut self, seen: &mut Seen) {
        self.pos.do_null_move();
        self.check(seen);
        self.pos.undo_null_move();
        seen.null_evals += 1;
    }
}

/// Both kings step away and back with nothing evaluated in between, so the two ends of the
/// jump agree on the king squares and only the plies between disagree. Then every frame
/// popped back to, none of them materialized, has to evaluate with its own king square.
#[test]
#[cfg_attr(miri, ignore)]
fn a_king_that_leaves_and_returns_unevaluated_is_rescanned() {
    let Some(net) = load() else { return };
    let tt = fresh_tt();
    let mut seen = Seen::default();
    let mut w = Walk::new(&net, &tt, FIXTURES[0]);
    for usi in [
        "7g7f", "3c3d", "5i5h", "5a5b", "8h2b+", "3a2b", "5h5i", "5b5a", "B*4e", "B*6e",
    ] {
        let mv = parse_usi_move(usi, &w.pos).expect("a legal line");
        w.descend(mv);
    }
    w.check(&mut seen);
    assert_eq!(seen.king_returns, 1, "{seen:?}");
    while !w.path.is_empty() {
        w.ascend();
        w.check(&mut seen);
    }
    assert!(seen.pop_backs > 0, "{seen:?}");
}

#[test]
#[cfg_attr(miri, ignore)]
fn lazy_accumulator_matches_a_full_evaluation_along_random_walks() {
    let Some(net) = load() else { return };
    let tt = fresh_tt();
    let mut seen = Seen::default();
    for (i, sfen) in FIXTURES.iter().enumerate() {
        let mut w = Walk::new(&net, &tt, sfen);
        let before = fingerprint(&w.pos);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (i as u64 + 1));
        let mut legal = Vec::new();
        for _ in 0..4000 {
            match rng.below(100) {
                0..15 => w.check(&mut seen),
                15..19 if !w.pos.in_check() => w.check_null(&mut seen),
                19..62 if w.path.len() < 20 => {
                    legal.clear();
                    w.pos.generate_legal_all(&mut legal);
                    if !legal.is_empty() {
                        w.descend(legal[rng.below(legal.len() as u64) as usize]);
                    }
                }
                _ => w.ascend(),
            }
        }
        while !w.path.is_empty() {
            w.ascend();
        }
        w.check(&mut seen);
        assert_eq!(fingerprint(&w.pos), before, "`{sfen}`: undo");
    }
    eprintln!("A-only lazy accumulator: {seen:?}");
    assert!(seen.jumps > 100 && seen.max_jump >= 6, "{seen:?}");
    assert!(seen.pop_backs > 100 && seen.siblings > 100, "{seen:?}");
    assert!(seen.king_returns > 0 && seen.null_evals > 100, "{seen:?}");
}
