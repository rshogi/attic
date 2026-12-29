//! threat32 under the search: with the accumulator self-check armed
//! (`QSearch::set_verify_accumulator`), every evaluation point of the main search, the
//! quiescence search and the root asserts `evaluate_with(acc)` equal to a full
//! `evaluate` of the position. Afterwards the position must be exactly as it was (undo).
//!
//! Gated on `ATTIC_THREAT32_MODEL` (the `EvalDir` holding `nn.bin`, or the file itself);
//! without it each test prints a notice and passes. Run in release mode:
//!
//! ```text
//! ATTIC_THREAT32_MODEL=/path/to/eval-dir \
//!   cargo test --release -p attic-search --no-default-features --features sfnn_halfkahm2_threat_1024_32_32_progress8 \
//!   --lib threat32_incremental_tests -- --nocapture
//! ```

use std::path::PathBuf;

use attic_eval::{Accumulator, NnueNetwork, load_network};
use attic_state::{Move, Position, format_sfen, parse_sfen};
use attic_storage::TranspositionTable;

use crate::qsearch::QSearch;
use crate::root::RootKind;

const INF: i32 = 32001;

/// Drop-heavy, promotion-zone, open-slider, king-exposed and quiet positions.
const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "2k6/9/4+R4/8P/9/1n7/9/9/6K2 b B2Pgp 1",
    "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
    "ln1g1g1nl/1ks2r3/1pppp1bpp/p3spp2/9/P1P1P1P1P/1PBPSP3/2K1G2R1/LNSG3NL b Pp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
    // A second Black king, which the features skip as attacker and as target.
    "4k4/9/4r4/3p5/4K4/3P5/4L4/9/4K4 b G 1",
];

fn load() -> Option<NnueNetwork> {
    let Some(path) = std::env::var_os("ATTIC_THREAT32_MODEL").map(PathBuf::from) else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipping the threat32 search test");
        return None;
    };
    let path = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    let net = load_network(&path).expect("load the threat32 model");
    assert_ne!(
        size_of::<Accumulator>(),
        0,
        "the threat32 accumulator is still the zero-sized stub: the check below proves nothing"
    );
    Some(net)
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
    let mut nodes = 0u64;
    for sfen in FIXTURES {
        for depth in 1..=4 {
            for (pv, cut) in [(true, false), (false, true)] {
                let mut pos = parse_sfen(sfen).expect("fixture parses");
                let before = fingerprint(&pos);
                let mut q = QSearch::new(&net, &tt);
                q.set_verify_accumulator(true);
                let (alpha, beta) = if pv { (-INF, INF) } else { (-1, 0) };
                q.run_search(&mut pos, alpha, beta, depth, cut, pv);
                nodes += 1;
                assert_eq!(
                    fingerprint(&pos),
                    before,
                    "`{sfen}` depth {depth} pv {pv}: the search left the position changed"
                );
            }
        }
    }
    eprintln!("main search: {nodes} verified searches");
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
            q.run(&mut pos, -INF, INF, true, read_tt);
            assert_eq!(
                fingerprint(&pos),
                before,
                "`{sfen}` read_tt {read_tt}: the quiescence search left the position changed"
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn root_search_accumulator_matches_a_full_evaluation_and_the_root_is_untouched() {
    let Some(net) = load() else { return };
    let tt = fresh_tt();
    for sfen in FIXTURES {
        let pos = parse_sfen(sfen).expect("fixture parses");
        let before = fingerprint(&pos);
        let mut q = QSearch::new(&net, &tt);
        q.set_verify_accumulator(true);
        let out = q.run_root(&pos, 3);
        assert_eq!(fingerprint(&pos), before, "`{sfen}`: the root moved");
        let mut legal = Vec::new();
        pos.generate_legal_all(&mut legal);
        match out.kind {
            RootKind::Normal => assert!(
                legal.contains(&out.best_move),
                "`{sfen}`: the root chose a move that is not legal"
            ),
            RootKind::Resign => {
                assert!(legal.is_empty(), "`{sfen}`: resigned with legal moves");
                assert_eq!(out.best_move, Move::resign(), "`{sfen}`");
            }
            RootKind::DeclarationWin => {
                assert_eq!(out.best_move, Move::win(), "`{sfen}`");
            }
        }
        // None of the fixtures is a dead or winning-declaration position.
        assert_eq!(out.kind, RootKind::Normal, "`{sfen}`");
    }
}
