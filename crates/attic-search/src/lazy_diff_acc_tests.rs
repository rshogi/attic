//! End-to-end search verification for evaluators using generic deferred position-diff
//! accumulators (`lazy_diff_acc`).
//!
//! Runs real alpha-beta, quiescence, and root searches with `verify_accumulator = true`
//! across diverse positions (opening, promotions, drops, sliders, entering kings, heavy
//! hands), asserting that every incremental evaluation inside the search tree matches a
//! full scratch rebuild bit for bit.
//!
//! Gated on `ATTIC_LAZY_DIFF_MODEL` (an `EvalDir` holding `nn.bin` or the `nn.bin` path).

use std::path::PathBuf;

use attic_eval::{NnueNetwork, load_network};
use attic_state::{Position, format_sfen, parse_sfen};
use attic_storage::TranspositionTable;

use super::QSearch;
use crate::qsearch::VALUE_INFINITE;

const FIXTURES: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    "k8/2+P+L+N+S3/9/4+B4/4+R4/9/4+p+l+n+s1/9/8K b 2G2S2N2L6P 1",
    "2K6/1+R+BGGGG2/9/9/9/9/9/1+r+bgggg2/6k2 b 10P10p 1",
    "9/2K6/1GGGG+R+B2/9/9/9/9/9/4k4 b 2S2N2L10P 1",
    "1n1g3+R1/1k2s2b1/p1pp1p1pp/1p2p1p2/7P1/2PP1P3/PP2P1P1P/1B1S1G3/LN1GK2NL b LNPgs2p 1",
    "l7l/4k4/l3p3l/9/4P4/9/L3P3L/5K3/L7L b 2G2S2N 1",
    "4k4/9/9/9/9/9/9/9/4K4 b RBG2S2N2L9Prbg2s2n2l9p 1",
];

fn load() -> Option<NnueNetwork> {
    let Some(path) = std::env::var_os("ATTIC_LAZY_DIFF_MODEL").map(PathBuf::from) else {
        eprintln!("ATTIC_LAZY_DIFF_MODEL is not set; skipping lazy_diff_acc search test");
        return None;
    };
    let path = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    Some(load_network(&path).expect("load model for lazy_diff_acc search verification"))
}

fn fresh_tt() -> TranspositionTable {
    let mut t = TranspositionTable::new();
    t.resize(16);
    t
}

fn fingerprint(pos: &Position) -> (String, u64) {
    (format_sfen(pos), pos.key())
}

#[test]
#[cfg_attr(miri, ignore)]
fn main_search_accumulator_matches_scratch_every_node() {
    let Some(net) = load() else {
        return;
    };
    let tt = fresh_tt();
    for &sfen in FIXTURES {
        for depth in 1..=5 {
            for (pv, cut) in [(true, false), (false, true)] {
                let mut pos = parse_sfen(sfen).expect("valid fixture SFEN");
                let before = fingerprint(&pos);
                let mut q = QSearch::new(&net, &tt);
                q.set_verify_accumulator(true);
                let (alpha, beta) = if pv {
                    (-VALUE_INFINITE, VALUE_INFINITE)
                } else {
                    (-1, 0)
                };
                q.run_search(&mut pos, alpha, beta, depth, cut, pv);
                assert_eq!(fingerprint(&pos), before, "{sfen} depth={depth} pv={pv}");
            }
        }
    }
    eprintln!(
        "PASS: main_search verified incremental == scratch at every node across all fixtures"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn quiescence_and_root_accumulator_match_scratch_every_node() {
    let Some(net) = load() else {
        return;
    };
    let tt = fresh_tt();
    for &sfen in FIXTURES {
        for read_tt in [false, true] {
            let mut pos = parse_sfen(sfen).expect("valid fixture SFEN");
            let before = fingerprint(&pos);
            let mut q = QSearch::new(&net, &tt);
            q.set_verify_accumulator(true);
            q.run(&mut pos, -VALUE_INFINITE, VALUE_INFINITE, true, read_tt);
            assert_eq!(fingerprint(&pos), before, "{sfen} read_tt={read_tt}");
        }
        let pos = parse_sfen(sfen).expect("valid fixture SFEN");
        let mut q = QSearch::new(&net, &tt);
        q.set_verify_accumulator(true);
        let out = q.run_root(&pos, 6);
        assert!(out.nodes > 0, "{sfen} root search produced 0 nodes");
    }
    eprintln!(
        "PASS: quiescence and depth-6 root searches verified incremental == scratch at every node"
    );
}
