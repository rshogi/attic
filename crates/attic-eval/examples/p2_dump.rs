//! Evaluate trajectories with p2shogi v9's network and print every intermediate, to
//! put beside the reference engine's `eval` command (`scripts/p2shogi_parity.py`).
//!
//! ```text
//! cargo run --release -p attic-eval --features p2nnue_halfkahm_1024_15_32_opn_kh \
//!     --example p2_dump -- --eval-dir DIR < trajectories.txt
//! ```
//!
//! Each input line is `sfen <board> <side> <hand> <ply> [moves m1 .. mk]` (or
//! `startpos [moves ..]`). For every position along it, the root and the position
//! after each move, one tab-separated row:
//!
//! ```text
//! sfen  bucket  prog  eff_fv  main_raw  psqt  raw_total  opn_raw  opn_cal  lam  blend  cp  inc_cp  kids
//! ```
//!
//! `cp` is the evaluation built from scratch; `inc_cp` the one from an accumulator
//! carried move by move down the line (each move's parts derived from the
//! previous position's, and the progress sum carried as the reference's search
//! carries it). `kids` is how many of the position's legal moves were also tried
//! (`--kids N`, the first N in generation order and every capture, drop,
//! promotion and king move up to 4N): each child's accumulator is derived from
//! this position's. Every incremental evaluation is compared with one rebuilt from
//! scratch at the same progress sum; a mismatch is printed to stderr and makes the
//! exit status 1. (The sum itself is path-dependent and is checked by the search
//! comparison, `scripts/p2shogi_search_check.py`.)

use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;

use attic_eval::p2nnue::{
    Accumulator, FinnyCache, MoveDelta, breakdown, evaluate, evaluate_refreshed,
};
use attic_eval::{evaluate_with, load_network};
use attic_state::{Move, Position, format_sfen, parse_sfen, parse_usi_move};

fn main() {
    let mut dir = None;
    let mut kids = 0usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--eval-dir" => dir = args.next().map(PathBuf::from),
            "--opt" => {
                let kv = args.next().unwrap_or_default();
                let (k, v) = kv.split_once('=').expect("--opt NAME=VALUE");
                let v: i64 = match v {
                    "true" => 1,
                    "false" => 0,
                    _ => v.parse().expect("an integer option value"),
                };
                assert!(
                    attic_eval::p2nnue::params::set_option(k, v),
                    "unknown option {k}"
                );
            }
            "--kids" => kids = args.next().and_then(|n| n.parse().ok()).unwrap_or(0),
            other => {
                eprintln!("unknown argument {other:?}");
                std::process::exit(2);
            }
        }
    }
    let Some(dir) = dir else {
        eprintln!("usage: p2_dump --eval-dir DIR [--kids N] [--opt NAME=VALUE ..] < lines");
        std::process::exit(2);
    };
    let net = load_network(&dir.join("nn.bin")).unwrap_or_else(|e| {
        eprintln!("{}: {e}", dir.display());
        std::process::exit(1);
    });

    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut cache = FinnyCache::new();
    let mut bad = 0usize;
    let mut checked = 0usize;
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("stdin is readable");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (base, moves) = match line.split_once(" moves ") {
            Some((b, m)) => (b, m.split_whitespace().collect::<Vec<_>>()),
            None => (line, Vec::new()),
        };
        let mut pos = if base == "startpos" {
            Position::startpos()
        } else {
            parse_sfen(base.trim_start_matches("sfen ")).unwrap_or_else(|e| panic!("{base}: {e:?}"))
        };
        let mut acc = Box::new(Accumulator::new());
        acc.refresh(&net, &pos);
        let mut i = 0;
        loop {
            // The `eval` command picks the bucket-offset table by the side to move.
            attic_eval::p2nnue::select_offset_table(
                pos.side_to_move() == attic_state::Color::Black,
            );
            // Built from scratch, every part.
            let mut full = Box::new(Accumulator::new());
            full.refresh(&net, &pos);
            let b = breakdown(&net, &full, &pos);
            let scratch = evaluate(&net, &pos);
            let inc = evaluate_with(&net, &acc, &pos);
            let inc_ref = evaluate_refreshed(&net, &acc, &pos);
            if scratch != b.cp || inc != inc_ref {
                bad += 1;
                eprintln!(
                    "MISMATCH line {line:?} ply {i}: breakdown {} evaluate {scratch} incremental {inc} \
                     rebuilt at its progress {inc_ref}",
                    b.cp
                );
            }
            // Children.
            let mut tried = 0;
            if kids > 0 {
                let mut legal = Vec::new();
                pos.generate_legal_all(&mut legal);
                let special = |m: &Move, p: &Position| {
                    m.is_drop()
                        || m.is_promote()
                        || p.board().get(m.to_sq()).is_some()
                        || p.board()
                            .get(m.from_sq())
                            .is_some_and(|x| x.kind == attic_state::PieceKind::King)
                };
                let picks: Vec<Move> = legal
                    .iter()
                    .enumerate()
                    .filter(|(k, m)| *k < kids || special(m, &pos))
                    .map(|(_, m)| *m)
                    .take(4 * kids)
                    .collect();
                for m in picks {
                    attic_eval::p2nnue::select_offset_table(
                        pos.side_to_move() == attic_state::Color::White,
                    );
                    let d = MoveDelta::from_move(&pos, m);
                    let undo = pos.do_move(m);
                    let mut child = Box::new(Accumulator::new());
                    Accumulator::derive_into_cached(&acc, &mut child, &net, &pos, &d, &mut cache);
                    let a = evaluate_with(&net, &child, &pos);
                    let f = evaluate_refreshed(&net, &child, &pos);
                    checked += 1;
                    if a != f {
                        bad += 1;
                        eprintln!(
                            "CHILD MISMATCH {} after {}: incremental {a} scratch {f}",
                            format_sfen(&pos),
                            attic_state::format_usi_move(m)
                        );
                    }
                    pos.undo_move(m, undo);
                    tried += 1;
                }
            }
            writeln!(
                out,
                "{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                format_sfen(&pos),
                b.bucket,
                b.prog,
                b.eff_fv,
                b.main_raw,
                b.psqt,
                b.raw_total,
                b.opn_raw,
                b.opn_cal,
                b.lam,
                b.blend_total,
                b.cp,
                inc,
                tried
            )
            .expect("stdout is writable");
            if i == moves.len() {
                break;
            }
            let m =
                parse_usi_move(moves[i], &pos).unwrap_or_else(|e| panic!("{}: {e:?}", moves[i]));
            let d = MoveDelta::from_move(&pos, m);
            let _undo = pos.do_move(m);
            let mut child = Box::new(Accumulator::new());
            Accumulator::derive_into_cached(&acc, &mut child, &net, &pos, &d, &mut cache);
            acc = child;
            i += 1;
        }
    }
    out.flush().expect("stdout is writable");
    eprintln!("children checked: {checked}, mismatches: {bad}");
    if bad > 0 {
        std::process::exit(1);
    }
}
