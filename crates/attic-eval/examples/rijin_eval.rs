//! Evaluate positions with Rijin 1.0's network, as a refresh and incrementally.
//!
//!     rijin_eval <eval-dir> < lines
//!
//! Each input line is `sfen <board> <side> <hand> <ply> [moves m1 m2 ...]` or
//! `startpos [moves ...]`; each output line is `<refresh> <incremental>`, the static
//! evaluation of the position after the moves, side-to-move perspective. The incremental value
//! derives the accumulator move by move from a refresh of the first position, through the
//! finny table, as the search does.

use std::io::{BufRead, Write};
use std::path::Path;

use attic_eval::{
    Accumulator, FinnyCache, MoveDelta, evaluate, evaluate_with, load_network_with_warnings,
};
use attic_state::{Position, STARTPOS_SFEN, parse_sfen, parse_usi_move};

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: rijin_eval <eval-dir>");
    let (net, warnings) =
        load_network_with_warnings(&Path::new(&dir).join("nn.bin")).expect("load nn.bin");
    for w in warnings {
        eprintln!("warning: {w}");
    }
    let mut cache = FinnyCache::new();
    let stdin = std::io::stdin();
    let mut out = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (head, moves) = match line.split_once(" moves ") {
            Some((h, m)) => (h, m.split_whitespace().collect::<Vec<_>>()),
            None => (line, Vec::new()),
        };
        let sfen = if head == "startpos" {
            STARTPOS_SFEN
        } else {
            head.strip_prefix("sfen ").expect("sfen or startpos")
        };
        let mut pos: Position = parse_sfen(sfen).expect("sfen");
        let mut acc = Accumulator::new();
        acc.refresh(&net, &pos);
        for usi in moves {
            let mv = parse_usi_move(usi, &pos).expect("move");
            let delta = MoveDelta::from_move(&pos, mv);
            pos.do_move(mv);
            let mut child = Accumulator::new();
            Accumulator::derive_into_cached(&acc, &mut child, &net, &pos, &delta, &mut cache);
            acc = child;
        }
        writeln!(
            out,
            "{} {}",
            evaluate(&net, &pos),
            evaluate_with(&net, &acc, &pos)
        )
        .unwrap();
    }
}
