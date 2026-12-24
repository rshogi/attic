//! A-only: a lazily materialized accumulator must be the accumulator a full refresh
//! builds, at every frame the search can evaluate.
//!
//! The stack is driven as the search drives it: `push_lazy` on a move, `materialize` only
//! when a node evaluates, and an undo only lowers the depth. A check compares the whole
//! accumulator (through its `Debug` form, so the progress sums are compared too, not only
//! the bucket they fall in), then the lazy, full, and scalar scores.
//!
//! The walks start from every oracle position (they sit around the bucket thresholds) and
//! cover drops, captures, promotions, king moves, a king stepping away and back, null
//! moves, siblings, undos and the eager `update_after_move`.
//!
//! Gated on `ATTIC_AONLY_MODEL`; `ATTIC_AONLY_PLIES` (default 40) is the steps per walk.
//!
//! ```text
//! ATTIC_AONLY_MODEL=/path/to/nn.bin \
//!   cargo test --release -p attic-eval --features aonly_1024_i8_progress8 \
//!   --test aonly_incremental -- --nocapture
//! ```

#![cfg(feature = "aonly")]

mod aonly_common;

use aonly_common::{ORACLE, model, rows};
use attic_eval::{Accumulator, MoveDelta, NnueNetwork, evaluate, evaluate_with, layer_stack_index};
use attic_state::{
    Move, PieceKind, Position, Undo, format_sfen, format_usi_move, parse_sfen, parse_usi_move,
};

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
const CAPACITY: usize = 64;

#[derive(Default, Debug)]
struct Coverage {
    drops: usize,
    captures: usize,
    promotions: usize,
    king_moves: usize,
    king_returns: usize,
    nulls: usize,
    siblings: usize,
    undos: usize,
    eager: usize,
    checks: usize,
    buckets: [usize; 8],
}

struct Line<'a> {
    net: &'a NnueNetwork,
    pos: Position,
    accs: Vec<Accumulator>,
    deltas: Vec<MoveDelta>,
    moves: Vec<(Move, Undo)>,
    cov: &'a mut Coverage,
}

fn refreshed(net: &NnueNetwork, pos: &Position) -> Accumulator {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    acc
}

fn is_king_move(pos: &Position, mv: Move) -> bool {
    !mv.is_drop()
        && pos
            .board()
            .get(mv.from_sq())
            .is_some_and(|p| p.kind == PieceKind::King)
}

impl<'a> Line<'a> {
    fn new(net: &'a NnueNetwork, sfen: &str, cov: &'a mut Coverage) -> Self {
        let pos = parse_sfen(sfen).unwrap_or_else(|e| panic!("{sfen}: {e:?}"));
        let mut accs = vec![Accumulator::new(); CAPACITY];
        accs[0].refresh(net, &pos);
        Line {
            net,
            pos,
            accs,
            deltas: vec![MoveDelta::EMPTY; CAPACITY],
            moves: Vec::new(),
            cov,
        }
    }

    fn depth(&self) -> usize {
        self.moves.len()
    }

    fn push(&mut self, mv: Move) {
        self.cov.drops += usize::from(mv.is_drop());
        self.cov.captures += usize::from(self.pos.board().get(mv.to_sq()).is_some());
        self.cov.promotions += usize::from(mv.is_promote());
        self.cov.king_moves += usize::from(is_king_move(&self.pos, mv));
        let delta = MoveDelta::from_move(&self.pos, mv);
        let undo = self.pos.do_move(mv);
        self.moves.push((mv, undo));
        let d = self.depth();
        Accumulator::push_lazy(&mut self.accs[d], &self.pos);
        self.deltas[d] = delta;
    }

    fn pop(&mut self) {
        let (mv, undo) = self.moves.pop().expect("a move to take back");
        self.pos.undo_move(mv, undo);
        self.cov.undos += 1;
    }

    fn context(&self) -> String {
        let line: Vec<String> = self.moves.iter().map(|m| format_usi_move(m.0)).collect();
        format!("{} after {line:?}", format_sfen(&self.pos))
    }

    /// Materialize the current frame and hold it to the three from-scratch answers.
    fn check(&mut self) {
        let d = self.depth();
        Accumulator::materialize(
            &mut self.accs[..=d],
            &self.deltas[..=d],
            self.net,
            &self.pos,
        );
        self.assert_is_refresh(&self.accs[d], "lazy");
        self.cov.checks += 1;
        self.cov.buckets[layer_stack_index(self.net, &self.pos)] += 1;
    }

    fn assert_is_refresh(&self, acc: &Accumulator, what: &str) {
        let ctx = || format!("{what}: {}", self.context());
        assert!(acc.is_materialized(), "{}", ctx());
        let fresh = refreshed(self.net, &self.pos);
        assert!(
            format!("{acc:?}") == format!("{fresh:?}"),
            "accumulator state differs from a refresh; {}",
            ctx()
        );
        let full = evaluate(self.net, &self.pos);
        assert_eq!(evaluate_with(self.net, acc, &self.pos), full, "{}", ctx());
        assert_eq!(
            self.net.evaluate_scalar_for_bench(&self.pos),
            full,
            "scalar; {}",
            ctx()
        );
    }

    /// `update_after_move` returns the child without moving the position.
    fn eager(&mut self, mv: Move) {
        self.check();
        let before = format_sfen(&self.pos);
        let d = self.depth();
        let child = self.accs[d].update_after_move(self.net, &mut self.pos, mv);
        assert_eq!(format_sfen(&self.pos), before, "update_after_move moved");
        let undo = self.pos.do_move(mv);
        self.assert_is_refresh(&child, "update_after_move");
        self.pos.undo_move(mv, undo);
        self.cov.eager += 1;
    }

    fn unwind_checking_every_frame(&mut self) {
        self.check();
        while self.depth() > 0 {
            self.pop();
            self.check();
        }
    }
}

/// A small deterministic xorshift64*.
struct Rng(u64);

impl Rng {
    fn pick(&mut self, n: usize) -> usize {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) % n as u64) as usize
    }
}

/// Half the time a rare kind of move; often the king move that undoes this side's last one.
fn choose(line: &mut Line, legal: &[Move], rng: &mut Rng) -> Move {
    let back = line.depth().checked_sub(2).map(|i| line.moves[i].0);
    if let Some(prev) = back
        && !prev.is_drop()
        && rng.pick(2) == 0
        && let Some(&mv) = legal.iter().find(|&&m| {
            is_king_move(&line.pos, m) && m.from_sq() == prev.to_sq() && m.to_sq() == prev.from_sq()
        })
    {
        line.cov.king_returns += 1;
        return mv;
    }
    if rng.pick(2) == 0 {
        let rare: Vec<Move> = legal
            .iter()
            .copied()
            .filter(|&m| {
                m.is_drop()
                    || m.is_promote()
                    || line.pos.board().get(m.to_sq()).is_some()
                    || is_king_move(&line.pos, m)
            })
            .collect();
        if !rare.is_empty() {
            return rare[rng.pick(rare.len())];
        }
    }
    legal[rng.pick(legal.len())]
}

fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    legal
}

/// Pass the turn (the accumulator is kept, as in the search), play on, and take it back.
fn null_move(line: &mut Line, rng: &mut Rng) {
    if line.pos.in_check() {
        return;
    }
    line.pos.do_null_move();
    line.cov.nulls += 1;
    if rng.pick(2) == 0 {
        line.check();
    }
    let legal = legal_moves(&line.pos);
    if !legal.is_empty() {
        let mv = legal[rng.pick(legal.len())];
        line.push(mv);
        line.check();
        line.pop();
        line.check();
    }
    line.pos.undo_null_move();
}

fn walk(line: &mut Line, rng: &mut Rng, steps: usize) {
    for _ in 0..steps {
        let legal = legal_moves(&line.pos);
        if legal.is_empty() || line.depth() >= CAPACITY - 4 {
            for _ in 0..line.depth().min(1 + rng.pick(8)) {
                line.pop();
            }
            if legal.is_empty() && line.depth() == 0 {
                break;
            }
            continue;
        }
        match rng.pick(16) {
            0 => {
                for _ in 0..line.depth().min(1 + rng.pick(4)) {
                    line.pop();
                }
                if rng.pick(2) == 0 {
                    line.check();
                }
            }
            1 => null_move(line, rng),
            2 => {
                for _ in 0..3 {
                    line.push(legal[rng.pick(legal.len())]);
                    if rng.pick(3) != 0 {
                        line.check();
                    }
                    line.pop();
                    line.cov.siblings += 1;
                }
            }
            3 => line.eager(legal[rng.pick(legal.len())]),
            _ => {
                let mv = choose(line, &legal, rng);
                line.push(mv);
                // Mostly left unevaluated, so that replays span several plies.
                if rng.pick(4) == 0 {
                    line.check();
                }
            }
        }
    }
    line.unwind_checking_every_frame();
}

/// Both kings leave their squares and return while nothing is evaluated. Comparing only the
/// ends of such a span would miss the king moves inside it; every frame popped to afterwards
/// must be right for its own king squares.
#[test]
fn king_away_and_back_while_unevaluated() {
    let Some(model) = model() else {
        return;
    };
    let lines: [&[&str]; 2] = [
        &["7g7f", "3c3d", "5i5h", "5a5b", "5h5i", "5b5a"],
        &[
            "7g7f", "3c3d", "8h2b+", "3a2b", "B*4e", "5a5b", "5i5h", "5b5a", "5h5i", "B*5e",
            "4e6c+", "5a4b",
        ],
    ];
    for usi in lines {
        for keep in 0..=usi.len() {
            let mut cov = Coverage::default();
            let mut line = Line::new(&model.net, STARTPOS, &mut cov);
            for s in usi {
                let mv = parse_usi_move(s, &line.pos).unwrap_or_else(|e| panic!("{s}: {e:?}"));
                line.push(mv);
            }
            // Pop to `keep` with and without having evaluated the top first.
            if keep % 2 == 0 {
                line.check();
            }
            while line.depth() > keep {
                line.pop();
            }
            line.unwind_checking_every_frame();
        }
    }
}

#[test]
fn random_walks_match_full_refresh() {
    let Some(model) = model() else {
        return;
    };
    let steps = std::env::var("ATTIC_AONLY_PLIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    let mut cov = Coverage::default();
    for (i, row) in rows(ORACLE).iter().enumerate() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (i as u64 + 1).wrapping_mul(0xD1B5_4A32));
        let mut line = Line::new(&model.net, row.sfen, &mut cov);
        walk(&mut line, &mut rng, steps);
        assert_eq!(
            format_sfen(&line.pos),
            format_sfen(&parse_sfen(row.sfen).expect("oracle SFEN"))
        );
    }
    eprintln!("A-only incremental coverage: {cov:?}");
    if steps >= 40 {
        assert!(cov.drops > 100 && cov.captures > 100, "{cov:?}");
        assert!(cov.promotions > 50 && cov.king_moves > 100, "{cov:?}");
        assert!(cov.king_returns > 10 && cov.nulls > 50, "{cov:?}");
        assert!(cov.siblings > 100 && cov.undos > 500, "{cov:?}");
        assert!(cov.eager > 50 && cov.checks > 1000, "{cov:?}");
        assert!(cov.buckets.iter().all(|&n| n > 0), "{cov:?}");
    }
}

/// A side without a king contributes nothing to the progress sum and must not panic.
#[test]
fn position_missing_a_king_is_consistent() {
    let Some(model) = model() else {
        return;
    };
    let mut cov = Coverage::default();
    let mut line = Line::new(&model.net, "4k4/9/9/9/9/9/9/9/9 b P 1", &mut cov);
    line.check();
    let mv = parse_usi_move("P*5e", &line.pos).expect("drop parses");
    line.push(mv);
    line.unwind_checking_every_frame();
}
