//! Generate positions for the Rijin parity checks: from each start position, a seeded random
//! walk that rotates through move categories (capture, promotion, drop, check, king move,
//! any), printing the start and every prefix as `sfen ... moves ...`.
//!
//!     rijin_positions <plies> <seed> [quiet] < start-sfens
//!
//! With `quiet`, every move is one that makes no progress (no pawn move, no capture, no
//! drop), so the positions run deep into Rijin's QuietDecay.

use std::io::BufRead;

use attic_state::{Move, PieceKind, Position, format_sfen, format_usi_move, parse_sfen};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let plies: usize = args.next().expect("plies").parse().unwrap();
    let mut rng = Rng(args.next().expect("seed").parse::<u64>().unwrap() | 1);
    let quiet_only = args.next().as_deref() == Some("quiet");
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let sfen = line.trim().trim_start_matches("sfen ").to_string();
        if sfen.is_empty() {
            continue;
        }
        let mut pos: Position = parse_sfen(&sfen).expect("sfen");
        let start = format_sfen(&pos);
        let mut moves: Vec<String> = Vec::new();
        println!("sfen {start}");
        for ply in 0..plies {
            let mut legal: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut legal);
            if legal.is_empty() {
                break;
            }
            let board = pos.board();
            let us = pos.side_to_move();
            let category = (ply + rng.below(3)) % 6;
            let pick: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|&m| match category {
                    0 => !m.is_drop() && board.get(m.to_sq()).is_some(),
                    1 => m.is_promote(),
                    2 => m.is_drop(),
                    3 => pos.gives_check(m),
                    4 => {
                        !m.is_drop()
                            && board.get(m.from_sq()).map(|p| p.kind) == Some(PieceKind::King)
                    }
                    _ => true,
                })
                .collect();
            let quiet: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|&m| {
                    !m.is_drop()
                        && board.get(m.to_sq()).is_none()
                        && board
                            .get(m.from_sq())
                            .is_some_and(|p| p.kind != PieceKind::Pawn || p.promoted)
                })
                .collect();
            if quiet_only && quiet.is_empty() {
                break;
            }
            let pool = if quiet_only {
                &quiet
            } else if pick.is_empty() {
                &legal
            } else {
                &pick
            };
            // King walks forward now and then, to reach the entering-king region.
            let mv = if !quiet_only && category == 4 && rng.below(2) == 0 {
                *pool
                    .iter()
                    .max_by_key(|m| {
                        let r = m.to_sq().rank() as i32;
                        if us == attic_state::Color::Black {
                            -r
                        } else {
                            r
                        }
                    })
                    .unwrap()
            } else {
                pool[rng.below(pool.len())]
            };
            moves.push(format_usi_move(mv));
            pos.do_move(mv);
            println!("sfen {start} moves {}", moves.join(" "));
        }
    }
}
