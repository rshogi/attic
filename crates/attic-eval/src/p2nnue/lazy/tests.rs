//! The lazy stack alone, along search-like walks (descend, evaluate, back up,
//! try a sibling) replayed through [`Accumulator::push_lazy`] and
//! [`Accumulator::materialize`]: every evaluation must equal a rebuild's. The
//! walks jump several plies, cross king moves, threat tables and λ, and reuse
//! one Finny table and threat cache throughout.

use attic_state::{Move, Position, parse_sfen};

use super::super::tests::{FIXTURES, net};
use super::super::{Accumulator, FinnyCache, MoveDelta, evaluate_refreshed, evaluate_with};

#[derive(Clone, Copy)]
enum Op {
    Push(Move),
    Pop,
    Eval,
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

const MAX_DEPTH: usize = 10;

/// A walk from `root`: `n` nodes, each evaluated, depth at most `MAX_DEPTH`.
fn walk(root: &Position, n: usize, rng: &mut Rng) -> Vec<Op> {
    let mut pos = root.clone();
    let mut ops = vec![Op::Eval];
    let mut path = Vec::new();
    let mut nodes = 0;
    while nodes < n {
        let d = path.len();
        let descend = d == 0 || (d < MAX_DEPTH && rng.below(100) < 62);
        if descend {
            let mut moves: Vec<Move> = Vec::new();
            pos.generate_legal_all(&mut moves);
            if !moves.is_empty() {
                // Favour captures, as a quiescence search does.
                let caps: Vec<Move> = moves
                    .iter()
                    .copied()
                    .filter(|m| !m.is_drop() && pos.board().get(m.to_sq()).is_some())
                    .collect();
                let mv = if !caps.is_empty() && rng.below(2) == 0 {
                    caps[rng.below(caps.len() as u64) as usize]
                } else {
                    moves[rng.below(moves.len() as u64) as usize]
                };
                let u = pos.do_move(mv);
                path.push((mv, u));
                ops.push(Op::Push(mv));
                // Most nodes evaluate; some are cut before they do.
                if rng.below(100) < 85 {
                    ops.push(Op::Eval);
                }
                nodes += 1;
                continue;
            }
        }
        if let Some((mv, u)) = path.pop() {
            pos.undo_move(mv, u);
            ops.push(Op::Pop);
        }
    }
    while let Some((mv, u)) = path.pop() {
        pos.undo_move(mv, u);
        ops.push(Op::Pop);
    }
    ops
}

/// Replay `ops` from `root`, comparing every evaluation with a rebuild.
fn replay(
    root: &Position,
    ops: &[Op],
    stack: &mut [Accumulator],
    deltas: &mut [MoveDelta],
    cache: &mut FinnyCache,
) {
    let net = net();
    let mut pos = root.clone();
    stack[0].refresh(net, &pos);
    let mut undo = Vec::with_capacity(MAX_DEPTH + 1);
    let mut d = 0;
    for &op in ops {
        match op {
            Op::Push(mv) => {
                let delta = MoveDelta::from_move(&pos, mv);
                undo.push((mv, pos.do_move(mv)));
                let (a, b) = stack.split_at_mut(d + 1);
                Accumulator::push_lazy(&a[d], &mut b[0], net, &pos, &delta);
                deltas[d + 1] = delta;
                d += 1;
            }
            Op::Pop => {
                let (mv, u) = undo.pop().expect("a move to undo");
                pos.undo_move(mv, u);
                d -= 1;
            }
            Op::Eval => {
                Accumulator::materialize(&mut stack[..=d], &deltas[..=d], net, &pos, cache);
                assert_eq!(
                    evaluate_with(net, &stack[d], &pos),
                    evaluate_refreshed(net, &stack[d], &pos),
                    "{}",
                    attic_state::format_sfen(&pos)
                );
            }
        }
    }
}

/// The walks (root and ops), a stack and its deltas.
type Setup = (Vec<(Position, Vec<Op>)>, Vec<Accumulator>, Vec<MoveDelta>);

fn setup() -> Setup {
    let mut rng = Rng(0x0000_ddb1_a5e5_eed5);
    let mut walks = Vec::new();
    for sfen in FIXTURES {
        let mut pos = parse_sfen(sfen).unwrap();
        // A few roots per fixture, further into the game.
        for _ in 0..4 {
            walks.push((pos.clone(), walk(&pos, 3000, &mut rng)));
            for _ in 0..12 {
                let mut moves: Vec<Move> = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                pos.do_move(moves[rng.below(moves.len() as u64) as usize]);
            }
        }
    }
    let stack = (0..=MAX_DEPTH).map(|_| Accumulator::new()).collect();
    let deltas = vec![MoveDelta::EMPTY; MAX_DEPTH + 1];
    (walks, stack, deltas)
}

/// The walk evaluates what a rebuild does.
#[test]
fn walk_matches_a_rebuild() {
    let (walks, mut stack, mut deltas) = setup();
    let mut cache = FinnyCache::new();
    for (root, ops) in &walks {
        replay(
            root,
            &ops[..ops.len().min(2500)],
            &mut stack,
            &mut deltas,
            &mut cache,
        );
    }
}
