use attic_state::{Move, PieceKind, Position, Undo, parse_sfen, parse_usi_move};

use super::network::AOnlyNetwork;
use super::network_tests::{Rng, synthetic_network};
use super::{Accumulator, MoveDelta, evaluate, evaluate_with, layer_stack_index};

/// The search's use of the stack: a slot and a delta per ply.
struct Line<'a> {
    net: &'a AOnlyNetwork,
    pos: Position,
    stack: Vec<Accumulator>,
    deltas: Vec<MoveDelta>,
    played: Vec<(Move, Undo)>,
}

impl<'a> Line<'a> {
    fn new(net: &'a AOnlyNetwork, sfen: &str) -> Self {
        let pos = parse_sfen(sfen).unwrap();
        // Slots are reused across lines in a search, so leave rubbish in them.
        let mut used = Accumulator::new();
        used.refresh(net, &Position::startpos());
        let mut stack = vec![used; 256];
        stack[0].refresh(net, &pos);
        Self {
            net,
            pos,
            stack,
            deltas: vec![MoveDelta::EMPTY; 256],
            played: Vec::new(),
        }
    }

    fn play(&mut self, mv: Move) {
        let delta = MoveDelta::from_move(&self.pos, mv);
        self.played.push((mv, self.pos.do_move(mv)));
        let ply = self.played.len();
        Accumulator::push_lazy(&mut self.stack[ply], &self.pos);
        self.deltas[ply] = delta;
    }

    fn usi(&mut self, moves: &str) {
        for text in moves.split(' ') {
            let mv = parse_usi_move(text, &self.pos).unwrap();
            assert!(legal(&self.pos).contains(&mv), "{text}");
            self.play(mv);
        }
    }

    fn undo(&mut self) {
        let (mv, undo) = self.played.pop().unwrap();
        self.pos.undo_move(mv, undo);
    }

    /// Evaluates the current ply as the search does and holds it to a rebuild.
    fn check(&mut self) {
        let ply = self.played.len();
        Accumulator::materialize(
            &mut self.stack[..=ply],
            &self.deltas[..=ply],
            self.net,
            &self.pos,
        );
        let mut fresh = Accumulator::new();
        fresh.refresh(self.net, &self.pos);
        let acc = &self.stack[ply];
        assert!(acc.is_materialized());
        assert!(acc.sums() == fresh.sums(), "ply {ply}");
        assert_eq!(
            evaluate_with(self.net, acc, &self.pos),
            evaluate(self.net, &self.pos)
        );
    }

    /// Pops to the root, checking every ply on the way.
    fn check_down(&mut self) {
        self.check();
        while !self.played.is_empty() {
            self.undo();
            self.check();
        }
    }
}

fn legal(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::new();
    pos.generate_legal_all(&mut moves);
    moves
}

const START: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// Both kings leave and come back while pieces move, and nothing evaluates until the end.
/// The kings of the first and last ply agree, but the pawn moves were made with the kings
/// elsewhere, so comparing only those two would keep their weights for the wrong square.
#[test]
fn a_king_that_left_and_came_back_unevaluated() {
    let net = synthetic_network(0x65);
    let mut line = Line::new(&net, START);
    line.usi("5i5h 5a5b 7g7f 3c3d 5h5i 5b5a");
    line.check_down();

    // The same with a ply in the middle evaluated.
    line.usi("5i5h 5a5b 7g7f");
    line.check();
    line.usi("3c3d 5h5i 5b5a 2g2f");
    line.check_down();
}

/// A king stands still since a ply above the root's: its sum starts from that ply.
#[test]
fn one_king_moves_and_the_other_sum_is_replayed() {
    let net = synthetic_network(0x66);
    let mut line = Line::new(&net, START);
    line.usi("7g7f 3c3d 8h2b+ 3a2b B*4e 5a4b 4e3d");
    line.check();
    // The plies between were filled in for the king that stood still.
    line.undo();
    line.undo();
    line.check_down();
}

#[test]
fn siblings_and_the_passed_turn_reuse_the_parent() {
    let net = synthetic_network(0x67);
    let mut line = Line::new(&net, START);
    line.usi("7g7f 3c3d");
    for mv in legal(&line.pos) {
        line.play(mv);
        line.check();
        if !line.pos.in_check() {
            line.pos.do_null_move();
            line.check();
            line.pos.undo_null_move();
        }
        line.undo();
    }
    line.check_down();
}

#[test]
fn update_after_move_is_complete_and_leaves_its_arguments() {
    let net = synthetic_network(0x68);
    for sfen in [
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3+p+s4/3+RK4/3+b1+l3/9/9/9/9/9 b 2R2G4N17P 1",
    ] {
        let mut pos = parse_sfen(sfen).unwrap();
        let mut root = Accumulator::new();
        root.refresh(&net, &pos);
        let before = (pos.clone(), root.clone());
        for mv in legal(&pos) {
            let child = root.update_after_move(&net, &mut pos, mv);
            assert!(child.is_materialized());
            assert!(pos == before.0 && root.sums() == before.1.sums());
            // An accumulator that stands for nothing yet gives the same child.
            let from_new = Accumulator::new().update_after_move(&net, &mut pos, mv);
            let undo = pos.do_move(mv);
            let mut fresh = Accumulator::new();
            fresh.refresh(&net, &pos);
            pos.undo_move(mv, undo);
            assert!(child.sums() == fresh.sums());
            assert!(from_new.sums() == fresh.sums());
        }
    }
}

/// Positions the schema cannot follow by difference: read afresh, never out of bounds.
#[test]
fn positions_no_game_reaches_do_not_break_the_stack() {
    let net = synthetic_network(0x69);
    // Black takes a third rook, which the hand has no slot for. The capture itself is not
    // undone: the position does not give the rook back either.
    let mut line = Line::new(&net, "4k4/9/9/9/4r4/4P4/9/9/4K4 b 2R 1");
    line.usi("5f5e 5a5b R*3c 5b6a 5e5d");
    line.check();
    for _ in 0..4 {
        line.undo();
        line.check();
    }
    // Forty-two pieces: every ply is worth zero.
    let board = START.split(' ').next().unwrap();
    let mut line = Line::new(&net, &format!("{board} b 2P 1"));
    line.usi("7g7f 5a5b");
    line.check();
    assert_eq!(evaluate(&net, &line.pos), 0);
    line.check_down();
    // No white king.
    let mut line = Line::new(&net, "9/9/4p4/9/9/9/4P4/9/4K4 b G 1");
    for text in ["G*5d", "5c5d", "5i5h", "5d5e"] {
        // The generator lists nothing for a side without a king.
        line.play(parse_usi_move(text, &line.pos).unwrap());
    }
    line.check_down();
}

/// Random moves, undos, skipped evaluations and passed turns.
#[test]
fn a_random_walk_matches_a_rebuild_at_every_evaluation() {
    let net = synthetic_network(0x5eed);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (mut captures, mut drops, mut promotions, mut kings, mut passes) = (0, 0, 0, 0, 0);
    let mut buckets = [false; 8];
    for sfen in [
        START,
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    ] {
        let mut line = Line::new(&net, sfen);
        for _ in 0..1_500 {
            let moves = legal(&line.pos);
            let depth = line.played.len();
            if depth > 0 && (moves.is_empty() || depth > 250 || rng.below(10) < 4) {
                line.undo();
            } else if !moves.is_empty() {
                // Kings move seldom among all the drops, so ask for them now and then.
                let is_king = |mv: &Move| mv.moved_piece_after().kind == PieceKind::King;
                let steps: Vec<Move> = moves.iter().copied().filter(is_king).collect();
                let pool = if rng.below(4) == 0 && !steps.is_empty() {
                    &steps
                } else {
                    &moves
                };
                let mv = pool[rng.below(pool.len())];
                captures += usize::from(line.pos.board().get(mv.to_sq()).is_some());
                drops += usize::from(mv.is_drop());
                promotions += usize::from(mv.is_promote());
                kings += usize::from(is_king(&mv));
                line.play(mv);
            }
            if rng.below(3) == 0 {
                line.check();
                buckets[layer_stack_index(&net, &line.pos)] = true;
            }
            if rng.below(8) == 0 && !line.pos.in_check() {
                line.pos.do_null_move();
                line.check();
                line.pos.undo_null_move();
                passes += 1;
            }
        }
        line.check_down();
    }
    assert!(captures > 50 && drops > 50 && promotions > 20 && kings > 200 && passes > 100);
    assert!(buckets.iter().filter(|&&b| b).count() >= 6, "{buckets:?}");
}
