use std::collections::BTreeSet;

use attic_state::{Color, Move, Piece, PieceKind, Position, Square, parse_sfen, parse_usi_move};

use super::schema::{
    BaseFeatureDelta, SemanticAtom, base_index, move_delta, position_atoms, progress_index,
};
use super::{BASE_INPUTS, BASE_MAX_ACTIVE, KING_NONE, PROGRESS_INPUTS};

const KINDS: [PieceKind; 8] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
    PieceKind::King,
];
const COLORS: [Color; 2] = [Color::Black, Color::White];

fn sq(index: u8) -> Square {
    Square::from_index(index).unwrap()
}

/// Every piece a board can hold, both sides, fourteen kinds each.
fn pieces() -> Vec<Piece> {
    COLORS
        .into_iter()
        .flat_map(|color| {
            let plain = KINDS.map(|kind| Piece::new(kind, color));
            let promoted = KINDS.map(|kind| Piece::promoted(kind, color));
            plain.into_iter().chain(promoted.into_iter().flatten())
        })
        .collect()
}

fn hand_atoms() -> Vec<SemanticAtom> {
    let mut atoms = Vec::new();
    for owner in COLORS {
        for kind in KINDS {
            atoms.extend((0..=18).filter_map(|slot| SemanticAtom::hand(owner, kind, slot)));
        }
    }
    atoms
}

fn all_atoms() -> Vec<SemanticAtom> {
    let mut atoms = hand_atoms();
    for piece in pieces() {
        atoms.extend((0..81).map(|i| SemanticAtom::board(piece, sq(i))));
    }
    atoms
}

fn base_rows(pos: &Position, side: Color) -> Vec<usize> {
    let atoms = position_atoms(pos).unwrap();
    let mut rows: Vec<_> = atoms.iter().map(|&a| base_index(a, side)).collect();
    rows.sort_unstable();
    rows
}

fn progress_rows(pos: &Position, side: Color, king: u8) -> Vec<usize> {
    let atoms = position_atoms(pos).unwrap();
    let mut rows: Vec<_> = atoms
        .iter()
        .filter_map(|&a| progress_index(a, side, king))
        .collect();
    rows.sort_unstable();
    rows
}

/// The rows of a position worked out by hand: White king 1a (0), Black tokin 8b (64), Black
/// horse 7c (56), White dragon 6d (48), Black king 9i (80), two pawns and a knight held.
#[test]
fn rows_of_a_position_by_hand() {
    let pos = parse_sfen("8k/1+P7/2+B6/3+r5/9/9/9/9/K8 w 2Pn 1").unwrap();
    let sorted = |mut rows: Vec<usize>| {
        rows.sort_unstable();
        rows
    };
    assert_eq!(
        base_rows(&pos, Color::Black),
        sorted(vec![1701, 712, 1028, 2235, 647, 2268, 2269, 2328])
    );
    assert_eq!(
        base_rows(&pos, Color::White),
        sorted(vec![647, 1798, 2130, 1085, 1701, 2306, 2307, 2290])
    );
    let king = 80 * 1534;
    assert_eq!(
        progress_rows(&pos, Color::Black, 80),
        sorted([464, 618, 1501, 0, 1, 60].map(|r| king + r).to_vec())
    );
    assert_eq!(
        progress_rows(&pos, Color::White, 0),
        sorted([1145, 1315, 756, 38, 39, 22].map(|r| king + r).to_vec())
    );
    assert_eq!(
        progress_rows(&pos, Color::White, 10),
        sorted(
            [1145, 1315, 756, 38, 39, 22]
                .map(|r| 70 * 1534 + r)
                .to_vec()
        )
    );
}

#[test]
fn base_rows_are_a_bijection_that_rotates() {
    let king = SemanticAtom::board(Piece::new(PieceKind::King, Color::Black), sq(0));
    assert_eq!(base_index(king, Color::White), 1781);
    for side in COLORS {
        let rows: BTreeSet<_> = all_atoms()
            .into_iter()
            .map(|a| base_index(a, side))
            .collect();
        assert_eq!(all_atoms().len(), BASE_INPUTS);
        assert!(rows.into_iter().eq(0..BASE_INPUTS));
    }
    for piece in pieces() {
        let other = Piece {
            color: piece.color.flip(),
            ..piece
        };
        for i in 0..81 {
            assert_eq!(
                base_index(SemanticAtom::board(piece, sq(i)), Color::White),
                base_index(SemanticAtom::board(other, sq(80 - i)), Color::Black)
            );
        }
    }
}

#[test]
fn progress_rows_cover_the_table_without_kings() {
    for side in COLORS {
        let mut rows = BTreeSet::new();
        for king in 0..81 {
            rows.extend(
                all_atoms()
                    .into_iter()
                    .filter_map(|a| progress_index(a, side, king)),
            );
        }
        assert!(rows.into_iter().eq(0..PROGRESS_INPUTS));
        for color in COLORS {
            let at = |piece| progress_index(SemanticAtom::board(piece, sq(12)), side, 40);
            assert_eq!(at(Piece::new(PieceKind::King, color)), None);
            for kind in [
                PieceKind::Pawn,
                PieceKind::Lance,
                PieceKind::Knight,
                PieceKind::Silver,
            ] {
                let promoted = Piece::promoted(kind, color).unwrap();
                assert_eq!(at(promoted), at(Piece::new(PieceKind::Gold, color)));
            }
        }
    }
    for atom in all_atoms() {
        assert_eq!(progress_index(atom, Color::White, KING_NONE), None);
    }
}

#[test]
fn positions_no_game_reaches_are_refused() {
    let start = Position::startpos();
    assert_eq!(position_atoms(&start).unwrap().len(), BASE_MAX_ACTIVE);
    let board = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL";
    let extra = parse_sfen(&format!("{board} b P 1")).unwrap();
    assert!(position_atoms(&extra).is_err());
    let full = "+P+P+P+P+P+P+P+P+P/".repeat(8) + "4K4";
    assert!(position_atoms(&parse_sfen(&format!("{full} b 18p 1")).unwrap()).is_err());

    assert!(SemanticAtom::hand(Color::Black, PieceKind::Rook, 2).is_none());
    assert!(SemanticAtom::hand(Color::Black, PieceKind::King, 0).is_none());
}

/// The atoms of `pos` after `delta`, sorted by Black's rows.
fn after(pos: &Position, delta: &BaseFeatureDelta) -> Vec<usize> {
    let mut rows = base_rows(pos, Color::Black);
    for &[old, new] in delta.transitions() {
        let old = base_index(old, Color::Black);
        let at = rows.iter().position(|&r| r == old).expect("an active atom");
        rows[at] = base_index(new, Color::Black);
    }
    rows.sort_unstable();
    rows
}

/// Every legal move of positions with promotions, promoted captures and full hands: the
/// delta read before the move turns the one atom list into the other.
#[test]
fn deltas_are_the_difference_of_the_two_positions() {
    let (mut captures, mut drops, mut promotions, mut kings) = (0, 0, 0, 0);
    for sfen in [
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 3",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        "4k4/3+p+s4/3+RK4/3+b1+l3/9/9/9/9/9 b 2R2G4N17P 1",
        "8k/1P7/2+B6/3+r1p3/4P4/9/9/9/K8 w 2Pn2g 1",
    ] {
        let pos = parse_sfen(sfen).unwrap();
        let mut moves: Vec<Move> = Vec::new();
        pos.generate_legal_all(&mut moves);
        assert!(!moves.is_empty(), "{sfen}");
        for mv in moves {
            let delta = move_delta(&pos, mv);
            let mut next = pos.clone();
            let undo = next.do_move(mv);
            let captured = undo.captured().is_some();
            assert!(delta.is_incremental());
            assert_eq!(delta.transitions().len(), 1 + usize::from(captured));
            assert_eq!(after(&pos, &delta), base_rows(&next, Color::Black));
            captures += usize::from(captured);
            drops += usize::from(mv.is_drop());
            promotions += usize::from(mv.is_promote());
            kings += usize::from(mv.moved_piece_after().kind == PieceKind::King);
        }
    }
    let seen = [captures, drops, promotions, kings];
    assert!(
        captures > 5 && drops > 100 && promotions > 3 && kings > 8,
        "{seen:?}"
    );
}

/// Three rooks on one side: the hand has no slot for the third, and says so.
#[test]
fn a_capture_without_a_slot_is_not_incremental() {
    let pos = parse_sfen("4k4/9/9/9/4r4/4P4/9/9/4K4 b 2R 1").unwrap();
    let take = parse_usi_move("5f5e", &pos).unwrap();
    assert!(!move_delta(&pos, take).is_incremental());
    let quiet = parse_usi_move("5i5h", &pos).unwrap();
    assert!(move_delta(&pos, quiet).is_incremental());
    assert!(BaseFeatureDelta::EMPTY.is_incremental());
    assert!(BaseFeatureDelta::EMPTY.transitions().is_empty());
}
