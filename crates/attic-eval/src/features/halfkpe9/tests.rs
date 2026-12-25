//! The features against a literal transcription of the reference: `append_active_indices` of
//! `half_kpe9.cpp` with `effect_piece_helpers.h`, over a list of 38 BonaPieces, and
//! `calc_effect` of `long_effect.cpp` as a walk over the board. It shares BonaPiece's plane
//! constants with the code under test and nothing else.

use attic_state::parse_sfen;

use super::super::tests::{DROP_HEAVY, STARTPOS, sorted};
use super::*;

const POSITIONS: [&str; 9] = [
    STARTPOS,
    DROP_HEAVY,
    // Promoted sliders of both sides, rays and one-step moves alike.
    "4k4/2pP5/9/3+r5/9/6+b2/9/1R1+B5/4K4 b 2G2S2N2L8Pgsnl 1",
    "l4S2l/4g1gs1/5p1p1/pr2N1pkp/4Gn3/PP3PPPP/2GPP4/1K7/L3r+s2L w BS2N5Pb 1",
    // Promoted minors.
    "4k4/1+P+L+N+S4/9/4+p+l+n+s1/9/9/9/9/4K4 b RB4G2S2N2L16Prb 1",
    // Kings next to pieces they alone attack or defend, and in the corners.
    "k1P6/1p7/9/9/9/9/9/7P1/6p1K b - 1",
    "3pkp3/3P1P3/9/9/9/9/3p1p3/3PKP3/9 w - 1",
    // Batteries: the piece in front hides the ones behind.
    "4k4/4l4/4r4/4p4/9/4P4/4R4/4L4/4K4 b - 1",
    "8k/9/9/9/9/9/9/9/K8 w 2R2B4G4S4N4L18P 1",
];

/// `(file, rank)` steps of an unpromoted Black piece, and whether it slides.
fn steps(piece: Piece) -> Vec<((i8, i8), bool)> {
    let gold = vec![(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)];
    let (diagonal, straight) = (
        [(-1, -1), (1, -1), (-1, 1), (1, 1)],
        [(0, -1), (0, 1), (-1, 0), (1, 0)],
    );
    let once = |steps: Vec<(i8, i8)>| steps.into_iter().map(|s| (s, false)).collect();
    let both = |slides: [(i8, i8); 4], steps: &[(i8, i8)]| {
        let slides = slides.into_iter().map(|s| (s, true));
        slides.chain(steps.iter().map(|&s| (s, false))).collect()
    };
    match (piece.kind, piece.promoted) {
        (PieceKind::King, _) => once([diagonal, straight].concat()),
        (PieceKind::Bishop, false) => both(diagonal, &[]),
        (PieceKind::Bishop, true) => both(diagonal, &straight),
        (PieceKind::Rook, false) => both(straight, &[]),
        (PieceKind::Rook, true) => both(straight, &diagonal),
        (PieceKind::Gold, _) | (_, true) => once(gold),
        (PieceKind::Pawn, _) => once(vec![(0, -1)]),
        (PieceKind::Lance, _) => vec![((0, -1), true)],
        (PieceKind::Knight, _) => once(vec![(-1, -2), (1, -2)]),
        (PieceKind::Silver, _) => once([&diagonal[..], &[(0, -1)]].concat()),
    }
}

/// `board_effect[color].e[sq]`, uncapped.
fn board_effect(pos: &Position) -> [[u32; SQ_NB]; Color::COUNT] {
    let mut effect = [[0; SQ_NB]; Color::COUNT];
    for from in (0..SQ_NB as u8).filter_map(Square::from_index) {
        let Some(piece) = pos.board().get(from) else {
            continue;
        };
        let forward = if piece.color == Color::Black { 1 } else { -1 };
        for ((df, dr), slides) in steps(piece) {
            let (mut file, mut rank) = (from.file() as i8, from.rank() as i8);
            loop {
                (file, rank) = (file + df, rank + dr * forward);
                if !(0..9).contains(&file) || !(0..9).contains(&rank) {
                    break;
                }
                let to = Square::new(file as u8, rank as u8).unwrap();
                effect[piece.color.index()][to.index() as usize] += 1;
                if !slides || pos.board().get(to).is_some() {
                    break;
                }
            }
        }
    }
    effect
}

/// `append_active_indices`, in piece-list order.
fn reference_indices(pos: &Position, perspective: Color) -> Vec<FeatureIndex> {
    // `pieces[0..PIECE_NUMBER_KING]`: `BONA_PIECE_ZERO` where nothing is.
    let mut pieces = [0usize; 38];
    let mut number = 0;
    let mut push = |bona_piece| {
        pieces[number] = bona_piece;
        number += 1;
    };
    let mut king = None;
    for sq in (0..SQ_NB as u8).filter_map(Square::from_index) {
        let Some(piece) = pos.board().get(sq) else {
            continue;
        };
        let seen = match perspective {
            Color::Black => sq.index() as usize,
            Color::White => 80 - sq.index() as usize,
        };
        if piece.kind != PieceKind::King {
            let friend = piece.color == perspective;
            push(board_plane(piece.kind, piece.promoted, friend) + seen);
        } else if piece.color == perspective {
            king = Some(seen);
        }
    }
    for color in [Color::Black, Color::White] {
        for kind in HAND_KINDS {
            for held in 1..=pos.hand(color).count(kind) {
                push(hand_plane(kind, color == perspective) + held as usize);
            }
        }
    }
    let sq_k = king.expect("a king");
    let effect = board_effect(pos);
    let mut indices = Vec::new();
    for p in pieces {
        // GetSquareFromBonaPiece, then GetEffectCount.
        let count = |color: Color| {
            if p < 90 {
                return 0;
            }
            let mut sq_p = (p - 90) % 81;
            if perspective == Color::White {
                sq_p = 80 - sq_p;
            }
            effect[color.index()][sq_p].min(2) as usize
        };
        let (effect1, effect2) = (count(perspective), count(perspective.flip()));
        indices.push((1548 * sq_k + p + 1548 * 81 * (effect1 * 3 + effect2)) as FeatureIndex);
    }
    indices
}

fn check(pos: &Position, what: &str) {
    let effect = board_effect(pos);
    let counts = AttackCounts::of(pos);
    for color in [Color::Black, Color::White] {
        for sq in (0..SQ_NB as u8).filter_map(Square::from_index) {
            let want = effect[color.index()][sq.index() as usize].min(2) as usize;
            assert_eq!(
                counts.capped(color, sq),
                want,
                "{what}: {color:?} on {sq:?}"
            );
        }
        let want = sorted(&reference_indices(pos, color));
        assert_eq!(
            sorted(&active_features(pos, color)),
            want,
            "{what}: {color:?}"
        );
        let mut set = FeatureSet::new();
        set.fill_from_counts(pos, color, &counts);
        assert_eq!(set.to_indices(), want, "{what}: {color:?} set");
    }
}

#[test]
fn features_match_the_reference_on_chosen_positions() {
    for sfen in POSITIONS {
        check(&parse_sfen(sfen).unwrap(), sfen);
    }
}

#[test]
fn features_match_the_reference_over_random_games() {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut seen = [false; BLOCKS];
    for game in 0..40 {
        let mut pos = parse_sfen(STARTPOS).unwrap();
        for ply in 0..60 {
            check(&pos, &format!("game {game} ply {ply}"));
            for index in active_features(&pos, Color::White) {
                seen[index as usize / BLOCK_FEATURES] = true;
            }
            let mut moves = Vec::new();
            pos.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            pos.do_move(moves[(seed % moves.len() as u64) as usize]);
        }
    }
    assert_eq!(seen, [true; BLOCKS], "some pair of counts never came up");
}

/// A few pawns of the start position, counted by hand from Black's side.
#[test]
fn startpos_blocks_are_as_counted_by_hand() {
    let pos = parse_sfen(STARTPOS).unwrap();
    let block = |file: u8, rank: u8| {
        let sq = Square::new(file - 1, rank - 1).unwrap();
        AttackCounts::of(&pos).block(Color::Black, sq)
    };
    assert_eq!(block(9, 7), 6, "9g: the lance and the bishop");
    assert_eq!(block(2, 7), 3, "2g: the rook");
    assert_eq!(block(7, 7), 6, "7g: the bishop and the knight");
    assert_eq!(block(5, 7), 0, "5g: nobody");
    assert_eq!(block(2, 3), 0, "2c: nobody");
    assert_eq!(block(8, 3), 1, "8c: White's rook");
    assert_eq!(block(1, 3), 2, "1c: White's lance, knight and bishop");
}
