//! `evaluate_position` of `evaluate_nagisa_v5.cpp`, step for step.
//!
//! Everything is rebuilt from the position on every call, as the reference does (this is
//! the oracle the incremental accumulator of [`super::incremental`] is checked against): the
//! two `HalfKA_hm2` accumulators (`u16` sums, read back as `i16`), the progress sum over
//! the king-piece table (an `f32` sum whose order is the reference's, so it is kept),
//! the auxiliary rows of every attack between two non-king pieces, the progress bucket
//! and the bucket's dense network.

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
    lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
};
use attic_state::{Bitboard, Color, Piece, PieceKind, Position, Square};

use super::model::{AUX_ROWS, Dense, Model, PIECE_DIMS, SQ_NB, WIDTH};

/// `kThresholds`: the progress bucket is how many of these the sum reaches.
/// Spelled as the reference spells them; each rounds to the same `f32` there.
#[allow(clippy::excessive_precision)]
const THRESHOLDS: [f32; 7] = [
    -1.945_910_096,
    -1.098_612_309,
    -0.510_825_574,
    0.0,
    0.510_825_574,
    1.098_612_309,
    1.945_910_096,
];

/// `PIECE_NUMBER_KING`: the non-king piece slots the reference's list has room for.
const NON_KING_CAPACITY: usize = 38;

// BonaPiece numbering (`evaluate.h`, without `DISTINGUISH_GOLDS`).
const FE_HAND_END: usize = 90;
const F_KING: usize = 1_548;
const E_KING: usize = F_KING + SQ_NB;

/// `kpp_board_index` by YaneuraOu piece code: `(fb, fw)`, the plane of the piece seen
/// from Black and from White. Promoted minors fold onto gold.
const BOARD_INDEX: [(u16, u16); 32] = {
    const P: [(u16, u16); 15] = [
        (0, 0),       // NO_PIECE
        (90, 171),    // pawn
        (252, 333),   // lance
        (414, 495),   // knight
        (576, 657),   // silver
        (900, 981),   // bishop
        (1224, 1305), // rook
        (738, 819),   // gold
        (1548, 1629), // king
        (738, 819),   // promoted pawn
        (738, 819),   // promoted lance
        (738, 819),   // promoted knight
        (738, 819),   // promoted silver
        (1062, 1143), // horse
        (1386, 1467), // dragon
    ];
    let mut table = [(0u16, 0u16); 32];
    let mut i = 0;
    while i < 15 {
        table[i] = P[i];
        table[16 + i] = (P[i].1, P[i].0);
        i += 1;
    }
    table
};

/// `kpp_hand_index[BLACK]` in YaneuraOu's `PieceType` order (pawn, lance, knight,
/// silver, bishop, rook, gold), with the kind Attic's hand counts it by. A held piece's
/// BonaPiece is the base plus how many of it came before; White swaps the pair.
const HAND_INDEX: [(PieceKind, u16, u16); 7] = [
    (PieceKind::Pawn, 1, 20),
    (PieceKind::Lance, 39, 44),
    (PieceKind::Knight, 49, 54),
    (PieceKind::Silver, 59, 64),
    (PieceKind::Bishop, 79, 82),
    (PieceKind::Rook, 85, 88),
    (PieceKind::Gold, 69, 74),
];

/// YaneuraOu's `Piece` value: `B_PAWN = 1 .. B_DRAGON = 14`, `+16` for White.
#[inline]
pub(super) fn piece_code(piece: Piece) -> usize {
    let base = match piece.kind {
        PieceKind::Pawn => 1,
        PieceKind::Lance => 2,
        PieceKind::Knight => 3,
        PieceKind::Silver => 4,
        PieceKind::Bishop => 5,
        PieceKind::Rook => 6,
        PieceKind::Gold => 7,
        PieceKind::King => 8,
    };
    let promoted = if piece.promoted && piece.kind.can_promote() {
        8
    } else {
        0
    };
    base + promoted + if piece.color == Color::White { 16 } else { 0 }
}

/// `Inv`: the square rotated 180 degrees.
#[inline]
pub(super) fn inv(sq: usize) -> usize {
    SQ_NB - 1 - sq
}

/// `Mir`: the square mirrored left to right.
#[inline]
fn mir(sq: usize) -> usize {
    (8 - sq / 9) * 9 + sq % 9
}

/// `primary_index`: the transformer row of `piece` for a perspective whose king is on
/// `king`. A king on files 6 to 9 (`>= SQ_61`) mirrors itself and every board plane;
/// the two king planes then collapse into one.
#[inline]
pub(super) fn primary_index(king: usize, piece: usize) -> usize {
    let (mut k, mut p) = (king, piece);
    if king >= 45 {
        k = mir(king);
        if p >= FE_HAND_END {
            let family = (p - FE_HAND_END) / SQ_NB;
            let square = (p - FE_HAND_END) % SQ_NB;
            p = FE_HAND_END + family * SQ_NB + mir(square);
        }
    }
    if p >= E_KING {
        p -= SQ_NB;
    }
    k * E_KING + p
}

/// What `piece` on `sq` attacks with `occ` on the board (`Attacks::attacks_bb`).
#[inline]
pub(super) fn attacks_of(piece: Piece, sq: Square, occ: Bitboard) -> Bitboard {
    let c = piece.color;
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => pawn_attacks(c, sq),
        (PieceKind::Lance, false) => lance_attacks(c, sq, occ),
        (PieceKind::Knight, false) => knight_attacks(c, sq),
        (PieceKind::Silver, false) => silver_attacks(c, sq),
        (PieceKind::Bishop, false) => bishop_attacks(sq, occ),
        (PieceKind::Rook, false) => rook_attacks(sq, occ),
        (PieceKind::Bishop, true) => horse_attacks(sq, occ),
        (PieceKind::Rook, true) => dragon_attacks(sq, occ),
        (PieceKind::King, _) => king_attacks(c, sq),
        _ => gold_attacks(c, sq),
    }
}

#[inline(always)]
fn add_primary(acc: &mut [i16; WIDTH], row: &[i16]) {
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(w);
    }
}

#[inline(always)]
fn add_aux(acc: &mut [i16; WIDTH], row: &[i8]) {
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(i16::from(w));
    }
}

/// The piece list the reference's shim rebuilds: board pieces by square, then the
/// hands (Black, then White), then the two kings. `None` where the reference returns
/// `VALUE_ZERO` (more than 38 non-king pieces).
pub(super) fn piece_list(pos: &Position) -> Option<([u16; 40], [u16; 40], usize, usize)> {
    let (mut black, mut white) = ([0u16; 40], [0u16; 40]);
    let mut n = 0;
    let board = pos.board();
    for sq in 0..SQ_NB {
        let square = Square::from_index(sq as u8).expect("square < 81");
        let Some(piece) = board.get(square) else {
            continue;
        };
        if piece.kind == PieceKind::King {
            continue;
        }
        if n >= NON_KING_CAPACITY {
            return None;
        }
        let (fb, fw) = BOARD_INDEX[piece_code(piece)];
        black[n] = fb + sq as u16;
        white[n] = fw + inv(sq) as u16;
        n += 1;
    }
    for color in [Color::Black, Color::White] {
        for &(kind, f, e) in &HAND_INDEX {
            let count = usize::from(pos.hand(color).count(kind));
            if count > NON_KING_CAPACITY - n {
                return None;
            }
            let (fb, fw) = if color == Color::Black {
                (f, e)
            } else {
                (e, f)
            };
            for i in 0..count as u16 {
                black[n] = fb + i;
                white[n] = fw + i;
                n += 1;
            }
        }
    }
    let non_king = n;
    for color in [Color::Black, Color::White] {
        let ks = pos.king_square(color)?.index() as usize;
        let (fb, fw) = BOARD_INDEX[piece_code(Piece::new(PieceKind::King, color))];
        black[n] = fb + ks as u16;
        white[n] = fw + inv(ks) as u16;
        n += 1;
    }
    Some((black, white, non_king, n))
}

/// The static evaluation from the side to move's point of view (`evaluate_position`).
pub(super) fn evaluate_position(model: &Model, pos: &Position) -> i32 {
    evaluate_parts(model, pos).map_or(0, |(_, score)| score)
}

/// The progress bucket and the score, or `None` where the reference returns
/// `VALUE_ZERO` early (a missing king, too many pieces, an auxiliary row out of range).
pub(super) fn evaluate_parts(model: &Model, pos: &Position) -> Option<(usize, i32)> {
    let black_king = pos.king_square(Color::Black)?.index() as usize;
    let white_king = pos.king_square(Color::White)?.index() as usize;
    let white_inverse = inv(white_king);
    let (black_pieces, white_pieces, non_king, count) = piece_list(pos)?;

    let mut bias = [0i16; WIDTH];
    bias.copy_from_slice(&model.bias);
    let mut accs = [bias, bias];
    let mut progress = 0.0f32;
    for i in 0..count {
        let (bp, wp) = (usize::from(black_pieces[i]), usize::from(white_pieces[i]));
        add_primary(
            &mut accs[0],
            model.primary_row(primary_index(black_king, bp)),
        );
        add_primary(
            &mut accs[1],
            model.primary_row(primary_index(white_inverse, wp)),
        );
        if i < non_king {
            progress += model.king_piece[black_king * PIECE_DIMS + bp];
            progress += model.king_piece[white_inverse * PIECE_DIMS + wp];
        }
    }

    let black_shift = if black_king > 44 { 16 } else { 0 };
    let white_shift = if white_king < 36 { 16 } else { 0 };
    let board = pos.board();
    let occupied = board.occupied();
    for origin in occupied.squares() {
        let attacker = board.get(origin).expect("occupied square");
        if attacker.kind == PieceKind::King {
            continue;
        }
        let attacker_code = piece_code(attacker);
        let class = model.attack_class[attacker_code] as usize;
        let rel_row = (class * SQ_NB + origin.index() as usize) * SQ_NB;
        for destination in (attacks_of(attacker, origin, occupied) & occupied).squares() {
            let target = board.get(destination).expect("occupied square");
            if target.kind == PieceKind::King {
                continue;
            }
            let relation = model.relations[rel_row + destination.index() as usize];
            let base = (attacker_code * 32 + piece_code(target)) * 2;
            let black =
                i64::from(model.bases[base]) + i64::from((relation >> black_shift) & 0xffff);
            let white =
                i64::from(model.bases[base + 1]) - i64::from((relation >> white_shift) & 0xffff);
            let range = 0..AUX_ROWS as i64;
            if !range.contains(&black) || !range.contains(&white) {
                return None;
            }
            add_aux(&mut accs[0], model.aux_row(black as usize));
            add_aux(&mut accs[1], model.aux_row(white as usize));
        }
    }

    Some(score(model, &accs, progress, pos.side_to_move()))
}

/// The head after the accumulators: the progress bucket, the clipped products of the
/// two perspectives' halves (`first`, the side to move, first) and the bucket's dense
/// network. Shared by the full evaluation above and [`super::incremental`].
pub(super) fn score(
    model: &Model,
    accs: &[[i16; WIDTH]; 2],
    progress: f32,
    first: Color,
) -> (usize, i32) {
    let bucket = THRESHOLDS.iter().filter(|&&t| progress >= t).count();
    let mut input = [0u8; WIDTH];
    for (perspective, color) in [first, first.flip()].into_iter().enumerate() {
        let acc = &accs[color.index()];
        for i in 0..WIDTH / 2 {
            let a = i32::from(acc[i]).clamp(0, 127);
            let b = i32::from(acc[i + WIDTH / 2]).clamp(0, 127);
            input[perspective * WIDTH / 2 + i] = ((a * b) >> 7) as u8;
        }
    }
    (bucket, neural_score(&model.networks[bucket], &input))
}

/// `dense`: 32 outputs, the weights in blocks of four inputs by 32 outputs.
fn dense(input: &[u8], biases: &[i32; 32], weights: &[i8]) -> [i32; 32] {
    let mut out = *biases;
    let (groups, _) = input.as_chunks::<4>();
    let (blocks, _) = weights.as_chunks::<128>();
    for (group, block) in groups.iter().zip(blocks) {
        let x = group.map(i32::from);
        for (o, w) in out.iter_mut().zip(block.as_chunks::<4>().0) {
            let dot = x[0] * i32::from(w[0])
                + x[1] * i32::from(w[1])
                + x[2] * i32::from(w[2])
                + x[3] * i32::from(w[3]);
            *o = o.wrapping_add(dot);
        }
    }
    out
}

/// `activate`: each output twice, squared (`x^2 >> 19`) and linear (`x / 64`), both
/// clipped to `[0, 127]` after the input is clipped to `[-8192, 8192]`.
pub(super) fn activate(input: &[i32; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &x) in input.iter().enumerate() {
        let c = x.clamp(-8192, 8192);
        out[i] = ((c * c) >> 19).min(127) as u8;
        out[32 + i] = (c / 64).clamp(0, 127) as u8;
    }
    out
}

/// `neural_score`: the bucket's network, a shortcut from the first layer's last two
/// outputs, divided by 28 and clipped to `±31753`.
pub(super) fn neural_score(net: &Dense, input: &[u8; WIDTH]) -> i32 {
    let first = dense(input, &net.b0, &net.w0);
    let first_active = activate(&first);
    let second = dense(&first_active, &net.b1, &net.w1);
    let second_active = activate(&second);
    let mut output = net.b2.wrapping_add(first[30]).wrapping_sub(first[31]);
    for i in 0..64 {
        output = output
            .wrapping_add(i32::from(first_active[i]) * i32::from(net.w2[i]))
            .wrapping_add(i32::from(second_active[i]) * i32::from(net.w2[64 + i]));
    }
    (output / 28).clamp(-31_753, 31_753)
}
