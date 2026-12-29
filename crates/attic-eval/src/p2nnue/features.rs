//! `HalfKA_hm(Friend)`: the feature space of p2shogi's main network and of its
//! opening network, in YaneuraOu's `BonaPiece` numbering.
//!
//! A feature is `king_bucket * 1629 + packed`, where
//!
//! * `king_bucket` is the perspective's own king, seen from that perspective (the
//!   board turned half a revolution for White) and folded onto files 1 to 5:
//!   `min(file, 8 - file) * 9 + rank`, 45 buckets;
//! * `packed` is the piece's `BonaPiece` from the perspective, with its square
//!   mirrored left to right when the own king stands on files 6 to 9, and the
//!   enemy king folded onto the friendly king's plane (`Friend`), so both kings
//!   share the 81 rows from 1548.
//!
//! Hand pieces are numbered `base + k` for the `k`-th piece of a kind (from 1), as
//! YaneuraOu's `EvalList` numbers them, and are never mirrored.
//!
//! Ported from `p2nnue.cpp` (`king_bucket`, `is_hm_mirror`, `pack_bonapiece`) and
//! YaneuraOu's `evaluate.h` (`BonaPiece`).

use attic_state::{Color, Piece, PieceKind, Position, Square};

/// Rows in one king bucket: 1548 piece rows and 81 king rows.
pub(super) const PIECE_INPUTS: usize = 1629;
/// King buckets.
pub(super) const KING_BUCKETS: usize = 45;
/// Rows of the main network's feature transformer.
pub(super) const HALFKA_ROWS: usize = KING_BUCKETS * PIECE_INPUTS;
/// `fe_end`: the first king `BonaPiece`.
pub(super) const FE_OLD_END: usize = 1548;

/// The hand planes as `(friend, enemy)` bases of the 1-based count, in
/// `PieceKind` order (pawn, lance, knight, silver, gold, bishop, rook).
const HAND_BASE: [(u16, u16); 7] = [
    (0, 19),
    (38, 43),
    (48, 53),
    (58, 63),
    (68, 73),
    (78, 81),
    (84, 87),
];

/// The board planes as `(friend, enemy)` bases, by `PieceKind` index and promotion.
/// The four small promotions move as gold and share its plane.
const BOARD_BASE: [[(u16, u16); 2]; 7] = [
    [(90, 171), (738, 819)],
    [(252, 333), (738, 819)],
    [(414, 495), (738, 819)],
    [(576, 657), (738, 819)],
    [(738, 819), (738, 819)],
    [(900, 981), (1062, 1143)],
    [(1224, 1305), (1386, 1467)],
];

/// The friendly king's plane; the enemy king's (`e_king`) sits 81 above it.
const F_KING: u16 = 1548;
const E_KING: u16 = 1629;

/// The raw kinds that can be held, in `PieceKind` order.
pub(super) const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

/// `sq` as `persp` sees it: unchanged for Black, turned half a revolution for White.
#[inline(always)]
pub(super) fn orient(sq: usize, persp: Color) -> usize {
    match persp {
        Color::Black => sq,
        Color::White => 80 - sq,
    }
}

const MIRROR_FILE_LUT: [u8; 81] = {
    let mut t = [0u8; 81];
    let mut sq = 0;
    while sq < 81 {
        t[sq] = ((8 - sq / 9) * 9 + sq % 9) as u8;
        sq += 1;
    }
    t
};

const KING_FRAME_LUT: [(u8, bool); 81] = {
    let mut t = [(0u8, false); 81];
    let mut sq = 0;
    while sq < 81 {
        let file = sq / 9;
        let rank = sq % 9;
        let mirror = file >= 5;
        let file_m = if mirror { 8 - file } else { file };
        t[sq] = ((file_m * 9 + rank) as u8, mirror);
        sq += 1;
    }
    t
};

/// File `f` to `8 - f`, rank unchanged.
#[inline(always)]
pub(super) fn mirror_file(sq: usize) -> usize {
    MIRROR_FILE_LUT[sq] as usize
}

/// The king bucket and the mirror flag of `persp`'s frame.
#[inline(always)]
pub(super) fn king_frame(king: Square, persp: Color) -> (usize, bool) {
    let (kb, mirror) = KING_FRAME_LUT[orient(king.index() as usize, persp)];
    (kb as usize, mirror)
}

/// The `BonaPiece` of a board piece from `persp`'s point of view, unmirrored.
#[inline(always)]
pub(super) fn board_bona(piece: Piece, sq: usize, persp: Color) -> u16 {
    let sqp = orient(sq, persp) as u16;
    let friend = piece.color == persp;
    if piece.kind == PieceKind::King {
        return if friend { F_KING } else { E_KING } + sqp;
    }
    let (f, e) = BOARD_BASE[piece.kind.index()][piece.promoted as usize];
    if friend { f + sqp } else { e + sqp }
}

/// The `BonaPiece` of the `k`-th (from 1) held piece of `kind` owned by `owner`,
/// from `persp`'s point of view.
#[inline(always)]
pub(super) fn hand_bona(kind: PieceKind, owner: Color, k: u8, persp: Color) -> u16 {
    let (f, e) = HAND_BASE[kind.index()];
    (if owner == persp { f } else { e }) + u16::from(k)
}

/// The packed row of a board piece within a king bucket: mirrored when the frame
/// is, kings folded onto one plane.
#[inline(always)]
pub(super) fn board_packed(piece: Piece, sq: usize, persp: Color, mirror: bool) -> usize {
    let mut sqp = orient(sq, persp);
    if mirror {
        sqp = mirror_file(sqp);
    }
    if piece.kind == PieceKind::King {
        return F_KING as usize + sqp;
    }
    let (f, e) = BOARD_BASE[piece.kind.index()][piece.promoted as usize];
    (if piece.color == persp { f } else { e }) as usize + sqp
}

/// Call `emit(packed)` for every piece of `pos` (board then hands), as seen from
/// `persp` in the frame given by `mirror`.
#[inline]
pub(super) fn for_each_packed(
    pos: &Position,
    persp: Color,
    mirror: bool,
    mut emit: impl FnMut(usize),
) {
    let board = pos.board();
    for sq in board.occupied().squares() {
        let i = sq.index() as usize;
        let piece = board.get(sq).expect("occupied square holds a piece");
        emit(board_packed(piece, i, persp, mirror));
    }
    for owner in [Color::Black, Color::White] {
        let hand = pos.hand(owner);
        for kind in HAND_KINDS {
            for k in 1..=hand.count(kind) {
                emit(hand_bona(kind, owner, k, persp) as usize);
            }
        }
    }
}

/// The king of `color`. Every position the evaluator sees has both.
#[inline(always)]
pub(super) fn king(pos: &Position, color: Color) -> Square {
    pos.king_square(color)
        .unwrap_or_else(|| panic!("position has no {color:?} king"))
}
