//! The two hand-crafted evaluations, Material (17) and Mobility (164).
//!
//! Both are a dot product over a feature vector counted off the board, and
//! both were fitted by Ridge against the corpus V4 trained on
//! (`crates/manaka-pack/src/bin/manaka-hce-fit.rs` in the parent repository).
//! The coefficients arrive as a generated source file rather than as something
//! read at startup, which is what the C++ engines do too: seventeen and a
//! hundred and sixty-four numbers are not worth a file format.
//!
//! ## Why this sits behind NNUE's names
//!
//! [`crate::manaka`] already established that the search binds to a handful of
//! names — `Accumulator`, `FinnyCache`, `MoveDelta`, `NnueNetwork`,
//! `evaluate_with` — and that an evaluator which is not NNUE can be compiled
//! in behind them. This is the third such evaluator and it borrows the same
//! seam, so `qsearch` needs no edit to run it.
//!
//! ## No accumulator
//!
//! One move changes the attack map over a wide part of the board — every
//! slider whose ray the mover crossed, and every drop square the mover freed
//! or filled — so there is no small delta to carry. [`Accumulator`] therefore
//! holds nothing, `derive_into_cached` copies nothing, and [`evaluate_with`]
//! recomputes the whole vector. That is a real cost and it is paid knowingly:
//! the first thing to establish is that the numbers match the C++ engines,
//! and the price of that is measurable with `bench` afterwards.
//!
//! ## Not divided by `FV_SCALE`
//!
//! NNUE and Manaka both produce a fixed-point quantity that `FV_SCALE` turns
//! into YaneuraOu's internal units. These weights were fitted **in** internal
//! units (`PawnValue = 90`), so the sum is already the value the search wants
//! and [`crate::fv_scale`] is deliberately not consulted here.
//!
//! ## What is not carried over
//!
//! `evaluate_material.cpp` also writes its learned values into `PieceValue` /
//! `CapturePieceValue` / `ProDiffPieceValue`, so that SEE and the futility
//! margins prune on the same ruler the evaluation uses. Attic's equivalents
//! are `attic-state`'s `see.rs` table and `qsearch.rs`'s `PAWN_VALUE`, both
//! `const`, and both already on the same 90-per-pawn scale. They keep
//! YaneuraOu's default piece values rather than the fitted ones; that is a
//! difference from the C++ side and it is left alone here on purpose, so that
//! the first comparison changes one thing.

use std::path::Path;
use std::sync::LazyLock;

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, file_mask, gold_attacks, horse_attacks, king_attacks,
    knight_attacks, lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
};
use attic_state::{Bitboard, Color, Move, Piece, PieceKind, Position, Square};

use crate::types::NnueError;

// The shape says which file, and `hce_fit_qsearched` says which fit of that
// shape. A modifier rather than two more shapes, because the arrays are the
// same length and the extraction is the same code -- only the numbers differ,
// and both fits have to stay in the tree at once for the two binaries to be
// buildable from one checkout.
#[cfg(all(feature = "hce_material_17", not(feature = "hce_fit_qsearched")))]
#[path = "hce_weights_material.rs"]
mod weights;
#[cfg(all(feature = "hce_material_17", feature = "hce_fit_qsearched"))]
#[path = "hce_weights_material_qs.rs"]
mod weights;
#[cfg(all(feature = "hce_mobility_107_57", not(feature = "hce_fit_qsearched")))]
#[path = "hce_weights_mobility.rs"]
mod weights;
#[cfg(all(feature = "hce_mobility_107_57", feature = "hce_fit_qsearched"))]
#[path = "hce_weights_mobility_qs.rs"]
mod weights;

/// Mobility: 107 board features then 57 hand features.
pub const NUM_MOBILITY: usize = 164;
const NUM_BOARD_FEATURES: usize = 107;

/// Material: 10 board slots (no king, the four gold-shaped promotions merged)
/// then 7 hand slots.
pub const NUM_MATERIAL: usize = 17;

/// How many coefficients the compiled-in shape has.
#[cfg(feature = "hce_material_17")]
pub const DIM: usize = NUM_MATERIAL;
#[cfg(feature = "hce_mobility_107_57")]
pub const DIM: usize = NUM_MOBILITY;

/// What `evaluate_mobility.cpp:54-56` clamps its sum to, in internal units.
/// Material has no such clamp, and neither does this.
#[cfg(feature = "hce_mobility_107_57")]
const MOBILITY_CLAMP: f64 = 3000.0;

// ---------------------------------------------------------------------------
// Piece numbering
// ---------------------------------------------------------------------------

/// The fourteen piece types as one index, in the order the fit used.
///
/// `attic-state` spells a piece as `(kind, promoted)` where YaneuraOu spells
/// it as one of fourteen values, and the index tables below are keyed by the
/// latter. Written as a match rather than as arithmetic so that a reader can
/// check it against `humanlike_eval.cpp` line by line.
fn pt_index(kind: PieceKind, promoted: bool) -> usize {
    match (kind, promoted) {
        (PieceKind::King, _) => 0,
        (PieceKind::Rook, false) => 1,
        (PieceKind::Bishop, false) => 2,
        (PieceKind::Gold, _) => 3,
        (PieceKind::Silver, false) => 4,
        (PieceKind::Knight, false) => 5,
        (PieceKind::Lance, false) => 6,
        (PieceKind::Pawn, false) => 7,
        (PieceKind::Rook, true) => 8,
        (PieceKind::Bishop, true) => 9,
        (PieceKind::Silver, true) => 10,
        (PieceKind::Knight, true) => 11,
        (PieceKind::Lance, true) => 12,
        (PieceKind::Pawn, true) => 13,
    }
}

const NUM_PIECE_TYPES: usize = 14;

/// Attacks of `piece` standing on `sq` under occupancy `occ`, own pieces not
/// excluded — `effects_from` does not exclude them either, so a piece
/// defending its own is counted.
fn attacks_from(piece: Piece, sq: Square, occ: Bitboard) -> Bitboard {
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => pawn_attacks(piece.color, sq),
        (PieceKind::Lance, false) => lance_attacks(piece.color, sq, occ),
        (PieceKind::Knight, false) => knight_attacks(piece.color, sq),
        (PieceKind::Silver, false) => silver_attacks(piece.color, sq),
        (PieceKind::Gold, _) => gold_attacks(piece.color, sq),
        // The four gold-shaped promotions move as gold, which is also why they
        // share gold's feature slots below.
        (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => {
            gold_attacks(piece.color, sq)
        },
        (PieceKind::Bishop, false) => bishop_attacks(sq, occ),
        (PieceKind::Rook, false) => rook_attacks(sq, occ),
        (PieceKind::Bishop, true) => horse_attacks(sq, occ),
        (PieceKind::Rook, true) => dragon_attacks(sq, occ),
        (PieceKind::King, _) => king_attacks(piece.color, sq),
    }
}

/// The seven hand kinds, in Material's and Mobility's shared 歩香桂銀金角飛
/// order.
const HAND_KINDS: [PieceKind; 7] = [
    PieceKind::Pawn,
    PieceKind::Lance,
    PieceKind::Knight,
    PieceKind::Silver,
    PieceKind::Gold,
    PieceKind::Bishop,
    PieceKind::Rook,
];

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------

/// Material's board slots. The king has none, and と金・成香・成桂・成銀 share
/// one (`mat_board_index` in `evaluate_material.cpp:37-52`).
#[inline(always)]
fn material_board_slot(kind: PieceKind, promoted: bool) -> Option<usize> {
    Some(match (kind, promoted) {
        (PieceKind::Pawn, false) => 0,
        (PieceKind::Lance, false) => 1,
        (PieceKind::Knight, false) => 2,
        (PieceKind::Silver, false) => 3,
        (PieceKind::Gold, _) => 4,
        (PieceKind::Bishop, false) => 5,
        (PieceKind::Rook, false) => 6,
        (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => 7,
        (PieceKind::Bishop, true) => 8,
        (PieceKind::Rook, true) => 9,
        (PieceKind::King, _) => return None,
    })
}

/// Integer material counts, exact and identical to [`extract_material`].
#[inline]
fn extract_material_i32(pos: &Position) -> [i32; NUM_MATERIAL] {
    let mut mat = [0i32; NUM_MATERIAL];
    let board = pos.board();
    for sq in board.occupied().squares() {
        let piece = board.get(sq).expect("occupied square holds a piece");
        if let Some(at) = material_board_slot(piece.kind, piece.promoted) {
            mat[at] += if piece.color == Color::Black { 1 } else { -1 };
        }
    }
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    for (slot, &kind) in HAND_KINDS.iter().enumerate() {
        mat[10 + slot] = i32::from(bh.count(kind)) - i32::from(wh.count(kind));
    }
    mat
}

/// Material's 17 counts, from Black's point of view whichever side is to move.
pub fn extract_material(pos: &Position) -> [f32; NUM_MATERIAL] {
    extract_material_i32(pos).map(|v| v as f32)
}

// ---------------------------------------------------------------------------
// Mobility
// ---------------------------------------------------------------------------

/// `df` is taken absolute and `dr` is signed, both within a board's reach.
const OFFSET_RANGE: usize = 17;
const OFFSET_BIAS: i32 = 8;

/// Precomputed mobility lookup tables for fast integer extraction.
///
/// * `board`: `(pt, |df|, dr) -> feature index` for board sliders (`Bishop`,
///   `Rook`, `Horse`, `Dragon`).
/// * `board_step`: for each `(color, step_class, sq)`, the exact `(feature_idx, count)`
///   pairs contributed by a step piece on `sq` (independent of occupancy).
/// * `board_lance_base`: base feature index for board lance (`d = 1..=8` are contiguous).
/// * `hand_step`: for each `(color, step_hand_kind)` in `[Pawn, Knight, Silver, Gold]`,
///   the legal-rank drop mask and per-direction `(feature_idx, valid_from_mask)` so the
///   entire 81-square hand drop loop collapses into 1..6 bitboard `popcount`s.
/// * `hand_lance_legal` / `hand_lance_base`: legal drop mask and base feature index
///   for hand lance (`d = 1..=8` are contiguous).
/// * `hand_bishop_at` / `hand_rook_at`: flat `81 x 81` feature index tables in Black's
///   frame (`[sq * 81 + target]` for Black, `[target * 81 + sq]` for White).
type BoardStepTable = [[[(u8, u8); 5]; 81]; 10];

struct IndexTables {
    board: Vec<i16>,
    board_step: Box<BoardStepTable>,
    board_step_len: Box<[[u8; 81]; 10]>,
    board_lance_base: usize,
    hand_step_legal: [[Bitboard; 4]; 2],
    hand_step_dirs: [[[(u8, Bitboard); 6]; 4]; 2],
    hand_step_len: [[usize; 4]; 2],
    hand_lance_legal: [Bitboard; 2],
    hand_lance_base: usize,
    hand_bishop_at: Box<[u8; 81 * 81]>,
    hand_rook_at: Box<[u8; 81 * 81]>,
}

fn slot(pt: usize, df: i32, dr: i32) -> usize {
    (pt * OFFSET_RANGE + (df.abs() + OFFSET_BIAS) as usize) * OFFSET_RANGE
        + (dr + OFFSET_BIAS) as usize
}

/// A pawn or lance may not sit on the last rank, a knight not on the last two.
///
/// Nothing else about the drop is checked, matching
/// `humanlike_eval.cpp:229-236`: no drop-pawn-mate test, and no legality of
/// the resulting position.
#[inline]
fn drop_legal_rank(color: Color, kind: PieceKind, rank: i32) -> bool {
    let rel = match color {
        Color::Black => rank,
        Color::White => 8 - rank,
    };
    match kind {
        PieceKind::Pawn | PieceKind::Lance => rel != 0,
        PieceKind::Knight => rel != 0 && rel != 1,
        _ => true,
    }
}

/// Builds the tables in shielune's registration order
/// (`humanlike_eval.cpp:82-194`).
///
/// The order **is** the layout: a fit against a different order produces
/// weights that are wrong in a way no number in the output would show. So it
/// is written out in the same sequence as the C++ rather than derived from the
/// attack patterns, which would renumber silently if the two ever disagreed
/// about one of them.
fn index_tables() -> IndexTables {
    let mut board = vec![-1i16; NUM_PIECE_TYPES * OFFSET_RANGE * OFFSET_RANGE];
    let mut hand = vec![-1i16; NUM_PIECE_TYPES * OFFSET_RANGE * OFFSET_RANGE];
    let mut idx: i16 = 0;

    let pawn = pt_index(PieceKind::Pawn, false);
    let lance = pt_index(PieceKind::Lance, false);
    let knight = pt_index(PieceKind::Knight, false);
    let silver = pt_index(PieceKind::Silver, false);
    let gold = pt_index(PieceKind::Gold, false);
    let king = pt_index(PieceKind::King, false);
    let bishop = pt_index(PieceKind::Bishop, false);
    let rook = pt_index(PieceKind::Rook, false);
    let horse = pt_index(PieceKind::Bishop, true);
    let dragon = pt_index(PieceKind::Rook, true);

    {
        let mut add = |pt: usize, df: i32, dr: i32| {
            let at = slot(pt, df, dr);
            if board[at] < 0 {
                board[at] = idx;
                idx += 1;
            }
        };

        add(pawn, 0, -1);
        for d in 1..=8 {
            add(lance, 0, -d);
        }
        add(knight, 1, -2);
        add(silver, 0, -1);
        add(silver, 1, -1);
        add(silver, 1, 1);
        for (df, dr) in [(0, -1), (1, -1), (1, 0), (0, 1)] {
            add(gold, df, dr);
        }
        add(king, 0, -1);
        add(king, 1, -1);
        add(king, 1, 0);
        add(king, 1, 1);
        add(king, 0, 1);
        for d in 1..=8 {
            add(bishop, d, -d);
            add(bishop, d, d);
        }
        for d in 1..=8 {
            add(rook, 0, -d);
            add(rook, 0, d);
            add(rook, d, 0);
        }
        for d in 1..=8 {
            add(horse, d, -d);
            add(horse, d, d);
        }
        add(horse, 0, -1);
        add(horse, 0, 1);
        add(horse, 1, 0);
        for d in 1..=8 {
            add(dragon, 0, -d);
            add(dragon, 0, d);
            add(dragon, d, 0);
        }
        add(dragon, 1, -1);
        add(dragon, 1, 1);
    }
    assert_eq!(idx as usize, NUM_BOARD_FEATURES, "board feature count");

    // と金・成香・成桂・成銀 have no slots of their own; they share gold's four
    // (`alias_to` in `humanlike_eval.cpp:102-105`). Gold's row holds exactly
    // those four entries, so copying the row is the aliasing.
    for kind in [
        PieceKind::Pawn,
        PieceKind::Lance,
        PieceKind::Knight,
        PieceKind::Silver,
    ] {
        let to = pt_index(kind, true);
        for k in 0..OFFSET_RANGE * OFFSET_RANGE {
            board[to * OFFSET_RANGE * OFFSET_RANGE + k] =
                board[gold * OFFSET_RANGE * OFFSET_RANGE + k];
        }
    }

    {
        let mut add = |pt: usize, df: i32, dr: i32| {
            let at = slot(pt, df, dr);
            if hand[at] < 0 {
                hand[at] = idx;
                idx += 1;
            }
        };

        add(pawn, 0, -1);
        for d in 1..=8 {
            add(lance, 0, -d);
        }
        add(knight, 1, -2);
        add(silver, 0, -1);
        add(silver, 1, -1);
        add(silver, 1, 1);
        for (df, dr) in [(0, -1), (1, -1), (1, 0), (0, 1)] {
            add(gold, df, dr);
        }
        for d in 1..=8 {
            add(bishop, d, -d);
            add(bishop, d, d);
        }
        for d in 1..=8 {
            add(rook, 0, -d);
            add(rook, 0, d);
            add(rook, d, 0);
        }
    }
    assert_eq!(idx as usize, NUM_MOBILITY, "total feature count");

    let board_lance_base = board[slot(lance, 0, -1)] as usize;
    let hand_lance_base = hand[slot(lance, 0, -1)] as usize;
    for d in 1..=8 {
        assert_eq!(
            board[slot(lance, 0, -d)] as usize,
            board_lance_base + (d - 1) as usize
        );
        assert_eq!(
            hand[slot(lance, 0, -d)] as usize,
            hand_lance_base + (d - 1) as usize
        );
    }

    // Precompute board step-piece contributions per (color, step_class, sq).
    let step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
        PieceKind::King,
    ];
    let mut board_step = Box::new([[[(0u8, 0u8); 5]; 81]; 10]);
    let mut board_step_len = Box::new([[0u8; 81]; 10]);
    for color in [Color::Black, Color::White] {
        for (si, &kind) in step_kinds.iter().enumerate() {
            let row_idx = color.index() * 5 + si;
            let piece = Piece::new(kind, color);
            let pt = pt_index(kind, false);
            for sq_i in 0..81u8 {
                let sq = Square::from_index(sq_i).expect("valid square");
                let (sf, sr) = (i32::from(sq.file()), i32::from(sq.rank()));
                let mut entries = [(0u8, 0u8); 5];
                let mut len = 0usize;
                for target in attacks_from(piece, sq, Bitboard::EMPTY).squares() {
                    let df = i32::from(target.file()) - sf;
                    let mut dr = i32::from(target.rank()) - sr;
                    if color == Color::White {
                        dr = -dr;
                    }
                    let at = board[slot(pt, df, dr)];
                    if at >= 0 {
                        let at_u8 = at as u8;
                        if let Some(slot_e) = entries[..len].iter_mut().find(|e| e.0 == at_u8) {
                            slot_e.1 += 1;
                        } else {
                            entries[len] = (at_u8, 1);
                            len += 1;
                        }
                    }
                }
                board_step[row_idx][sq_i as usize] = entries;
                board_step_len[row_idx][sq_i as usize] = len as u8;
            }
        }
    }

    // Precompute hand step-piece legal masks and per-direction valid_from masks.
    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hand_step_offsets: [&[(i32, i32)]; 4] = [
        &[(0, -1)],
        &[(-1, -2), (1, -2)],
        &[(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)],
        &[(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)],
    ];
    let mut hand_step_legal = [[Bitboard::EMPTY; 4]; 2];
    let mut hand_step_dirs = [[[(0u8, Bitboard::EMPTY); 6]; 4]; 2];
    let mut hand_step_len = [[0usize; 4]; 2];
    let mut hand_lance_legal = [Bitboard::EMPTY; 2];

    for color in [Color::Black, Color::White] {
        let ci = color.index();
        for sq_i in 0..81u8 {
            let sq = Square::from_index(sq_i).expect("valid square");
            if drop_legal_rank(color, PieceKind::Lance, i32::from(sq.rank())) {
                hand_lance_legal[ci].set(sq);
            }
        }
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let pt = pt_index(kind, false);
            for sq_i in 0..81u8 {
                let sq = Square::from_index(sq_i).expect("valid square");
                if drop_legal_rank(color, kind, i32::from(sq.rank())) {
                    hand_step_legal[ci][ki].set(sq);
                }
            }
            let offs = hand_step_offsets[ki];
            hand_step_len[ci][ki] = offs.len();
            for (di, &(df, dr_rel)) in offs.iter().enumerate() {
                let at = hand[slot(pt, df, dr_rel)];
                assert!(at >= 0, "hand step offset must map to valid feature");
                let dr = if color == Color::Black {
                    dr_rel
                } else {
                    -dr_rel
                };
                let mut valid_from = Bitboard::EMPTY;
                for sq_i in 0..81u8 {
                    let sq = Square::from_index(sq_i).expect("valid square");
                    let tf = i32::from(sq.file()) + df;
                    let tr = i32::from(sq.rank()) + dr;
                    if (0..9).contains(&tf) && (0..9).contains(&tr) {
                        valid_from.set(sq);
                    }
                }
                hand_step_dirs[ci][ki][di] = (at as u8, valid_from);
            }
        }
    }

    // Flat 81x81 lookup tables for hand bishop and rook in Black's orientation.
    let mut hand_bishop_at = Box::new([0u8; 81 * 81]);
    let mut hand_rook_at = Box::new([0u8; 81 * 81]);
    for sq_i in 0..81u8 {
        let sq = Square::from_index(sq_i).expect("valid square");
        let (sf, sr) = (i32::from(sq.file()), i32::from(sq.rank()));
        for t_i in 0..81u8 {
            let t = Square::from_index(t_i).expect("valid square");
            let df = i32::from(t.file()) - sf;
            let dr = i32::from(t.rank()) - sr;
            let ab = hand[slot(bishop, df, dr)];
            if ab >= 0 {
                hand_bishop_at[sq_i as usize * 81 + t_i as usize] = ab as u8;
            }
            let ar = hand[slot(rook, df, dr)];
            if ar >= 0 {
                hand_rook_at[sq_i as usize * 81 + t_i as usize] = ar as u8;
            }
        }
    }

    IndexTables {
        board,
        board_step,
        board_step_len,
        board_lance_base,
        hand_step_legal,
        hand_step_dirs,
        hand_step_len,
        hand_lance_legal,
        hand_lance_base,
        hand_bishop_at,
        hand_rook_at,
    }
}

static TABLES: LazyLock<IndexTables> = LazyLock::new(index_tables);

/// Integer mobility counts, exact and identical to [`extract_mobility`].
fn extract_mobility_i32(pos: &Position) -> [i32; NUM_MOBILITY] {
    let mut mob = [0i32; NUM_MOBILITY];
    let tables = &*TABLES;
    let board = pos.board();
    let occ = board.occupied();

    // Files each side already has an unpromoted pawn on, as a bitboard mask.
    let mut pawn_files_bb = [Bitboard::EMPTY; Color::COUNT];

    for sq in occ.squares() {
        let piece = board.get(sq).expect("occupied square holds a piece");
        let ci = piece.color.index();
        let sign: i32 = if piece.color == Color::Black { 1 } else { -1 };

        match (piece.kind, piece.promoted) {
            (PieceKind::Pawn, false) => {
                pawn_files_bb[ci] |= file_mask(sq.file());
                let row = ci * 5;
                let sq_i = sq.index() as usize;
                let len = tables.board_step_len[row][sq_i] as usize;
                for &(at, cnt) in &tables.board_step[row][sq_i][..len] {
                    mob[at as usize] += sign * i32::from(cnt);
                }
            },
            (PieceKind::Knight, false) => {
                let row = ci * 5 + 1;
                let sq_i = sq.index() as usize;
                let len = tables.board_step_len[row][sq_i] as usize;
                for &(at, cnt) in &tables.board_step[row][sq_i][..len] {
                    mob[at as usize] += sign * i32::from(cnt);
                }
            },
            (PieceKind::Silver, false) => {
                let row = ci * 5 + 2;
                let sq_i = sq.index() as usize;
                let len = tables.board_step_len[row][sq_i] as usize;
                for &(at, cnt) in &tables.board_step[row][sq_i][..len] {
                    mob[at as usize] += sign * i32::from(cnt);
                }
            },
            (PieceKind::Gold, _)
            | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) =>
            {
                let row = ci * 5 + 3;
                let sq_i = sq.index() as usize;
                let len = tables.board_step_len[row][sq_i] as usize;
                for &(at, cnt) in &tables.board_step[row][sq_i][..len] {
                    mob[at as usize] += sign * i32::from(cnt);
                }
            },
            (PieceKind::King, _) => {
                let row = ci * 5 + 4;
                let sq_i = sq.index() as usize;
                let len = tables.board_step_len[row][sq_i] as usize;
                for &(at, cnt) in &tables.board_step[row][sq_i][..len] {
                    mob[at as usize] += sign * i32::from(cnt);
                }
            },
            (PieceKind::Lance, false) => {
                let k = lance_attacks(piece.color, sq, occ).popcount() as usize;
                let base = tables.board_lance_base;
                for slot_m in &mut mob[base..base + k] {
                    *slot_m += sign;
                }
            },
            _ => {
                let row = pt_index(piece.kind, piece.promoted) * OFFSET_RANGE * OFFSET_RANGE;
                let (sf, sr) = (i32::from(sq.file()), i32::from(sq.rank()));
                for target in attacks_from(piece, sq, occ).squares() {
                    let df = i32::from(target.file()) - sf;
                    let mut dr = i32::from(target.rank()) - sr;
                    if piece.color == Color::White {
                        dr = -dr;
                    }
                    let at = tables.board[row
                        + (df.abs() + OFFSET_BIAS) as usize * OFFSET_RANGE
                        + (dr + OFFSET_BIAS) as usize];
                    if at >= 0 {
                        mob[at as usize] += sign;
                    }
                }
            },
        }
    }

    let empty = Bitboard::FULL.and_not(occ);
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    let hands = [bh, wh];

    // Hand step pieces (Pawn, Knight, Silver, Gold): O(1) popcounts per direction.
    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    for (ci, hand) in hands.iter().enumerate() {
        let sign: i32 = if ci == 0 { 1 } else { -1 };
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let count = hand.count(kind);
            if count == 0 {
                continue;
            }
            let w = sign * i32::from(count);
            let mut legal = empty & tables.hand_step_legal[ci][ki];
            if kind == PieceKind::Pawn {
                legal = legal.and_not(pawn_files_bb[ci]);
            }
            let len = tables.hand_step_len[ci][ki];
            for &(at, valid_from) in &tables.hand_step_dirs[ci][ki][..len] {
                mob[at as usize] += w * (legal & valid_from).popcount() as i32;
            }
        }

        // Hand lance: popcount ray length per legal empty square + 8-step suffix sum.
        let lance_cnt = hand.count(PieceKind::Lance);
        if lance_cnt > 0 {
            let color = if ci == 0 { Color::Black } else { Color::White };
            let w = sign * i32::from(lance_cnt);
            let legal = empty & tables.hand_lance_legal[ci];
            let mut by_len = [0i32; 9];
            for sq in legal.squares() {
                by_len[lance_attacks(color, sq, occ).popcount() as usize] += 1;
            }
            let base = tables.hand_lance_base;
            let mut acc = 0i32;
            for d in (1..=8).rev() {
                acc += by_len[d];
                mob[base + d - 1] += w * acc;
            }
        }
    }

    // Hand bishop: share bishop_attacks(sq, occ) when both sides hold a bishop.
    let bb_cnt = i32::from(bh.count(PieceKind::Bishop));
    let wb_cnt = i32::from(wh.count(PieceKind::Bishop));
    if (bb_cnt | wb_cnt) != 0 {
        let lut = &*tables.hand_bishop_at;
        if bb_cnt > 0 && wb_cnt > 0 {
            for sq in empty.squares() {
                let sq_i = sq.index() as usize;
                let row = sq_i * 81;
                for target in bishop_attacks(sq, occ).squares() {
                    let t_i = target.index() as usize;
                    mob[lut[row + t_i] as usize] += bb_cnt;
                    mob[lut[t_i * 81 + sq_i] as usize] -= wb_cnt;
                }
            }
        } else if bb_cnt > 0 {
            for sq in empty.squares() {
                let row = sq.index() as usize * 81;
                for target in bishop_attacks(sq, occ).squares() {
                    mob[lut[row + target.index() as usize] as usize] += bb_cnt;
                }
            }
        } else {
            for sq in empty.squares() {
                let sq_i = sq.index() as usize;
                for target in bishop_attacks(sq, occ).squares() {
                    mob[lut[target.index() as usize * 81 + sq_i] as usize] -= wb_cnt;
                }
            }
        }
    }

    // Hand rook: share rook_attacks(sq, occ) when both sides hold a rook.
    let br_cnt = i32::from(bh.count(PieceKind::Rook));
    let wr_cnt = i32::from(wh.count(PieceKind::Rook));
    if (br_cnt | wr_cnt) != 0 {
        let lut = &*tables.hand_rook_at;
        if br_cnt > 0 && wr_cnt > 0 {
            for sq in empty.squares() {
                let sq_i = sq.index() as usize;
                let row = sq_i * 81;
                for target in rook_attacks(sq, occ).squares() {
                    let t_i = target.index() as usize;
                    mob[lut[row + t_i] as usize] += br_cnt;
                    mob[lut[t_i * 81 + sq_i] as usize] -= wr_cnt;
                }
            }
        } else if br_cnt > 0 {
            for sq in empty.squares() {
                let row = sq.index() as usize * 81;
                for target in rook_attacks(sq, occ).squares() {
                    mob[lut[row + target.index() as usize] as usize] += br_cnt;
                }
            }
        } else {
            for sq in empty.squares() {
                let sq_i = sq.index() as usize;
                for target in rook_attacks(sq, occ).squares() {
                    mob[lut[target.index() as usize * 81 + sq_i] as usize] -= wr_cnt;
                }
            }
        }
    }

    mob
}

/// Mobility's 164 counts, from Black's point of view whichever side is to
/// move.
///
/// Black's pieces count positive either way; the caller negates the result
/// instead, which is what `evaluate_mobility.cpp:48-58` does at the other end.
pub fn extract_mobility(pos: &Position) -> [f32; NUM_MOBILITY] {
    extract_mobility_i32(pos).map(|v| v as f32)
}

// ---------------------------------------------------------------------------
// The search-facing surface
// ---------------------------------------------------------------------------

/// The compiled-in coefficients, wrapped so the search's `NnueNetwork` name
/// has something to bind to.
///
/// There is nothing to own: the weights are a `const` in the binary. The type
/// exists so that `Search::new(net)`, `replicate` and the rest read the same
/// whichever evaluator is compiled in.
#[derive(Debug, Clone, Copy, Default)]
pub struct HceNetwork;

impl HceNetwork {
    /// The coefficients this shape was built with.
    pub fn weights(&self) -> &'static [f32; DIM] {
        &weights::WEIGHTS
    }

    /// A deep copy, which for a network with no storage is a copy.
    pub fn replicate(&self) -> Self {
        *self
    }
}

/// Loads nothing and succeeds.
///
/// The weights are compiled in, so there is no `EvalDir` to honour. It still
/// returns `Ok` rather than being removed because the driver refuses to answer
/// `readyok` unless a load succeeded (`isready_heavy_job` in `attic-protocol`),
/// and a shape that carries no file should not have to change that contract.
pub fn load_network(_path: &Path) -> Result<HceNetwork, NnueError> {
    Ok(HceNetwork)
}

/// As [`load_network`], with the empty warning list the driver prints before
/// `readyok`.
pub fn load_network_with_warnings(path: &Path) -> Result<(HceNetwork, Vec<String>), NnueError> {
    Ok((load_network(path)?, Vec::new()))
}

/// The dot product, from the side to move's point of view.
///
/// Summed in `f64` and truncated toward zero, as both C++ engines do, so that
/// the two agree on the last unit rather than nearly agreeing.
pub fn evaluate(net: &HceNetwork, pos: &Position) -> i32 {
    #[cfg(feature = "hce_material_17")]
    let (features, clamp) = (extract_material_i32(pos), None::<f64>);
    #[cfg(feature = "hce_mobility_107_57")]
    let (features, clamp) = (extract_mobility_i32(pos), Some(MOBILITY_CLAMP));

    let mut sum = 0.0f64;
    for (w, f) in net.weights().iter().zip(features.iter()) {
        sum += f64::from(*w) * f64::from(*f);
    }
    if let Some(limit) = clamp {
        sum = sum.clamp(-limit, limit);
    }
    let score = sum as i32;
    match pos.side_to_move() {
        Color::Black => score,
        Color::White => -score,
    }
}

/// Static evaluation from an already-built accumulator.
///
/// There is no accumulator to read: this is [`evaluate`], and the argument is
/// here because the search's seam has it.
pub fn evaluate_with(net: &HceNetwork, _acc: &Accumulator, pos: &Position) -> i32 {
    evaluate(net, pos)
}

/// What NNUE carries down the tree and this carries nothing in.
///
/// A move changes the attack map far beyond the squares it touches, so there
/// is no small delta to accumulate and nothing worth caching between plies.
/// The type stays because the search declares a stack of them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Accumulator;

impl Accumulator {
    pub fn new() -> Self {
        Accumulator
    }

    /// Rebuilds nothing.
    pub fn refresh(&mut self, _net: &HceNetwork, _pos: &Position) {}

    /// The accumulator for the position after `mv`, which is the same nothing.
    ///
    /// `pos` is left byte-for-byte unchanged, as the NNUE and Manaka forms
    /// promise: here that is easy, because it is never touched.
    pub fn update_after_move(
        &self,
        _net: &HceNetwork,
        _pos: &mut Position,
        _mv: Move,
    ) -> Accumulator {
        Accumulator
    }

    /// Moves `dst` to `post_pos`, which takes no work.
    pub fn derive_into_cached(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &HceNetwork,
        _post_pos: &Position,
        _delta: &MoveDelta,
        _cache: &mut FinnyCache,
    ) {
    }

    /// Incremental derive (no-op for HCE).
    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &HceNetwork,
        _delta: &MoveDelta,
    ) {
    }
}

/// Where NNUE keeps its king-bucket refresh cache. There is no refresh to
/// cache; the search allocates one per worker and hands it to every derive, so
/// the name stays and the storage does not.
#[derive(Debug, Clone, Copy, Default)]
pub struct FinnyCache;

impl FinnyCache {
    pub fn new() -> Self {
        FinnyCache
    }
}

/// The add/sub feature delta a move induces, for a shape that has none.
#[derive(Debug, Clone, Copy, Default)]
pub struct PerspectiveDelta;

impl PerspectiveDelta {
    pub fn removed(&self) -> &[u32] {
        &[]
    }

    pub fn added(&self) -> &[u32] {
        &[]
    }
}

/// As [`PerspectiveDelta`], for both sides at once.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoveDelta;

impl MoveDelta {
    /// Empty sentinel delta.
    pub const EMPTY: MoveDelta = MoveDelta;

    /// Always `false`: HCE has no accumulator to defer.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        false
    }

    /// Always `None`: every perspective is "refreshed", and a refresh is free.
    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }

    /// Reads neither the position nor the move.
    pub fn from_move(_pos: &Position, _mv: Move) -> MoveDelta {
        MoveDelta
    }
}
