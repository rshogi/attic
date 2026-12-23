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
//! recomputes the whole vector.
//!
//! ## Not divided by `FV_SCALE`
//!
//! NNUE and Manaka both produce a fixed-point quantity that `FV_SCALE` turns
//! into YaneuraOu's internal units. These weights were fitted **in** internal
//! units (`PawnValue = 90`), so the sum is already the value the search wants
//! and [`crate::fv_scale`] is deliberately not consulted here.

use std::path::Path;
use std::sync::LazyLock;

use attic_state::bitboard::{bishop_attacks, file_mask, lance_attacks, rank_mask, rook_attacks};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Move, PieceKind, Position, Square};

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

/// Integer material counts, exact and identical to [`extract_material`].
#[inline]
fn extract_material_i32(pos: &Position) -> [i32; NUM_MATERIAL] {
    let board = pos.board();
    let mut mat = [0i32; NUM_MATERIAL];

    let diff = |p: usize| -> i32 {
        board.pieces_pattern(Color::Black, p).popcount() as i32
            - board.pieces_pattern(Color::White, p).popcount() as i32
    };

    mat[0] = diff(pat::PAWN);
    mat[1] = diff(pat::LANCE);
    mat[2] = diff(pat::KNIGHT);
    mat[3] = diff(pat::SILVER);
    mat[5] = diff(pat::BISHOP);
    mat[6] = diff(pat::ROOK);
    mat[8] = diff(pat::HORSE);
    mat[9] = diff(pat::DRAGON);

    // `pat::GOLD` merges unpromoted Gold (slot 4) with the four gold-shaped
    // promotions (slot 7), so walk only `pat::GOLD` to separate them.
    let mut b_gold = 0i32;
    let mut b_pro = 0i32;
    for sq in board.pieces_pattern(Color::Black, pat::GOLD).squares() {
        let piece = board.get(sq).expect("occupied square holds a piece");
        if piece.kind == PieceKind::Gold {
            b_gold += 1;
        } else {
            b_pro += 1;
        }
    }
    let mut w_gold = 0i32;
    let mut w_pro = 0i32;
    for sq in board.pieces_pattern(Color::White, pat::GOLD).squares() {
        let piece = board.get(sq).expect("occupied square holds a piece");
        if piece.kind == PieceKind::Gold {
            w_gold += 1;
        } else {
            w_pro += 1;
        }
    }
    mat[4] = b_gold - w_gold;
    mat[7] = b_pro - w_pro;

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

const OFFSET_RANGE: usize = 17;
const OFFSET_BIAS: i32 = 8;

/// Magic multipliers to pack strided bits in `p0` (files 0..=6) into bits 56..63.
/// - Rank (stride 9): bits at 0, 9, 18, 27, 36, 45, 54 -> shifts 56 - 8*k
const MAGIC_RANK_P0: u64 = 0x0101_0101_0101_0100;
const RANK0_P0_MASK: u64 = 0x0040_2010_0804_0201;
/// - Backslash diagonal (stride 10): bits at 0, 10, 20, 30, 40, 50, 60 -> shifts 56 - 9*k
const MAGIC_BS_P0: u64 = (1u64 << 56)
    | (1u64 << 47)
    | (1u64 << 38)
    | (1u64 << 29)
    | (1u64 << 20)
    | (1u64 << 11)
    | (1u64 << 2);
/// - Slash diagonal (stride 8): bits at 0, 8, 16, 24, 32, 40, 48 -> shifts 56 - 7*k
const MAGIC_FS_P0: u64 = (1u64 << 56)
    | (1u64 << 49)
    | (1u64 << 42)
    | (1u64 << 35)
    | (1u64 << 28)
    | (1u64 << 21)
    | (1u64 << 14);

/// Descriptor for extracting a diagonal's occupancy bits into a contiguous
/// `len`-bit mask (bit `k` corresponds to the `k`-th square in increasing file order).
#[derive(Clone, Copy)]
struct DiagSpec {
    p0_shift: u8,
    p0_mask: u64,
    n_p0: u8,
    /// Bit index in `p1` for file 7 (or `0xff` if this diagonal does not touch file 7).
    p1_b0: u8,
    /// Bit index in `p1` for file 8 (or `0xff` if this diagonal does not touch file 8).
    p1_b1: u8,
    /// Base offset into `line_lo` / `line_hi` for this diagonal's length `L in 2..=9`.
    lut_base: u16,
    /// True for `\` diagonals (rank increases with file), false for `/` diagonals.
    is_backslash: bool,
}

/// Total entries across lengths L = 2..=9: sum_{L=2}^9 2^L = 1020.
const LINE_LUT_LEN: usize = 1020;

/// Precomputed mobility lookup tables for fast integer extraction.
struct IndexTables {
    // Bitboard edge masks for branchless board step-piece counting.
    not_r0: Bitboard,
    not_r8: Bitboard,
    not_f0: Bitboard,
    not_f8: Bitboard,
    not_r0_f0: Bitboard,
    not_r0_f8: Bitboard,
    not_r8_f0: Bitboard,
    not_r8_f8: Bitboard,
    not_r01_f0: Bitboard,
    not_r01_f8: Bitboard,
    not_r78_f0: Bitboard,
    not_r78_f8: Bitboard,

    // Board feature indices (exact layout verified by assertions in `index_tables`).
    board_lance_base: usize,
    board_bishop_at: Box<[u8; 81 * 81]>,
    board_rook_at: Box<[u8; 81 * 81]>,

    // Hand step-piece legal masks and per-direction valid_from masks.
    hand_step_legal: [[Bitboard; 4]; 2],
    hand_step_dirs: [[[(u8, Bitboard); 6]; 4]; 2],
    hand_step_len: [[usize; 4]; 2],

    // Hand lance 9-bit file LUTs: `[mask_9bit][d - 1]` for Black and White.
    hand_lance_base: usize,
    hand_lance_b: Box<[[u8; 8]; 512]>,
    hand_lance_w: Box<[[u8; 8]; 512]>,

    // Generic 1D line LUTs for lengths L = 2..=9 (offset `line_len_offset[L]`):
    // `line_lo[off + mask][d - 1]` = count of empty `k` reaching `k - d`
    // `line_hi[off + mask][d - 1]` = count of empty `k` reaching `k + d`
    // `line9_both[mask][d - 1]`    = `line_lo[off9 + mask][d - 1] + line_hi[off9 + mask][d - 1]`
    line_lo: Box<[[u8; 8]; LINE_LUT_LEN]>,
    line_hi: Box<[[u8; 8]; LINE_LUT_LEN]>,
    line9_both: Box<[[u8; 8]; 512]>,
    diags: [DiagSpec; 30],

    // Base indices for hand bishop (`d = 1..=8`: `(d,-d)` at `base + 2*(d-1)`, `(d,d)` at `+1`)
    // and hand rook (`d = 1..=8`: `(0,-d)`, `(0,d)`, `(d,0)` at `base + 3*(d-1) + {0,1,2}`).
    hand_bishop_base: usize,
    hand_rook_base: usize,
}

fn slot(pt: usize, df: i32, dr: i32) -> usize {
    (pt * OFFSET_RANGE + (df.abs() + OFFSET_BIAS) as usize) * OFFSET_RANGE
        + (dr + OFFSET_BIAS) as usize
}

/// A pawn or lance may not sit on the last rank, a knight not on the last two.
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

/// Offset into `line_lo`/`line_hi` for a 1D line of length `len in 2..=9`.
const fn line_len_offset(len: usize) -> usize {
    (1usize << len) - 4
}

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

        add(pawn, 0, -1); // 0
        for d in 1..=8 {
            add(lance, 0, -d); // 1..=8
        }
        add(knight, 1, -2); // 9
        add(silver, 0, -1); // 10
        add(silver, 1, -1); // 11
        add(silver, 1, 1); // 12
        for (df, dr) in [(0, -1), (1, -1), (1, 0), (0, 1)] {
            add(gold, df, dr); // 13..=16
        }
        add(king, 0, -1); // 17
        add(king, 1, -1); // 18
        add(king, 1, 0); // 19
        add(king, 1, 1); // 20
        add(king, 0, 1); // 21
        for d in 1..=8 {
            add(bishop, d, -d); // 22 + 2*(d-1)
            add(bishop, d, d); // 23 + 2*(d-1)
        }
        for d in 1..=8 {
            add(rook, 0, -d); // 38 + 3*(d-1)
            add(rook, 0, d); // 39 + 3*(d-1)
            add(rook, d, 0); // 40 + 3*(d-1)
        }
        for d in 1..=8 {
            add(horse, d, -d); // 62 + 2*(d-1)
            add(horse, d, d); // 63 + 2*(d-1)
        }
        add(horse, 0, -1); // 78
        add(horse, 0, 1); // 79
        add(horse, 1, 0); // 80
        for d in 1..=8 {
            add(dragon, 0, -d); // 81 + 3*(d-1)
            add(dragon, 0, d); // 82 + 3*(d-1)
            add(dragon, d, 0); // 83 + 3*(d-1)
        }
        add(dragon, 1, -1); // 105
        add(dragon, 1, 1); // 106
    }
    assert_eq!(idx as usize, NUM_BOARD_FEATURES, "board feature count");

    // Verify fixed board indices used directly in `extract_mobility_i32`.
    assert_eq!(board[slot(pawn, 0, -1)], 0);
    assert_eq!(board[slot(knight, 1, -2)], 9);
    assert_eq!(board[slot(silver, 0, -1)], 10);
    assert_eq!(board[slot(silver, 1, -1)], 11);
    assert_eq!(board[slot(silver, 1, 1)], 12);
    assert_eq!(board[slot(gold, 0, -1)], 13);
    assert_eq!(board[slot(gold, 1, -1)], 14);
    assert_eq!(board[slot(gold, 1, 0)], 15);
    assert_eq!(board[slot(gold, 0, 1)], 16);
    assert_eq!(board[slot(king, 0, -1)], 17);
    assert_eq!(board[slot(king, 1, -1)], 18);
    assert_eq!(board[slot(king, 1, 0)], 19);
    assert_eq!(board[slot(king, 1, 1)], 20);
    assert_eq!(board[slot(king, 0, 1)], 21);
    assert_eq!(board[slot(horse, 0, -1)], 78);
    assert_eq!(board[slot(horse, 0, 1)], 79);
    assert_eq!(board[slot(horse, 1, 0)], 80);
    assert_eq!(board[slot(dragon, 1, -1)], 105);
    assert_eq!(board[slot(dragon, 1, 1)], 106);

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
    let hand_bishop_base = hand[slot(bishop, 1, -1)] as usize;
    let hand_rook_base = hand[slot(rook, 0, -1)] as usize;
    for d in 1..=8 {
        assert_eq!(
            board[slot(lance, 0, -d)] as usize,
            board_lance_base + (d - 1) as usize
        );
        assert_eq!(
            hand[slot(lance, 0, -d)] as usize,
            hand_lance_base + (d - 1) as usize
        );
        assert_eq!(
            hand[slot(bishop, d, -d)] as usize,
            hand_bishop_base + 2 * (d - 1) as usize
        );
        assert_eq!(
            hand[slot(bishop, d, d)] as usize,
            hand_bishop_base + 2 * (d - 1) as usize + 1
        );
        assert_eq!(
            hand[slot(rook, 0, -d)] as usize,
            hand_rook_base + 3 * (d - 1) as usize
        );
        assert_eq!(
            hand[slot(rook, 0, d)] as usize,
            hand_rook_base + 3 * (d - 1) as usize + 1
        );
        assert_eq!(
            hand[slot(rook, d, 0)] as usize,
            hand_rook_base + 3 * (d - 1) as usize + 2
        );
        assert_eq!(
            board[slot(horse, d, -d)] as usize,
            board[slot(bishop, d, -d)] as usize + 40
        );
        assert_eq!(
            board[slot(horse, d, d)] as usize,
            board[slot(bishop, d, d)] as usize + 40
        );
        assert_eq!(
            board[slot(dragon, 0, -d)] as usize,
            board[slot(rook, 0, -d)] as usize + 43
        );
        assert_eq!(
            board[slot(dragon, 0, d)] as usize,
            board[slot(rook, 0, d)] as usize + 43
        );
        assert_eq!(
            board[slot(dragon, d, 0)] as usize,
            board[slot(rook, d, 0)] as usize + 43
        );
    }

    // Edge bitboard masks.
    let r0 = rank_mask(0);
    let r1 = rank_mask(1);
    let r7 = rank_mask(7);
    let r8 = rank_mask(8);
    let f0 = file_mask(0);
    let f8 = file_mask(8);
    let not_r0 = Bitboard::FULL.and_not(r0);
    let not_r8 = Bitboard::FULL.and_not(r8);
    let not_f0 = Bitboard::FULL.and_not(f0);
    let not_f8 = Bitboard::FULL.and_not(f8);
    let not_r0_f0 = not_r0 & not_f0;
    let not_r0_f8 = not_r0 & not_f8;
    let not_r8_f0 = not_r8 & not_f0;
    let not_r8_f8 = not_r8 & not_f8;
    let not_r01 = Bitboard::FULL.and_not(r0 | r1);
    let not_r78 = Bitboard::FULL.and_not(r7 | r8);
    let not_r01_f0 = not_r01 & not_f0;
    let not_r01_f8 = not_r01 & not_f8;
    let not_r78_f0 = not_r78 & not_f0;
    let not_r78_f8 = not_r78 & not_f8;

    // Flat 81x81 lookup tables for board bishop and rook in Black's orientation.
    let mut board_bishop_at = Box::new([0u8; 81 * 81]);
    let mut board_rook_at = Box::new([0u8; 81 * 81]);
    for sq_i in 0..81u8 {
        let sq = Square::from_index(sq_i).expect("valid square");
        let (sf, sr) = (i32::from(sq.file()), i32::from(sq.rank()));
        for t_i in 0..81u8 {
            let t = Square::from_index(t_i).expect("valid square");
            let df = i32::from(t.file()) - sf;
            let dr = i32::from(t.rank()) - sr;
            let ab = board[slot(bishop, df, dr)];
            if ab >= 0 {
                board_bishop_at[sq_i as usize * 81 + t_i as usize] = ab as u8;
            }
            let ar = board[slot(rook, df, dr)];
            if ar >= 0 {
                board_rook_at[sq_i as usize * 81 + t_i as usize] = ar as u8;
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

    for color in [Color::Black, Color::White] {
        let ci = color.index();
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

    // Precompute 1D line LUTs for lengths L = 2..=9.
    let mut line_lo = Box::new([[0u8; 8]; LINE_LUT_LEN]);
    let mut line_hi = Box::new([[0u8; 8]; LINE_LUT_LEN]);
    for len in 2..=9usize {
        let base = line_len_offset(len);
        for mask in 0..(1usize << len) {
            let mut lo = [0u8; 8];
            let mut hi = [0u8; 8];
            for k in 0..len {
                if ((mask >> k) & 1) != 0 {
                    continue;
                }
                // Walk toward lower indices (k - 1, k - 2, ...)
                let mut d = 1usize;
                while d <= k {
                    lo[d - 1] += 1;
                    if ((mask >> (k - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                // Walk toward higher indices (k + 1, k + 2, ...)
                let mut d = 1usize;
                while k + d < len {
                    hi[d - 1] += 1;
                    if ((mask >> (k + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
            line_lo[base + mask] = lo;
            line_hi[base + mask] = hi;
        }
    }

    let mut line9_both = Box::new([[0u8; 8]; 512]);
    let off9 = line_len_offset(9);
    for mask in 0..512usize {
        for d in 0..8 {
            line9_both[mask][d] = line_lo[off9 + mask][d] + line_hi[off9 + mask][d];
        }
    }

    // Hand lance LUTs on a 9-square file:
    // Black cannot drop on rank 0 (bit 0), and attacks toward lower ranks (r - d).
    // Note: an empty rank 0 cannot attack any r - d anyway, so Black's hand lance
    // is identical to `line_lo[off9 + mask]`! Similarly White cannot drop on rank 8
    // and attacks toward higher ranks (r + d), identical to `line_hi[off9 + mask]`!
    // We still compute explicitly from `drop_legal_rank` so the contract is obvious.
    let mut hand_lance_b = Box::new([[0u8; 8]; 512]);
    let mut hand_lance_w = Box::new([[0u8; 8]; 512]);
    for mask in 0..512usize {
        for r in 0..9usize {
            if ((mask >> r) & 1) != 0 {
                continue;
            }
            if drop_legal_rank(Color::Black, PieceKind::Lance, r as i32) {
                let mut d = 1usize;
                while d <= r {
                    hand_lance_b[mask][d - 1] += 1;
                    if ((mask >> (r - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
            if drop_legal_rank(Color::White, PieceKind::Lance, r as i32) {
                let mut d = 1usize;
                while r + d < 9 {
                    hand_lance_w[mask][d - 1] += 1;
                    if ((mask >> (r + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
        }
    }

    // Build the 30 diagonal specs (15 `\` diagonals + 15 `/` diagonals of length >= 2).
    let mut diags = [DiagSpec {
        p0_shift: 0,
        p0_mask: 0,
        n_p0: 0,
        p1_b0: 0xff,
        p1_b1: 0xff,
        lut_base: 0,
        is_backslash: true,
    }; 30];
    let mut di = 0usize;

    // 15 `\` diagonals: f - r = c for c in -7..=7
    for c in -7..=7i32 {
        let mut sqs = Vec::with_capacity(9);
        for f in 0..9i32 {
            let r = f - c;
            if (0..9).contains(&r) {
                sqs.push((f as u8, r as u8));
            }
        }
        let len = sqs.len();
        debug_assert!((2..=9).contains(&len));
        let mut p0_shift = 0u8;
        let mut p0_mask = 0u64;
        let mut n_p0 = 0u8;
        let mut p1_b0 = 0xffu8;
        let mut p1_b1 = 0xffu8;
        for &(f, r) in &sqs {
            let idx_sq = f * 9 + r;
            if f < 7 {
                if n_p0 == 0 {
                    p0_shift = idx_sq;
                }
                p0_mask |= 1u64 << (idx_sq - p0_shift);
                n_p0 += 1;
            } else if f == 7 {
                p1_b0 = r;
            } else {
                p1_b1 = 9 + r;
            }
        }
        diags[di] = DiagSpec {
            p0_shift,
            p0_mask,
            n_p0,
            p1_b0,
            p1_b1,
            lut_base: line_len_offset(len) as u16,
            is_backslash: true,
        };
        di += 1;
    }

    // 15 `/` diagonals: f + r = s for s in 1..=15
    for s in 1..=15i32 {
        let mut sqs = Vec::with_capacity(9);
        for f in 0..9i32 {
            let r = s - f;
            if (0..9).contains(&r) {
                sqs.push((f as u8, r as u8));
            }
        }
        let len = sqs.len();
        debug_assert!((2..=9).contains(&len));
        let mut p0_shift = 0u8;
        let mut p0_mask = 0u64;
        let mut n_p0 = 0u8;
        let mut p1_b0 = 0xffu8;
        let mut p1_b1 = 0xffu8;
        for &(f, r) in &sqs {
            let idx_sq = f * 9 + r;
            if f < 7 {
                if n_p0 == 0 {
                    p0_shift = idx_sq;
                }
                p0_mask |= 1u64 << (idx_sq - p0_shift);
                n_p0 += 1;
            } else if f == 7 {
                p1_b0 = r;
            } else {
                p1_b1 = 9 + r;
            }
        }
        diags[di] = DiagSpec {
            p0_shift,
            p0_mask,
            n_p0,
            p1_b0,
            p1_b1,
            lut_base: line_len_offset(len) as u16,
            is_backslash: false,
        };
        di += 1;
    }
    assert_eq!(di, 30);

    IndexTables {
        not_r0,
        not_r8,
        not_f0,
        not_f8,
        not_r0_f0,
        not_r0_f8,
        not_r8_f0,
        not_r8_f8,
        not_r01_f0,
        not_r01_f8,
        not_r78_f0,
        not_r78_f8,
        board_lance_base,
        board_bishop_at,
        board_rook_at,
        hand_step_legal,
        hand_step_dirs,
        hand_step_len,
        hand_lance_base,
        hand_lance_b,
        hand_lance_w,
        line_lo,
        line_hi,
        line9_both,
        diags,
        hand_bishop_base,
        hand_rook_base,
    }
}

static TABLES: LazyLock<IndexTables> = LazyLock::new(index_tables);

/// Accumulate an 8-byte row into an 8-element `u16` vector (auto-vectorizes to
/// a single SIMD add on both AVX2 and WASM SIMD128).
#[inline(always)]
fn add8_u16(acc: &mut [u16; 8], row: &[u8; 8]) {
    for i in 0..8 {
        acc[i] += u16::from(row[i]);
    }
}

/// Extract the 9-bit occupancy mask of rank `r` from `[p0, p1]`.
#[inline(always)]
fn rank_occ_9(p0: u64, p1: u64, r: u32) -> usize {
    let lo7 = (((p0 >> r) & RANK0_P0_MASK).wrapping_mul(MAGIC_RANK_P0)) >> 56;
    let b7 = ((p1 >> r) & 1) << 7;
    let b8 = ((p1 >> (r + 9)) & 1) << 8;
    (lo7 | b7 | b8) as usize
}

/// Extract a diagonal's contiguous occupancy mask from `[p0, p1]`.
#[inline(always)]
fn diag_occ(p0: u64, p1: u64, spec: &DiagSpec) -> usize {
    let mut m = if spec.n_p0 > 0 {
        let magic = if spec.is_backslash {
            MAGIC_BS_P0
        } else {
            MAGIC_FS_P0
        };
        (((p0 >> spec.p0_shift) & spec.p0_mask).wrapping_mul(magic)) >> 56
    } else {
        0
    };
    let mut shift = u32::from(spec.n_p0);
    if spec.p1_b0 != 0xff {
        m |= ((p1 >> spec.p1_b0) & 1) << shift;
        shift += 1;
    }
    if spec.p1_b1 != 0xff {
        m |= ((p1 >> spec.p1_b1) & 1) << shift;
    }
    m as usize
}

/// Integer mobility counts, exact and identical to [`extract_mobility`].
fn extract_mobility_i32(pos: &Position) -> [i32; NUM_MOBILITY] {
    let mut mob = [0i32; NUM_MOBILITY];
    let t = &*TABLES;
    let board = pos.board();
    let occ = board.occupied();

    // -----------------------------------------------------------------------
    // 1. Board step pieces: branchless bitboard popcounts (zero per-piece loop)
    // -----------------------------------------------------------------------
    let bp = board.pieces_pattern(Color::Black, pat::PAWN);
    let wp = board.pieces_pattern(Color::White, pat::PAWN);
    mob[0] = (bp & t.not_r0).popcount() as i32 - (wp & t.not_r8).popcount() as i32;

    let bn = board.pieces_pattern(Color::Black, pat::KNIGHT);
    let wn = board.pieces_pattern(Color::White, pat::KNIGHT);
    mob[9] = ((bn & t.not_r01_f0).popcount() + (bn & t.not_r01_f8).popcount()) as i32
        - ((wn & t.not_r78_f0).popcount() + (wn & t.not_r78_f8).popcount()) as i32;

    let bs = board.pieces_pattern(Color::Black, pat::SILVER);
    let ws = board.pieces_pattern(Color::White, pat::SILVER);
    mob[10] = (bs & t.not_r0).popcount() as i32 - (ws & t.not_r8).popcount() as i32;
    mob[11] = ((bs & t.not_r0_f0).popcount() + (bs & t.not_r0_f8).popcount()) as i32
        - ((ws & t.not_r8_f0).popcount() + (ws & t.not_r8_f8).popcount()) as i32;
    mob[12] = ((bs & t.not_r8_f0).popcount() + (bs & t.not_r8_f8).popcount()) as i32
        - ((ws & t.not_r0_f0).popcount() + (ws & t.not_r0_f8).popcount()) as i32;

    // `pat::GOLD` already merges Gold, Tokin, ProLance, ProKnight, ProSilver.
    let bg = board.pieces_pattern(Color::Black, pat::GOLD);
    let wg = board.pieces_pattern(Color::White, pat::GOLD);
    mob[13] = (bg & t.not_r0).popcount() as i32 - (wg & t.not_r8).popcount() as i32;
    mob[14] = ((bg & t.not_r0_f0).popcount() + (bg & t.not_r0_f8).popcount()) as i32
        - ((wg & t.not_r8_f0).popcount() + (wg & t.not_r8_f8).popcount()) as i32;
    mob[15] = ((bg & t.not_f0).popcount() + (bg & t.not_f8).popcount()) as i32
        - ((wg & t.not_f0).popcount() + (wg & t.not_f8).popcount()) as i32;
    mob[16] = (bg & t.not_r8).popcount() as i32 - (wg & t.not_r0).popcount() as i32;

    let bk = board.pieces_pattern(Color::Black, pat::KING);
    let wk = board.pieces_pattern(Color::White, pat::KING);
    mob[17] = (bk & t.not_r0).popcount() as i32 - (wk & t.not_r8).popcount() as i32;
    mob[18] = ((bk & t.not_r0_f0).popcount() + (bk & t.not_r0_f8).popcount()) as i32
        - ((wk & t.not_r8_f0).popcount() + (wk & t.not_r8_f8).popcount()) as i32;
    mob[19] = ((bk & t.not_f0).popcount() + (bk & t.not_f8).popcount()) as i32
        - ((wk & t.not_f0).popcount() + (wk & t.not_f8).popcount()) as i32;
    mob[20] = ((bk & t.not_r8_f0).popcount() + (bk & t.not_r8_f8).popcount()) as i32
        - ((wk & t.not_r0_f0).popcount() + (wk & t.not_r0_f8).popcount()) as i32;
    mob[21] = (bk & t.not_r8).popcount() as i32 - (wk & t.not_r0).popcount() as i32;

    // -----------------------------------------------------------------------
    // 2. Board sliders (only ~4-8 pieces total on the board)
    // -----------------------------------------------------------------------
    let bl_base = t.board_lance_base;
    for sq in board.pieces_pattern(Color::Black, pat::LANCE).squares() {
        let k = lance_attacks(Color::Black, sq, occ).popcount() as usize;
        for slot_m in &mut mob[bl_base..bl_base + k] {
            *slot_m += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::LANCE).squares() {
        let k = lance_attacks(Color::White, sq, occ).popcount() as usize;
        for slot_m in &mut mob[bl_base..bl_base + k] {
            *slot_m -= 1;
        }
    }

    let b_lut = &*t.board_bishop_at;
    for sq in board.pieces_pattern(Color::Black, pat::BISHOP).squares() {
        let row = sq.index() as usize * 81;
        for target in bishop_attacks(sq, occ).squares() {
            mob[b_lut[row + target.index() as usize] as usize] += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::BISHOP).squares() {
        let sq_i = sq.index() as usize;
        for target in bishop_attacks(sq, occ).squares() {
            mob[b_lut[target.index() as usize * 81 + sq_i] as usize] -= 1;
        }
    }

    let r_lut = &*t.board_rook_at;
    for sq in board.pieces_pattern(Color::Black, pat::ROOK).squares() {
        let row = sq.index() as usize * 81;
        for target in rook_attacks(sq, occ).squares() {
            mob[r_lut[row + target.index() as usize] as usize] += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::ROOK).squares() {
        let sq_i = sq.index() as usize;
        for target in rook_attacks(sq, occ).squares() {
            mob[r_lut[target.index() as usize * 81 + sq_i] as usize] -= 1;
        }
    }

    // Horse = diagonal rays (`board_bishop_at + 40`) + 4 orthogonal steps.
    let b_horse = board.pieces_pattern(Color::Black, pat::HORSE);
    let w_horse = board.pieces_pattern(Color::White, pat::HORSE);
    if !(b_horse | w_horse).is_empty() {
        mob[78] = (b_horse & t.not_r0).popcount() as i32 - (w_horse & t.not_r8).popcount() as i32;
        mob[79] = (b_horse & t.not_r8).popcount() as i32 - (w_horse & t.not_r0).popcount() as i32;
        mob[80] = ((b_horse & t.not_f0).popcount() + (b_horse & t.not_f8).popcount()) as i32
            - ((w_horse & t.not_f0).popcount() + (w_horse & t.not_f8).popcount()) as i32;
        for sq in b_horse.squares() {
            let row = sq.index() as usize * 81;
            for target in bishop_attacks(sq, occ).squares() {
                mob[b_lut[row + target.index() as usize] as usize + 40] += 1;
            }
        }
        for sq in w_horse.squares() {
            let sq_i = sq.index() as usize;
            for target in bishop_attacks(sq, occ).squares() {
                mob[b_lut[target.index() as usize * 81 + sq_i] as usize + 40] -= 1;
            }
        }
    }

    // Dragon = orthogonal rays (`board_rook_at + 43`) + 4 diagonal steps.
    let b_dragon = board.pieces_pattern(Color::Black, pat::DRAGON);
    let w_dragon = board.pieces_pattern(Color::White, pat::DRAGON);
    if !(b_dragon | w_dragon).is_empty() {
        mob[105] = ((b_dragon & t.not_r0_f0).popcount() + (b_dragon & t.not_r0_f8).popcount())
            as i32
            - ((w_dragon & t.not_r8_f0).popcount() + (w_dragon & t.not_r8_f8).popcount()) as i32;
        mob[106] = ((b_dragon & t.not_r8_f0).popcount() + (b_dragon & t.not_r8_f8).popcount())
            as i32
            - ((w_dragon & t.not_r0_f0).popcount() + (w_dragon & t.not_r0_f8).popcount()) as i32;
        for sq in b_dragon.squares() {
            let row = sq.index() as usize * 81;
            for target in rook_attacks(sq, occ).squares() {
                mob[r_lut[row + target.index() as usize] as usize + 43] += 1;
            }
        }
        for sq in w_dragon.squares() {
            let sq_i = sq.index() as usize;
            for target in rook_attacks(sq, occ).squares() {
                mob[r_lut[target.index() as usize * 81 + sq_i] as usize + 43] -= 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Hand pieces
    // -----------------------------------------------------------------------
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    let empty = Bitboard::FULL.and_not(occ);

    // 3a. Hand step pieces (Pawn, Knight, Silver, Gold): O(1) popcounts.
    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hands = [bh, wh];
    let pawn_bb = [bp, wp];
    for (ci, hand) in hands.iter().enumerate() {
        let sign: i32 = if ci == 0 { 1 } else { -1 };
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let count = hand.count(kind);
            if count == 0 {
                continue;
            }
            let w = sign * i32::from(count);
            let mut legal = empty & t.hand_step_legal[ci][ki];
            if kind == PieceKind::Pawn {
                legal = legal.and_not(pawn_bb[ci].fill_files());
            }
            let len = t.hand_step_len[ci][ki];
            for &(at, valid_from) in &t.hand_step_dirs[ci][ki][..len] {
                mob[at as usize] += w * (legal & valid_from).popcount() as i32;
            }
        }
    }

    // 3b. Hand sliders (Lance, Rook, Bishop): O(9)/O(18)/O(30) 1D line LUTs.
    let bl_cnt = i32::from(bh.count(PieceKind::Lance));
    let wl_cnt = i32::from(wh.count(PieceKind::Lance));
    let br_cnt = i32::from(bh.count(PieceKind::Rook));
    let wr_cnt = i32::from(wh.count(PieceKind::Rook));
    let bb_cnt = i32::from(bh.count(PieceKind::Bishop));
    let wb_cnt = i32::from(wh.count(PieceKind::Bishop));

    if (bl_cnt | wl_cnt | br_cnt | wr_cnt | bb_cnt | wb_cnt) != 0 {
        let [p0, p1] = occ.lanes();

        if (bl_cnt | wl_cnt | br_cnt | wr_cnt) != 0 {
            let file_occ: [usize; 9] = [
                (p0 & 0x1ff) as usize,
                ((p0 >> 9) & 0x1ff) as usize,
                ((p0 >> 18) & 0x1ff) as usize,
                ((p0 >> 27) & 0x1ff) as usize,
                ((p0 >> 36) & 0x1ff) as usize,
                ((p0 >> 45) & 0x1ff) as usize,
                ((p0 >> 54) & 0x1ff) as usize,
                (p1 & 0x1ff) as usize,
                ((p1 >> 9) & 0x1ff) as usize,
            ];

            // Hand lance: 9 file lookups per held color.
            if bl_cnt > 0 {
                let mut acc = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut acc, &t.hand_lance_b[m]);
                }
                let base = t.hand_lance_base;
                for d in 0..8 {
                    mob[base + d] += bl_cnt * i32::from(acc[d]);
                }
            }
            if wl_cnt > 0 {
                let mut acc = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut acc, &t.hand_lance_w[m]);
                }
                let base = t.hand_lance_base;
                for d in 0..8 {
                    mob[base + d] -= wl_cnt * i32::from(acc[d]);
                }
            }

            // Hand rook: 9 file lookups (vertical) + 9 rank lookups (horizontal).
            if (br_cnt | wr_cnt) != 0 {
                let off9 = line_len_offset(9);
                let mut v_up = [0u16; 8];
                let mut v_dn = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut v_up, &t.line_lo[off9 + m]);
                    add8_u16(&mut v_dn, &t.line_hi[off9 + m]);
                }
                let base = t.hand_rook_base;
                for d in 0..8 {
                    let up = i32::from(v_up[d]);
                    let dn = i32::from(v_dn[d]);
                    mob[base + 3 * d] += br_cnt * up - wr_cnt * dn;
                    mob[base + 3 * d + 1] += br_cnt * dn - wr_cnt * up;
                }
                let net_r = br_cnt - wr_cnt;
                if net_r != 0 {
                    let mut h_acc = [0u16; 8];
                    for r in 0..9u32 {
                        let m = rank_occ_9(p0, p1, r);
                        add8_u16(&mut h_acc, &t.line9_both[m]);
                    }
                    for d in 0..8 {
                        mob[base + 3 * d + 2] += net_r * i32::from(h_acc[d]);
                    }
                }
            }
        }

        // Hand bishop: 30 diagonal lookups (15 `\` + 15 `/`).
        if (bb_cnt | wb_cnt) != 0 {
            let mut b_up = [0u16; 8];
            let mut b_dn = [0u16; 8];
            for spec in &t.diags {
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                if spec.is_backslash {
                    add8_u16(&mut b_up, &t.line_lo[idx]);
                    add8_u16(&mut b_dn, &t.line_hi[idx]);
                } else {
                    add8_u16(&mut b_up, &t.line_hi[idx]);
                    add8_u16(&mut b_dn, &t.line_lo[idx]);
                }
            }
            let base = t.hand_bishop_base;
            for d in 0..8 {
                let up = i32::from(b_up[d]);
                let dn = i32::from(b_dn[d]);
                mob[base + 2 * d] += bb_cnt * up - wb_cnt * dn;
                mob[base + 2 * d + 1] += bb_cnt * dn - wb_cnt * up;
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
pub fn load_network(_path: &Path) -> Result<HceNetwork, NnueError> {
    Ok(HceNetwork)
}

/// As [`load_network`], with the empty warning list the driver prints before
/// `readyok`.
pub fn load_network_with_warnings(path: &Path) -> Result<(HceNetwork, Vec<String>), NnueError> {
    Ok((load_network(path)?, Vec::new()))
}

/// Pre-weighted `f64` lookup tables for direct `hce_mobility_107_57` evaluation
/// without materializing the 164-element `[i32; 164]` buffer or calling
/// slider attack bitboards for board/hand rooks, bishops, horses, dragons, or lances.
#[cfg(feature = "hce_mobility_107_57")]
struct MobilityEvalTables {
    /// Prefix sums for board lance: `k in 0..=8` -> sum_{d=1..=k} W[board_lance_base + d - 1]
    board_lance_prefix: [f64; 9],
    /// Prefix sums for board rook/dragon vertical up, vertical down, and horizontal
    board_rook_up_prefix: [f64; 9],
    board_rook_dn_prefix: [f64; 9],
    board_rook_h_prefix: [f64; 9],
    board_dragon_up_prefix: [f64; 9],
    board_dragon_dn_prefix: [f64; 9],
    board_dragon_h_prefix: [f64; 9],
    /// Prefix sums for board bishop/horse diagonal up (`dr = -d`) and down (`dr = +d`)
    board_bishop_up_prefix: [f64; 9],
    board_bishop_dn_prefix: [f64; 9],
    board_horse_up_prefix: [f64; 9],
    board_horse_dn_prefix: [f64; 9],

    /// 1D ray reach lengths for a piece standing at `pos in 0..len` on a line of
    /// length `len in 2..=9` with occupancy `mask`: `(lo_len, hi_len)`.
    /// Indexed by `pos * LINE_LUT_LEN + line_len_offset(len) + mask` (max 9 * 1020 = 9180 pairs = 18 KB).
    ray_lo_hi: Box<[(u8, u8); 9 * LINE_LUT_LEN]>,

    /// For each square `0..81`: `(bs_diag_idx, bs_pos, fs_diag_idx, fs_pos)`
    /// (`0xff` if the square lies on a length-1 corner diagonal).
    sq_diags: [(u8, u8, u8, u8); 81],

    /// Pre-weighted hand lance score per 9-bit file mask (Black & White).
    hand_lance_b_w: Box<[f64; 512]>,
    hand_lance_w_w: Box<[f64; 512]>,

    /// Pre-weighted hand rook score per 9-bit file/rank mask.
    hand_rook_v_b_w: Box<[f64; 512]>,
    hand_rook_v_w_w: Box<[f64; 512]>,
    hand_rook_h_w: Box<[f64; 512]>,

    /// Pre-weighted hand bishop score per diagonal entry (`0..LINE_LUT_LEN`).
    /// For `\` diagonals: Black uses `hand_bishop_bs_b_w`, White uses `hand_bishop_bs_w_w`.
    /// For `/` diagonals: Black uses `hand_bishop_bs_w_w`, White uses `hand_bishop_bs_b_w`.
    hand_bishop_bs_b_w: Box<[f64; LINE_LUT_LEN]>,
    hand_bishop_bs_w_w: Box<[f64; LINE_LUT_LEN]>,

    /// Hand step piece weights per `(color, kind_idx, dir_idx)` as `(f64_weight, valid_from)`.
    hand_step_dirs_w: [[[(f64, Bitboard); 6]; 4]; 2],
}

#[cfg(feature = "hce_mobility_107_57")]
fn build_mobility_eval_tables() -> MobilityEvalTables {
    let t = &*TABLES;
    let w = &weights::WEIGHTS;

    let mut board_lance_prefix = [0.0f64; 9];
    for k in 1..=8 {
        board_lance_prefix[k] =
            board_lance_prefix[k - 1] + f64::from(w[t.board_lance_base + k - 1]);
    }

    let mut board_rook_up_prefix = [0.0f64; 9];
    let mut board_rook_dn_prefix = [0.0f64; 9];
    let mut board_rook_h_prefix = [0.0f64; 9];
    let mut board_dragon_up_prefix = [0.0f64; 9];
    let mut board_dragon_dn_prefix = [0.0f64; 9];
    let mut board_dragon_h_prefix = [0.0f64; 9];
    let mut board_bishop_up_prefix = [0.0f64; 9];
    let mut board_bishop_dn_prefix = [0.0f64; 9];
    let mut board_horse_up_prefix = [0.0f64; 9];
    let mut board_horse_dn_prefix = [0.0f64; 9];

    for k in 1..=8 {
        let d = k - 1;
        board_bishop_up_prefix[k] = board_bishop_up_prefix[k - 1] + f64::from(w[22 + 2 * d]);
        board_bishop_dn_prefix[k] = board_bishop_dn_prefix[k - 1] + f64::from(w[23 + 2 * d]);
        board_rook_up_prefix[k] = board_rook_up_prefix[k - 1] + f64::from(w[38 + 3 * d]);
        board_rook_dn_prefix[k] = board_rook_dn_prefix[k - 1] + f64::from(w[39 + 3 * d]);
        board_rook_h_prefix[k] = board_rook_h_prefix[k - 1] + f64::from(w[40 + 3 * d]);
        board_horse_up_prefix[k] = board_horse_up_prefix[k - 1] + f64::from(w[62 + 2 * d]);
        board_horse_dn_prefix[k] = board_horse_dn_prefix[k - 1] + f64::from(w[63 + 2 * d]);
        board_dragon_up_prefix[k] = board_dragon_up_prefix[k - 1] + f64::from(w[81 + 3 * d]);
        board_dragon_dn_prefix[k] = board_dragon_dn_prefix[k - 1] + f64::from(w[82 + 3 * d]);
        board_dragon_h_prefix[k] = board_dragon_h_prefix[k - 1] + f64::from(w[83 + 3 * d]);
    }

    let mut ray_lo_hi = Box::new([(0u8, 0u8); 9 * LINE_LUT_LEN]);
    for len in 2..=9usize {
        let base = line_len_offset(len);
        for mask in 0..(1usize << len) {
            for pos in 0..len {
                let mut lo = 0u8;
                let mut d = 1usize;
                while d <= pos {
                    lo += 1;
                    if ((mask >> (pos - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                let mut hi = 0u8;
                let mut d = 1usize;
                while pos + d < len {
                    hi += 1;
                    if ((mask >> (pos + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                ray_lo_hi[pos * LINE_LUT_LEN + base + mask] = (lo, hi);
            }
        }
    }

    // Map each square (f, r) to its `\` diagonal (0..15) and `/` diagonal (15..30).
    let mut sq_diags = [(0xffu8, 0u8, 0xffu8, 0u8); 81];
    for c in -7..=7i32 {
        let diag_i = (c + 7) as u8;
        let mut pos = 0u8;
        for f in 0..9i32 {
            let r = f - c;
            if (0..9).contains(&r) {
                let sq_i = (f * 9 + r) as usize;
                sq_diags[sq_i].0 = diag_i;
                sq_diags[sq_i].1 = pos;
                pos += 1;
            }
        }
    }
    for s in 1..=15i32 {
        let diag_i = (15 + (s - 1)) as u8;
        let mut pos = 0u8;
        for f in 0..9i32 {
            let r = s - f;
            if (0..9).contains(&r) {
                let sq_i = (f * 9 + r) as usize;
                sq_diags[sq_i].2 = diag_i;
                sq_diags[sq_i].3 = pos;
                pos += 1;
            }
        }
    }

    let mut hand_lance_b_w = Box::new([0.0f64; 512]);
    let mut hand_lance_w_w = Box::new([0.0f64; 512]);
    let mut hand_rook_v_b_w = Box::new([0.0f64; 512]);
    let mut hand_rook_v_w_w = Box::new([0.0f64; 512]);
    let mut hand_rook_h_w = Box::new([0.0f64; 512]);
    let off9 = line_len_offset(9);
    for m in 0..512usize {
        let mut lb = 0.0f64;
        let mut lw = 0.0f64;
        let mut rvb = 0.0f64;
        let mut rvw = 0.0f64;
        let mut rh = 0.0f64;
        for d in 0..8 {
            let wl = f64::from(w[t.hand_lance_base + d]);
            lb += f64::from(t.hand_lance_b[m][d]) * wl;
            lw += f64::from(t.hand_lance_w[m][d]) * wl;

            let wr_up = f64::from(w[t.hand_rook_base + 3 * d]);
            let wr_dn = f64::from(w[t.hand_rook_base + 3 * d + 1]);
            let wr_h = f64::from(w[t.hand_rook_base + 3 * d + 2]);
            let lo = f64::from(t.line_lo[off9 + m][d]);
            let hi = f64::from(t.line_hi[off9 + m][d]);
            rvb += lo * wr_up + hi * wr_dn;
            rvw += hi * wr_up + lo * wr_dn;
            rh += f64::from(t.line9_both[m][d]) * wr_h;
        }
        hand_lance_b_w[m] = lb;
        hand_lance_w_w[m] = lw;
        hand_rook_v_b_w[m] = rvb;
        hand_rook_v_w_w[m] = rvw;
        hand_rook_h_w[m] = rh;
    }

    let mut hand_bishop_bs_b_w = Box::new([0.0f64; LINE_LUT_LEN]);
    let mut hand_bishop_bs_w_w = Box::new([0.0f64; LINE_LUT_LEN]);
    for idx in 0..LINE_LUT_LEN {
        let mut bb = 0.0f64;
        let mut bw = 0.0f64;
        for d in 0..8 {
            let wb_up = f64::from(w[t.hand_bishop_base + 2 * d]);
            let wb_dn = f64::from(w[t.hand_bishop_base + 2 * d + 1]);
            let lo = f64::from(t.line_lo[idx][d]);
            let hi = f64::from(t.line_hi[idx][d]);
            bb += lo * wb_up + hi * wb_dn;
            bw += hi * wb_up + lo * wb_dn;
        }
        hand_bishop_bs_b_w[idx] = bb;
        hand_bishop_bs_w_w[idx] = bw;
    }

    let mut hand_step_dirs_w = [[[(0.0f64, Bitboard::EMPTY); 6]; 4]; 2];
    for (ci, dst_c) in hand_step_dirs_w.iter_mut().enumerate() {
        for (ki, dst_k) in dst_c.iter_mut().enumerate() {
            let len = t.hand_step_len[ci][ki];
            for (dst_d, &(at, bb)) in dst_k.iter_mut().zip(&t.hand_step_dirs[ci][ki][..len]) {
                *dst_d = (f64::from(w[at as usize]), bb);
            }
        }
    }

    MobilityEvalTables {
        board_lance_prefix,
        board_rook_up_prefix,
        board_rook_dn_prefix,
        board_rook_h_prefix,
        board_dragon_up_prefix,
        board_dragon_dn_prefix,
        board_dragon_h_prefix,
        board_bishop_up_prefix,
        board_bishop_dn_prefix,
        board_horse_up_prefix,
        board_horse_dn_prefix,
        ray_lo_hi,
        sq_diags,
        hand_lance_b_w,
        hand_lance_w_w,
        hand_rook_v_b_w,
        hand_rook_v_w_w,
        hand_rook_h_w,
        hand_bishop_bs_b_w,
        hand_bishop_bs_w_w,
        hand_step_dirs_w,
    }
}

#[cfg(feature = "hce_mobility_107_57")]
static MOB_EVAL: LazyLock<MobilityEvalTables> = LazyLock::new(build_mobility_eval_tables);

/// Direct fused mobility evaluation: accumulates pre-weighted `f64` terms directly
/// from bitboard popcounts and 1D line LUTs without materializing `[i32; 164]` or
/// running slider attack bitboard loops.
#[cfg(feature = "hce_mobility_107_57")]
fn evaluate_mobility_fast(pos: &Position) -> f64 {
    let t = &*TABLES;
    let e = &*MOB_EVAL;
    let w = &weights::WEIGHTS;
    let board = pos.board();
    let occ = board.occupied();
    let [p0, p1] = occ.lanes();

    let file_occ: [usize; 9] = [
        (p0 & 0x1ff) as usize,
        ((p0 >> 9) & 0x1ff) as usize,
        ((p0 >> 18) & 0x1ff) as usize,
        ((p0 >> 27) & 0x1ff) as usize,
        ((p0 >> 36) & 0x1ff) as usize,
        ((p0 >> 45) & 0x1ff) as usize,
        ((p0 >> 54) & 0x1ff) as usize,
        (p1 & 0x1ff) as usize,
        ((p1 >> 9) & 0x1ff) as usize,
    ];
    let off9 = line_len_offset(9);

    let mut sum = 0.0f64;

    // 1. Board step pieces
    let bp = board.pieces_pattern(Color::Black, pat::PAWN);
    let wp = board.pieces_pattern(Color::White, pat::PAWN);
    sum += f64::from(w[0])
        * f64::from((bp & t.not_r0).popcount() as i32 - (wp & t.not_r8).popcount() as i32);

    let bn = board.pieces_pattern(Color::Black, pat::KNIGHT);
    let wn = board.pieces_pattern(Color::White, pat::KNIGHT);
    sum += f64::from(w[9])
        * f64::from(
            ((bn & t.not_r01_f0).popcount() + (bn & t.not_r01_f8).popcount()) as i32
                - ((wn & t.not_r78_f0).popcount() + (wn & t.not_r78_f8).popcount()) as i32,
        );

    let bs = board.pieces_pattern(Color::Black, pat::SILVER);
    let ws = board.pieces_pattern(Color::White, pat::SILVER);
    sum += f64::from(w[10])
        * f64::from((bs & t.not_r0).popcount() as i32 - (ws & t.not_r8).popcount() as i32);
    sum += f64::from(w[11])
        * f64::from(
            ((bs & t.not_r0_f0).popcount() + (bs & t.not_r0_f8).popcount()) as i32
                - ((ws & t.not_r8_f0).popcount() + (ws & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[12])
        * f64::from(
            ((bs & t.not_r8_f0).popcount() + (bs & t.not_r8_f8).popcount()) as i32
                - ((ws & t.not_r0_f0).popcount() + (ws & t.not_r0_f8).popcount()) as i32,
        );

    let bg = board.pieces_pattern(Color::Black, pat::GOLD);
    let wg = board.pieces_pattern(Color::White, pat::GOLD);
    sum += f64::from(w[13])
        * f64::from((bg & t.not_r0).popcount() as i32 - (wg & t.not_r8).popcount() as i32);
    sum += f64::from(w[14])
        * f64::from(
            ((bg & t.not_r0_f0).popcount() + (bg & t.not_r0_f8).popcount()) as i32
                - ((wg & t.not_r8_f0).popcount() + (wg & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[15])
        * f64::from(
            ((bg & t.not_f0).popcount() + (bg & t.not_f8).popcount()) as i32
                - ((wg & t.not_f0).popcount() + (wg & t.not_f8).popcount()) as i32,
        );
    sum += f64::from(w[16])
        * f64::from((bg & t.not_r8).popcount() as i32 - (wg & t.not_r0).popcount() as i32);

    let bk = board.pieces_pattern(Color::Black, pat::KING);
    let wk = board.pieces_pattern(Color::White, pat::KING);
    sum += f64::from(w[17])
        * f64::from((bk & t.not_r0).popcount() as i32 - (wk & t.not_r8).popcount() as i32);
    sum += f64::from(w[18])
        * f64::from(
            ((bk & t.not_r0_f0).popcount() + (bk & t.not_r0_f8).popcount()) as i32
                - ((wk & t.not_r8_f0).popcount() + (wk & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[19])
        * f64::from(
            ((bk & t.not_f0).popcount() + (bk & t.not_f8).popcount()) as i32
                - ((wk & t.not_f0).popcount() + (wk & t.not_f8).popcount()) as i32,
        );
    sum += f64::from(w[20])
        * f64::from(
            ((bk & t.not_r8_f0).popcount() + (bk & t.not_r8_f8).popcount()) as i32
                - ((wk & t.not_r0_f0).popcount() + (wk & t.not_r0_f8).popcount()) as i32,
        );
    sum += f64::from(w[21])
        * f64::from((bk & t.not_r8).popcount() as i32 - (wk & t.not_r0).popcount() as i32);

    // 2. Board sliders via O(1) 1D ray-length lookups (zero attack-bitboard loops)
    for sq in board.pieces_pattern(Color::Black, pat::LANCE).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let k = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]].0 as usize;
        sum += e.board_lance_prefix[k];
    }
    for sq in board.pieces_pattern(Color::White, pat::LANCE).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let k = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]].1 as usize;
        sum -= e.board_lance_prefix[k];
    }

    for sq in board.pieces_pattern(Color::Black, pat::ROOK).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let (ku, kd) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
        let rm = rank_occ_9(p0, p1, r as u32);
        let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
        sum += e.board_rook_up_prefix[ku as usize]
            + e.board_rook_dn_prefix[kd as usize]
            + e.board_rook_h_prefix[kl as usize]
            + e.board_rook_h_prefix[kr as usize];
    }
    for sq in board.pieces_pattern(Color::White, pat::ROOK).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let (kd, ku) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
        let rm = rank_occ_9(p0, p1, r as u32);
        let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
        sum -= e.board_rook_up_prefix[ku as usize]
            + e.board_rook_dn_prefix[kd as usize]
            + e.board_rook_h_prefix[kl as usize]
            + e.board_rook_h_prefix[kr as usize];
    }

    let b_dragon = board.pieces_pattern(Color::Black, pat::DRAGON);
    let w_dragon = board.pieces_pattern(Color::White, pat::DRAGON);
    if !(b_dragon | w_dragon).is_empty() {
        sum += f64::from(w[105])
            * f64::from(
                ((b_dragon & t.not_r0_f0).popcount() + (b_dragon & t.not_r0_f8).popcount()) as i32
                    - ((w_dragon & t.not_r8_f0).popcount() + (w_dragon & t.not_r8_f8).popcount())
                        as i32,
            );
        sum += f64::from(w[106])
            * f64::from(
                ((b_dragon & t.not_r8_f0).popcount() + (b_dragon & t.not_r8_f8).popcount()) as i32
                    - ((w_dragon & t.not_r0_f0).popcount() + (w_dragon & t.not_r0_f8).popcount())
                        as i32,
            );
        for sq in b_dragon.squares() {
            let (f, r) = (sq.file() as usize, sq.rank() as usize);
            let (ku, kd) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
            let rm = rank_occ_9(p0, p1, r as u32);
            let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
            sum += e.board_dragon_up_prefix[ku as usize]
                + e.board_dragon_dn_prefix[kd as usize]
                + e.board_dragon_h_prefix[kl as usize]
                + e.board_dragon_h_prefix[kr as usize];
        }
        for sq in w_dragon.squares() {
            let (f, r) = (sq.file() as usize, sq.rank() as usize);
            let (kd, ku) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
            let rm = rank_occ_9(p0, p1, r as u32);
            let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
            sum -= e.board_dragon_up_prefix[ku as usize]
                + e.board_dragon_dn_prefix[kd as usize]
                + e.board_dragon_h_prefix[kl as usize]
                + e.board_dragon_h_prefix[kr as usize];
        }
    }

    let diag_ray_score =
        |sq: Square, is_black: bool, up_pre: &[f64; 9], dn_pre: &[f64; 9]| -> f64 {
            let (bs_i, bs_pos, fs_i, fs_pos) = e.sq_diags[sq.index() as usize];
            let mut s = 0.0f64;
            if bs_i != 0xff {
                let spec = &t.diags[bs_i as usize];
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                let (lo, hi) = e.ray_lo_hi[bs_pos as usize * LINE_LUT_LEN + idx];
                if is_black {
                    s += up_pre[lo as usize] + dn_pre[hi as usize];
                } else {
                    s += up_pre[hi as usize] + dn_pre[lo as usize];
                }
            }
            if fs_i != 0xff {
                let spec = &t.diags[fs_i as usize];
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                let (lo, hi) = e.ray_lo_hi[fs_pos as usize * LINE_LUT_LEN + idx];
                if is_black {
                    s += up_pre[hi as usize] + dn_pre[lo as usize];
                } else {
                    s += up_pre[lo as usize] + dn_pre[hi as usize];
                }
            }
            s
        };

    for sq in board.pieces_pattern(Color::Black, pat::BISHOP).squares() {
        sum += diag_ray_score(
            sq,
            true,
            &e.board_bishop_up_prefix,
            &e.board_bishop_dn_prefix,
        );
    }
    for sq in board.pieces_pattern(Color::White, pat::BISHOP).squares() {
        sum -= diag_ray_score(
            sq,
            false,
            &e.board_bishop_up_prefix,
            &e.board_bishop_dn_prefix,
        );
    }

    let b_horse = board.pieces_pattern(Color::Black, pat::HORSE);
    let w_horse = board.pieces_pattern(Color::White, pat::HORSE);
    if !(b_horse | w_horse).is_empty() {
        sum += f64::from(w[78])
            * f64::from(
                (b_horse & t.not_r0).popcount() as i32 - (w_horse & t.not_r8).popcount() as i32,
            );
        sum += f64::from(w[79])
            * f64::from(
                (b_horse & t.not_r8).popcount() as i32 - (w_horse & t.not_r0).popcount() as i32,
            );
        sum += f64::from(w[80])
            * f64::from(
                ((b_horse & t.not_f0).popcount() + (b_horse & t.not_f8).popcount()) as i32
                    - ((w_horse & t.not_f0).popcount() + (w_horse & t.not_f8).popcount()) as i32,
            );
        for sq in b_horse.squares() {
            sum += diag_ray_score(sq, true, &e.board_horse_up_prefix, &e.board_horse_dn_prefix);
        }
        for sq in w_horse.squares() {
            sum -= diag_ray_score(
                sq,
                false,
                &e.board_horse_up_prefix,
                &e.board_horse_dn_prefix,
            );
        }
    }

    // 3. Hand pieces
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    let empty = Bitboard::FULL.and_not(occ);

    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hands = [bh, wh];
    let pawn_bb = [bp, wp];
    for (ci, hand) in hands.iter().enumerate() {
        let sign = if ci == 0 { 1.0f64 } else { -1.0f64 };
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let count = hand.count(kind);
            if count == 0 {
                continue;
            }
            let mut legal = empty & t.hand_step_legal[ci][ki];
            if kind == PieceKind::Pawn {
                legal = legal.and_not(pawn_bb[ci].fill_files());
            }
            let len = t.hand_step_len[ci][ki];
            let mut sub = 0.0f64;
            for &(w_dir, valid_from) in &e.hand_step_dirs_w[ci][ki][..len] {
                sub += w_dir * f64::from((legal & valid_from).popcount());
            }
            sum += sign * f64::from(count) * sub;
        }
    }

    // 3b. Hand lance (9 f64 adds per held color)
    let bl_cnt = bh.count(PieceKind::Lance);
    if bl_cnt > 0 {
        let mut sub = 0.0f64;
        for &m in &file_occ {
            sub += e.hand_lance_b_w[m];
        }
        sum += f64::from(bl_cnt) * sub;
    }
    let wl_cnt = wh.count(PieceKind::Lance);
    if wl_cnt > 0 {
        let mut sub = 0.0f64;
        for &m in &file_occ {
            sub += e.hand_lance_w_w[m];
        }
        sum -= f64::from(wl_cnt) * sub;
    }

    // 3c. Hand rook (9 file + 9 rank f64 adds)
    let br_cnt = i32::from(bh.count(PieceKind::Rook));
    let wr_cnt = i32::from(wh.count(PieceKind::Rook));
    if (br_cnt | wr_cnt) != 0 {
        if br_cnt > 0 {
            let mut sub = 0.0f64;
            for &m in &file_occ {
                sub += e.hand_rook_v_b_w[m];
            }
            sum += f64::from(br_cnt) * sub;
        }
        if wr_cnt > 0 {
            let mut sub = 0.0f64;
            for &m in &file_occ {
                sub += e.hand_rook_v_w_w[m];
            }
            sum -= f64::from(wr_cnt) * sub;
        }
        let net_r = br_cnt - wr_cnt;
        if net_r != 0 {
            let mut sub = 0.0f64;
            for r in 0..9u32 {
                sub += e.hand_rook_h_w[rank_occ_9(p0, p1, r)];
            }
            sum += f64::from(net_r) * sub;
        }
    }

    // 3d. Hand bishop (30 diagonal f64 adds)
    let bb_cnt = i32::from(bh.count(PieceKind::Bishop));
    let wb_cnt = i32::from(wh.count(PieceKind::Bishop));
    if (bb_cnt | wb_cnt) != 0 {
        let mut sub_b = 0.0f64;
        let mut sub_w = 0.0f64;
        for spec in &t.diags {
            let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
            if spec.is_backslash {
                sub_b += e.hand_bishop_bs_b_w[idx];
                sub_w += e.hand_bishop_bs_w_w[idx];
            } else {
                sub_b += e.hand_bishop_bs_w_w[idx];
                sub_w += e.hand_bishop_bs_b_w[idx];
            }
        }
        sum += f64::from(bb_cnt) * sub_b - f64::from(wb_cnt) * sub_w;
    }

    sum
}

/// The dot product, from the side to move's point of view.
///
/// Summed in `f64` and truncated toward zero, as both C++ engines do, so that
/// the two agree on the last unit rather than nearly agreeing.
pub fn evaluate(net: &HceNetwork, pos: &Position) -> i32 {
    #[cfg(feature = "hce_material_17")]
    let sum = {
        let features = extract_material_i32(pos);
        let mut s = 0.0f64;
        for (w, f) in net.weights().iter().zip(features.iter()) {
            s += f64::from(*w) * f64::from(*f);
        }
        s
    };
    #[cfg(feature = "hce_mobility_107_57")]
    let sum = {
        let _ = net;
        evaluate_mobility_fast(pos).clamp(-MOBILITY_CLAMP, MOBILITY_CLAMP)
    };

    let score = sum as i32;
    match pos.side_to_move() {
        Color::Black => score,
        Color::White => -score,
    }
}

/// Static evaluation from an already-built accumulator.
pub fn evaluate_with(net: &HceNetwork, _acc: &Accumulator, pos: &Position) -> i32 {
    evaluate(net, pos)
}

/// What NNUE carries down the tree and this carries nothing in.
#[derive(Debug, Clone, Copy, Default)]
pub struct Accumulator;

impl Accumulator {
    pub fn new() -> Self {
        Accumulator
    }

    /// Rebuilds nothing.
    pub fn refresh(&mut self, _net: &HceNetwork, _pos: &Position) {}

    /// The accumulator for the position after `mv`, which is the same nothing.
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

/// Where NNUE keeps its king-bucket refresh cache.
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

#[cfg(all(test, feature = "hce_mobility_107_57"))]
mod tests {
    use super::*;
    use attic_state::parse_sfen;

    #[test]
    fn fast_mobility_eval_matches_exact_dot_on_golden_fixture() {
        let text = include_str!("../tests/data/hce-dump-v2.txt");
        let net = HceNetwork;
        let mut count = 0usize;
        for line in text.lines() {
            let Some(sfen) = line.strip_prefix("sfen ") else {
                continue;
            };
            let pos = parse_sfen(sfen.trim()).expect("valid sfen");
            let feats = extract_mobility_i32(&pos);
            let mut exact = 0.0f64;
            for (w, f) in net.weights().iter().zip(feats.iter()) {
                exact += f64::from(*w) * f64::from(*f);
            }
            let exact_score = exact.clamp(-MOBILITY_CLAMP, MOBILITY_CLAMP) as i32;
            let exact_stm = match pos.side_to_move() {
                Color::Black => exact_score,
                Color::White => -exact_score,
            };
            let fast_stm = evaluate(&net, &pos);
            assert_eq!(fast_stm, exact_stm, "mismatch on {sfen}");
            count += 1;
        }
        assert_eq!(count, 300);
    }
}
