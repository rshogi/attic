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

use attic_state::board::pat;
use attic_state::{Bitboard, Color, Move, PieceKind, Position};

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

#[path = "hce_index_tables.rs"]
mod hce_index_tables;
#[path = "hce_line_luts.rs"]
mod hce_line_luts;
#[path = "hce_mobility.rs"]
mod hce_mobility;
pub use hce_mobility::extract_mobility;
#[cfg(all(test, feature = "hce_mobility_107_57"))]
use hce_mobility::extract_mobility_i32;
#[cfg(feature = "hce_mobility_107_57")]
#[path = "hce_fast_eval.rs"]
mod hce_fast_eval;
#[cfg(feature = "hce_mobility_107_57")]
#[path = "hce_fast_tables.rs"]
mod hce_fast_tables;
#[cfg(feature = "hce_mobility_107_57")]
use hce_fast_eval::evaluate_mobility_fast;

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
