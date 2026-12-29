//! Progress-bucket selection for the `progress8ek` and `progress8kpabs`
//! layer-stack modes.
//!
//! Stock SFNN-1536 picks its layer stack from the two kings' ranks
//! (`king3_by_king3`, nine buckets). The shape NAGISA V4 ships declares
//! `NNUE_SFNN_HAND_BUCKETS 1`, `NNUE_SFNN_KING_BUCKETS 1` and
//! `NNUE_SFNN_PROGRESS_BUCKETS 9`, which collapses `stack_index_for_nnue` to
//! the progress bucket alone — the kings' ranks never enter it.
//!
//! Buckets 0..=7 are a game-progress estimate in both modes. They part ways on
//! mutual entering-king positions, which have a different material and progress
//! profile from everything else:
//!
//! - `progress8ek` (NAGISA V4, 2304) trained them as their own stack, bucket 8.
//! - `progress8kpabs` (NAGISA V3, 1024) did not. V3 was trained with eight
//!   buckets, so it never looks for entering kings; those positions get the
//!   progress bucket like any other, and the ninth stack is in the file but
//!   nothing selects it. Sending them to bucket 8 anyway would evaluate them
//!   with weights that were never trained.
//!
//! The two rules are separate pure functions below, [`bucket_progress8ek`] and
//! [`bucket_progress8kpabs`], so that both are compiled and tested in every
//! build. [`ProgressParameters::bucket_index`] is the only place that chooses
//! between them, by the `sfnn_progress_ek` feature, rather than being split into
//! one method per mode.
//!
//! The coefficients live outside `nn.bin` (`NNUE_SFNN_PROGRESS_EXTERNAL 1`), in
//! a `progress.bin` alongside it: a raw `f64[81][1548]` with no header and no
//! bias, rounded to Q16 on load. That is also why `nn.bin`'s hash does not
//! cover them.
//!
//! Ported from `eval/nnue/evaluate_nnue.cpp` in the shielune tree
//! (`Progress::Parameters::{Value0To255, BucketIndex, BucketIndexWithEnteringKing}`
//! and `IsMutualEnteringKing`).

use std::path::Path;
use std::sync::OnceLock;

use attic_state::board::pat;
use attic_state::{Color, Piece, PieceKind, Position, Square};

#[cfg(test)]
use crate::features::board_plane;
use crate::features::{FE_END, HAND_KINDS, board_plane_const, from_persp, hand_plane};

/// Squares on the board — the first axis of the coefficient table.
const SQ_NB: usize = Square::COUNT;

/// Piece slots the progress sum walks. The reference iterates
/// `i < PIECE_NUMBER_KING`, i.e. all forty slots minus the two kings.
const PROGRESS_PIECE_SLOTS: usize = 38;

/// `BONA_PIECE_ZERO`, the code an empty piece slot carries. Absent pieces still
/// contribute `w[sq_k][0]` to the sum, so the padding is not a no-op.
const BONA_PIECE_ZERO: usize = 0;

/// How many distinct progress values `Value0To255` can return.
const PROGRESS_VALUE_COUNT: i64 = 256;

/// Layer stacks in a progress network's file. The last is the entering-king
/// stack under `progress8ek`; under `progress8kpabs` it is present and unused.
pub const PROGRESS_BUCKETS: usize = 9;

/// The buckets game progress alone is cut into, in both modes: every stack but
/// the last.
const PROGRESS_ONLY_BUCKETS: usize = PROGRESS_BUCKETS - 1;

/// Q16 fixed-point coefficients, `[square][bona_piece]`.
///
/// Boxed because the table is `81 * 1548 * 4` bytes and would otherwise be a
/// half-megabyte value moved by copy.
pub struct ProgressParameters {
    weights_q16: Box<[i32]>,
}

/// `board_plane` of every [`Piece::code`] in Black's frame (`[0]`, friend = Black) and in
/// White's (`[1]`); a king's entry is never read, the kings being masked off the board first.
const PIECE_PLANES: [[u16; Piece::CODES]; 2] = {
    let mut t = [[0u16; Piece::CODES]; 2];
    let mut code = 0;
    while code < Piece::CODES {
        let piece = Piece::from_code(code);
        if !matches!(piece.kind, PieceKind::King) {
            let black = matches!(piece.color, Color::Black);
            t[0][code] = board_plane_const(piece.kind, piece.promoted, black) as u16;
            t[1][code] = board_plane_const(piece.kind, piece.promoted, !black) as u16;
        }
        code += 1;
    }
    t
};

impl ProgressParameters {
    /// Number of coefficients in a `progress.bin`.
    pub const WEIGHT_COUNT: usize = SQ_NB * FE_END;

    /// Reads a `progress.bin`: `f64[81][1548]`, little-endian, no header.
    ///
    /// Each coefficient is `round(v * 65536)` clamped into `i32`, matching
    /// `Parameters::ReadExternalCoefficients`. A file whose length is not
    /// exactly `WEIGHT_COUNT * 8` is rejected rather than padded — a truncated
    /// table would silently shift every bucket.
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let want = Self::WEIGHT_COUNT * std::mem::size_of::<f64>();
        if bytes.len() != want {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{}: expected {want} bytes of f64[{SQ_NB}][{FE_END}], found {}",
                    path.display(),
                    bytes.len()
                ),
            ));
        }

        let mut weights = Vec::with_capacity(Self::WEIGHT_COUNT);
        let (chunks, _) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let raw = f64::from_le_bytes(*chunk);
            let scaled = (raw * 65536.0).round();
            weights.push(scaled.clamp(i32::MIN as f64, i32::MAX as f64) as i32);
        }

        Ok(ProgressParameters {
            weights_q16: weights.into_boxed_slice(),
        })
    }

    #[cfg(test)]
    fn weight(&self, sq: usize, bona: usize) -> i64 {
        debug_assert!(sq < SQ_NB && bona < FE_END);
        self.weights_q16[sq * FE_END + bona] as i64
    }

    /// The progress estimate, `0..=255`.
    ///
    /// `sum_q16` is the bias (always zero for an external table) plus one
    /// coefficient per non-king piece slot, taken from Black's king square in
    /// Black's frame and White's king square in White's frame.
    pub fn value_0_to_255(&self, pos: &Position) -> usize {
        let sq_bk = king_square(pos, Color::Black).index() as usize;
        // `Inv(sq_wk)` in the reference: White's king viewed from White.
        let sq_wk = from_persp(king_square(pos, Color::White), Color::White).index() as usize;

        let sum_q16 = self.sum_q16(pos, sq_bk, sq_wk);

        // How many thresholds the sum clears; the table is sorted ascending.
        thresholds_q16().partition_point(|&t| t <= sum_q16)
    }

    /// The coefficient sum [`Self::value_0_to_255`] compares against its
    /// thresholds.
    ///
    /// The same sum [`bona_pieces`] describes, taken without the two 38-slot
    /// arrays: addition does not care what order the slots come in, so each
    /// piece adds both frames' coefficients as it is found, walking the
    /// occupied squares rather than all eighty-one, and the slots the position
    /// leaves empty are added at the end as the `BONA_PIECE_ZERO` coefficient
    /// they would have carried. A position with more than 38 non-king pieces and
    /// held pieces cannot exist -- the pieces are forty, two of them kings --
    /// so that count never goes negative.
    #[inline]
    fn sum_q16(&self, pos: &Position, sq_bk: usize, sq_wk: usize) -> i64 {
        let board = pos.board();
        // The two rows every lookup lands in: Black's king square in Black's frame, White's in
        // White's. Sliced once so that each lookup below is one bounds-checked load.
        let row_b = &self.weights_q16[sq_bk * FE_END..][..FE_END];
        let row_w = &self.weights_q16[sq_wk * FE_END..][..FE_END];
        let kings = board.pieces_pattern(Color::Black, pat::KING)
            | board.pieces_pattern(Color::White, pat::KING);
        let pieces = board.occupied().and_not(kings);
        let mut slots = pieces.popcount() as usize;
        let mut sum_q16: i64 = 0;

        for sq in pieces.squares() {
            let Some(piece) = board.get(sq) else {
                continue;
            };
            let code = piece.code();
            let s = sq.index() as usize;
            // `from_persp(sq, Black)` is `sq`, `from_persp(sq, White)` is `80 - sq`.
            sum_q16 += row_b[PIECE_PLANES[0][code] as usize + s] as i64
                + row_w[PIECE_PLANES[1][code] as usize + (SQ_NB - 1 - s)] as i64;
        }

        for hand_color in [Color::Black, Color::White] {
            let hand = pos.hand(hand_color);
            for kind in HAND_KINDS {
                let held = hand.count(kind) as usize;
                if held == 0 {
                    continue;
                }
                let black_base = hand_plane(kind, hand_color == Color::Black);
                let white_base = hand_plane(kind, hand_color == Color::White);
                for i in 1..=held {
                    sum_q16 += row_b[black_base + i] as i64 + row_w[white_base + i] as i64;
                }
                slots += held;
            }
        }

        debug_assert!(slots <= PROGRESS_PIECE_SLOTS);
        let empty = (PROGRESS_PIECE_SLOTS - slots) as i64;
        sum_q16 + empty * (row_b[BONA_PIECE_ZERO] as i64 + row_w[BONA_PIECE_ZERO] as i64)
    }

    /// The progress bucket `0..8` of `pos` straight from its sum: progress `p` lands in bucket
    /// `p * 8 / 256 = p / 32`, and `p >= 32k` exactly when the sum clears threshold `32k - 1`,
    /// so seven comparisons give the bucket [`bucket_by_progress`] would take from
    /// [`Self::value_0_to_255`] without the binary search over all 255 thresholds.
    #[inline]
    fn progress_bucket8(&self, pos: &Position) -> usize {
        let sq_bk = king_square(pos, Color::Black).index() as usize;
        let sq_wk = from_persp(king_square(pos, Color::White), Color::White).index() as usize;
        bucket8_of_sum(self.sum_q16(pos, sq_bk, sq_wk))
    }

    /// The layer-stack index for `pos`.
    ///
    /// Under `sfnn_progress_ek` ([`bucket_progress8ek`]) mutual entering king
    /// takes the last stack outright and everything else is split across the
    /// remaining eight by progress. Otherwise ([`bucket_progress8kpabs`]) there
    /// is no entering-king case at all and progress alone decides.
    ///
    /// `cfg!` rather than `#[cfg]`: both arms stay compiled, and so type-checked
    /// and tested, in every build, and the dead one costs nothing.
    pub fn bucket_index(&self, pos: &Position) -> usize {
        if crate::types::ENTERING_KING_STACK {
            // The entering-king test comes first and the progress sum is only
            // taken when it fails: the sum is the expensive half.
            if is_mutual_entering_king(pos) {
                PROGRESS_BUCKETS - 1
            } else {
                self.progress_bucket8(pos)
            }
        } else {
            self.progress_bucket8(pos)
        }
    }
}

/// `Parameters::BucketIndex(pos, bucket_count)` once the progress is known:
/// `progress * bucket_count / 256`, clamped into `0..bucket_count`.
///
/// Both modes cut progress into [`PROGRESS_ONLY_BUCKETS`] buckets with this.
fn bucket_by_progress(progress: usize, bucket_count: usize) -> usize {
    let bucket = progress as i64 * bucket_count as i64 / PROGRESS_VALUE_COUNT;
    bucket.clamp(0, bucket_count as i64 - 1) as usize
}

/// The bucket of [`bucket_by_progress`]`(p, 8)` for the progress `p` that `sum_q16` gives,
/// from the seven thresholds that separate the buckets.
#[inline]
fn bucket8_of_sum(sum_q16: i64) -> usize {
    const _: () = assert!(PROGRESS_ONLY_BUCKETS == 8 && PROGRESS_VALUE_COUNT == 256);
    let bounds = bucket_thresholds_q16();
    bounds.iter().map(|&t| usize::from(t <= sum_q16)).sum()
}

/// `thresholds_q16()[32k - 1]` for `k = 1..8`: the sum at which progress reaches `32k`.
fn bucket_thresholds_q16() -> &'static [i64; PROGRESS_ONLY_BUCKETS - 1] {
    static BOUNDS: OnceLock<[i64; PROGRESS_ONLY_BUCKETS - 1]> = OnceLock::new();
    BOUNDS.get_or_init(|| {
        let t = thresholds_q16();
        std::array::from_fn(|k| t[32 * (k + 1) - 1])
    })
}

/// The layer-stack index under `progress8ek`.
///
/// Mutual entering king takes the last stack outright; everything else is
/// split across the remaining eight by progress. `progress` is a closure so
/// that an entering-king position, which never needs it, does not pay for the
/// sum.
pub fn bucket_progress8ek(mutual_entering_king: bool, progress: impl FnOnce() -> usize) -> usize {
    if mutual_entering_king {
        return PROGRESS_BUCKETS - 1;
    }
    bucket_by_progress(progress(), PROGRESS_ONLY_BUCKETS)
}

/// The layer-stack index under `progress8kpabs`.
///
/// Progress alone, in `0..=7`. Whether the kings have entered each other's camp
/// is not asked, and the ninth stack is never returned.
pub fn bucket_progress8kpabs(progress: usize) -> usize {
    bucket_by_progress(progress, PROGRESS_ONLY_BUCKETS)
}

/// Both kings past the middle rank, in opposite directions.
///
/// Ranks are zero-based here, so the reference's `RANK_5` is rank index 4.
fn is_mutual_entering_king(pos: &Position) -> bool {
    let black = king_square(pos, Color::Black).rank() as usize;
    let white = king_square(pos, Color::White).rank() as usize;
    black <= 4 && white >= 4
}

/// The `piece_list_fb` / `piece_list_fw` equivalent: one BonaPiece code per
/// non-king slot, in `perspective`'s frame.
///
/// This is deliberately *not* [`crate::features::active_features`]. That one
/// mirrors the whole position into files 1–5 and folds both kings into a shared
/// plane, because its output indexes a `45 * 1629` feature space. The progress
/// table is `81 * 1548` and never mirrors, so only the plane arithmetic is
/// shared.
#[cfg(test)]
fn bona_pieces(pos: &Position, perspective: Color, out: &mut [usize; PROGRESS_PIECE_SLOTS]) {
    let mut n = 0;

    for index in 0..Square::COUNT as u8 {
        let sq = Square::from_index(index).expect("index < Square::COUNT is valid");
        let Some(piece) = pos.board().get(sq) else {
            continue;
        };
        if piece.kind == PieceKind::King {
            continue;
        }
        let is_friend = piece.color == perspective;
        let sq_code = from_persp(sq, perspective).index() as usize;
        out[n] = board_plane(piece.kind, piece.promoted, is_friend) + sq_code;
        n += 1;
    }

    for hand_color in [Color::Black, Color::White] {
        let is_friend = hand_color == perspective;
        let hand = pos.hand(hand_color);
        for kind in HAND_KINDS {
            let base = hand_plane(kind, is_friend);
            for i in 1..=hand.count(kind) as usize {
                out[n] = base + i;
                n += 1;
            }
        }
    }

    // Remaining slots keep BONA_PIECE_ZERO from the caller's initialiser.
    debug_assert!(n <= PROGRESS_PIECE_SLOTS);
}

fn king_square(pos: &Position, color: Color) -> Square {
    pos.king_square(color)
        .expect("every position fed to the evaluator has both kings")
}

/// `log(p / (1 - p)) * 65536` for `p = i/256`, `i` in `1..256`, ascending.
///
/// Built once: 255 `f64` logs per call would otherwise sit in the search's hot
/// path.
fn thresholds_q16() -> &'static [i64; 255] {
    static THRESHOLDS: OnceLock<[i64; 255]> = OnceLock::new();
    THRESHOLDS.get_or_init(|| {
        let mut table = [0i64; 255];
        for (slot, i) in table.iter_mut().zip(1..PROGRESS_VALUE_COUNT) {
            let p = i as f64 / PROGRESS_VALUE_COUNT as f64;
            let scaled = (p / (1.0 - p)).ln() * 65536.0;
            *slot = scaled.round().clamp(i64::MIN as f64, i64::MAX as f64) as i64;
        }
        table
    })
}

/// The process-wide coefficient table, installed once at startup.
static PARAMETERS: OnceLock<ProgressParameters> = OnceLock::new();

/// Installs the table read from `path`. Later calls are ignored, matching the
/// reference's load-once behaviour.
pub fn load_parameters(path: &Path) -> std::io::Result<()> {
    let params = ProgressParameters::load(path)?;
    let _ = PARAMETERS.set(params);
    Ok(())
}

/// The installed table, if [`load_parameters`] has run.
pub fn parameters() -> Option<&'static ProgressParameters> {
    PARAMETERS.get()
}

/// The layer-stack index for `pos`.
///
/// Falls back to bucket 0 when no table is installed: a caller that forgot to
/// load `progress.bin` gets one consistent stack rather than a panic mid-search,
/// and [`parameters`] tells it apart from a real bucket 0.
pub fn bucket_index(pos: &Position) -> usize {
    parameters().map_or(0, |p| p.bucket_index(pos))
}

/// [`bucket_index`] for a file without the entering-king stack: progress alone decides.
#[cfg(all(feature = "embedded", feature = "sfnn_progress_ek"))]
pub(crate) fn bucket_index_without_ninth(pos: &Position) -> usize {
    parameters().map_or(0, |p| p.progress_bucket8(pos))
}

#[cfg(test)]
mod tests;
