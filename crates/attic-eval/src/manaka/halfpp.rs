//! `halfpp`: an hm pair table that is not read for a pair of the other side's pieces.
//!
//! A frame reads a pair `{a, b}` unless both pieces are the other side's, which is what HalfKP does with
//! the king and what makes the table half the size it was: the pair of two white pieces is read by the
//! white frame, not by the black one, and the pair of two black pieces by the black frame, not the white
//! one. A pair of one of each is read by both. The head sees both frames, so each unordered pair is still
//! seen once at least.
//!
//! The file is unchanged. A row that only a skipped read would use (both tokens the frame's `theirs`) is
//! never read, so a net trained with those rows at zero, or a net with them zeroed, evaluates here as it
//! does in the full kernel. How close depends on the mode:
//!
//! - [`HalfMode::Blend`] gives the full kernel's bits. A skipped read adds a zero chunk, and the rows that
//!   are read go into the same two totals in the same order.
//! - [`HalfMode::Lists`] and [`HalfMode::Split`] add the same rows in a different grouping: the pairs with
//!   the other side's pieces first, then the pairs with the token's own side, each alternating between two
//!   totals. Float addition does not reassociate, so these agree with the full kernel up to rounding, not
//!   to the bit. With partners `[+65504 mixed, −65504 mixed, 2⁻¹² same]`, the interleaved order of the full
//!   kernel gives 0 and the grouped order gives 2⁻¹². The two agree with each other to the bit
//!   (`totals_scalar` has their order).
//!
//! The layout is what the saving is made of. A pair of the same side needs one frame's sixteen channels,
//! and the pair of the two white pieces `{a, b}` is the pair of the two black pieces `{ωa, ωb}` read by the
//! other frame (`ω`, `other_frame`), so the two share a block:
//!
//! - **S**, for each pair of the frame's own pieces (1,172 tokens, 686,206 pairs): one block of two rows
//!   of sixteen halves, the row as it is and the row at the reflected tokens (`mirror_row`). 64 bytes.
//! - **M**, for each pair of one own and one other piece (1,172 × 1,172): the block `quad` holds for it,
//!   the main table's row `{a, b}` (black channels, then white) and its row `{m(a), m(b)}`. 128 bytes.
//!
//! 220 MB against the 351 MB the blocks of `quad` take. A frame that does not read a pair is pointed at
//! thirty-two zero bytes after the tables, which is one cache line the loads hit every time, so that the
//! kernel has no branch on whose pair it is.
//!
//! [`HalfMode::Split`] holds S square instead: a block for each ordered pair of distinct own tokens, each
//! unordered pair twice, at `(x · 1,172 + y) · 64`. An offset is then a product with no triangle to index,
//! and there is no zero chunk, since a frame that does not read a pair has no list to read it from. 264 MB:
//! M's 176 MB and S's 88 MB. A triangular S of 220 MB was measured slower, at about 1.385 M against
//! 1.402 M nodes per second.
//!
//! This file builds the tables; the kernels of [`HalfMode::Blend`] and [`HalfMode::Lists`] are in
//! `blend_lists.rs`, and the lists by owner and the kernel of [`HalfMode::Split`] in `split.rs`.

use crate::Aligned64;
use crate::tokens::{FeatureIndex, mirror_row, other_frame};

use super::pair::pair_row;
use super::pair_table::ROW;
use super::{PAIR, PAIR_ROWS, TOKENS};

mod blend_lists;
mod split;
#[cfg(test)]
mod tests;

pub(super) use split::{Split, SplitTable};

const _: () = assert!(PAIR == 16, "halfpp is written for sixteen channels");
const _: () = assert!(TOKENS == 2344, "halfpp is written for the token space");

/// Tokens a side owns: fourteen kinds on 81 squares, and its 38 hand slots.
const OWN: usize = 14 * 81 + 38;

/// First row of the hand tokens (`tokens.rs`'s `BOARD_ROWS`).
const BOARD: usize = 14 * 2 * 81;

/// Pairs of two of a side's own pieces.
const S_ROWS: usize = OWN * (OWN - 1) / 2;

/// Pairs of one of each.
const M_ROWS: usize = OWN * OWN;

/// Bytes of a block of S (an unfolded row and a folded one, sixteen halves each) and of M.
const S_BYTES: usize = 2 * PAIR * 2;
const M_BYTES: usize = 2 * ROW * 2;

/// Where each table starts, and the zero chunk, in bytes from the start of the blocks.
const S_AT: usize = M_ROWS * M_BYTES;
const ZERO_AT: usize = S_AT + S_ROWS * S_BYTES;

/// The bytes the loads of one frame read at a time: sixteen halves.
const CHUNK: usize = PAIR * 2;

const _: () = assert!(
    ZERO_AT + 2 * CHUNK < u32::MAX as usize,
    "an offset fits a u32"
);
const _: () = assert!(OWN * 2 == TOKENS, "two sides own the tokens");

/// Whether a token is the other side's (`theirs` in the black frame's numbering) and its number among
/// the first side's tokens, which is the token itself if it is the first side's and its turn to the other
/// frame if not: the board kind and square, or the hand slot, as `kw` packs them (`w` at bit 16).
const KW: [u32; TOKENS] = {
    let mut table = [0u32; TOKENS];
    let mut token = 0;
    while token < TOKENS {
        let (white, own) = if token < BOARD {
            let (class, square) = (token / 81, token % 81);
            let (kind, theirs) = (class / 2, class % 2);
            // A token of the other side is read as its turn to the other frame: the same kind on the square
            // across the board.
            (
                theirs,
                kind * 81 + if theirs == 1 { 80 - square } else { square },
            )
        } else {
            let (theirs, slot) = ((token - BOARD) / 38, (token - BOARD) % 38);
            (theirs, 14 * 81 + slot)
        };
        table[token] = (white as u32) << 16 | own as u32;
        token += 1;
    }
    table
};

/// The token of the first side's that `KW`'s number names.
fn first_side_token(own: usize) -> FeatureIndex {
    if own < 14 * 81 {
        let (kind, square) = (own / 81, own % 81);
        ((kind * 2) * 81 + square) as FeatureIndex
    } else {
        (BOARD + own - 14 * 81) as FeatureIndex
    }
}

/// Whether a token is the other side's.
#[inline]
#[cfg(test)]
fn is_white(token: FeatureIndex) -> bool {
    KW[token as usize] >> 16 != 0
}

/// How a touch tells the pairs of the token's side from the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalfMode {
    /// One loop over the others, with a zero chunk read by the frame that skips a pair (`ATTIC_SYNN_HALFPP=1`).
    Blend,
    /// The others sorted into two lists at every touch (`=2`).
    Lists,
    /// The accumulator keeps the others in two lists already, by owner, as the byte offsets the kernel reads
    /// at ([`Split`]), so that a touch does no arithmetic on them at all (`=3`). S is held square, each pair
    /// twice, so that its offset too is a sum and not a triangle's index.
    Split,
}

/// Bytes of S held square, `OWN × OWN` blocks.
const S_SQUARE_BYTES: usize = OWN * OWN * S_BYTES;

/// The tables.
#[derive(Debug)]
pub(super) struct HalfPairs {
    mode: HalfMode,
    /// Halves from `at` that the tables take.
    len: usize,
    q: Aligned64<u16>,
    /// Where the blocks start in `q`, in halves: 128-byte aligned, so that a block of M is two whole lines.
    at: usize,
}

/// `at` so that `buffer[at..]` is on a 128-byte boundary: 0 or one line of halves in.
fn block_start(buffer: &[u16]) -> usize {
    let misaligned = (buffer.as_ptr() as usize) % 128;
    (128 - misaligned) % 128 / std::mem::size_of::<u16>()
}

impl HalfPairs {
    /// The tables from the main table `halves` (`[PAIR_ROWS][ROW]`: for each pair as the black frame
    /// numbers it, the row of the file and then the row of its turn to the other frame).
    pub(super) fn build(halves: &[u16], mode: HalfMode) -> HalfPairs {
        assert_eq!(halves.len(), PAIR_ROWS * ROW);
        let len = match mode {
            HalfMode::Split => (S_AT + S_SQUARE_BYTES) / 2,
            _ => (ZERO_AT + 2 * CHUNK) / 2,
        };
        let mut q = Aligned64::<u16>::zeroed(len + 64);
        let at = block_start(&q);
        let row_of = |a: FeatureIndex, b: FeatureIndex| pair_row(a, b) * ROW;
        for kx in 0..OWN {
            let x = first_side_token(kx);
            // The other side's token whose turn to the other frame is `ky`'s.
            for ky in 0..OWN {
                let y = other_frame(first_side_token(ky));
                let block = (at * 2 + (kx * OWN + ky) * M_BYTES) / 2;
                let (first, second) = q[block..block + 2 * ROW].split_at_mut(ROW);
                let direct = row_of(x, y);
                let reflected = row_of(mirror_row(x), mirror_row(y));
                first.copy_from_slice(&halves[direct..direct + ROW]);
                second.copy_from_slice(&halves[reflected..reflected + ROW]);
            }
        }
        if mode == HalfMode::Split {
            for kx in 0..OWN {
                let x = first_side_token(kx);
                for ky in 0..OWN {
                    if kx == ky {
                        continue;
                    }
                    let y = first_side_token(ky);
                    let block = (at * 2 + S_AT + (kx * OWN + ky) * S_BYTES) / 2;
                    let direct = row_of(x, y);
                    let reflected = row_of(mirror_row(x), mirror_row(y));
                    q[block..block + PAIR].copy_from_slice(&halves[direct..direct + PAIR]);
                    q[block + PAIR..block + 2 * PAIR]
                        .copy_from_slice(&halves[reflected..reflected + PAIR]);
                }
            }
            return HalfPairs { mode, len, q, at };
        }
        let mut s = 0;
        for kx in 0..OWN {
            let x = first_side_token(kx);
            for ky in kx + 1..OWN {
                let y = first_side_token(ky);
                let block = (at * 2 + S_AT + s * S_BYTES) / 2;
                let direct = row_of(x, y);
                let reflected = row_of(mirror_row(x), mirror_row(y));
                q[block..block + PAIR].copy_from_slice(&halves[direct..direct + PAIR]);
                q[block + PAIR..block + 2 * PAIR]
                    .copy_from_slice(&halves[reflected..reflected + PAIR]);
                s += 1;
            }
        }
        assert_eq!(s, S_ROWS);
        HalfPairs { mode, len, q, at }
    }

    /// A second copy, for another NUMA node.
    pub(super) fn replicate(&self) -> HalfPairs {
        let q = Aligned64::from_slice(&self.q);
        let at = block_start(&q);
        let len = self.len;
        let mut copied = HalfPairs {
            mode: self.mode,
            len,
            q,
            at,
        };
        if at != self.at {
            copied.q[at..at + len].copy_from_slice(&self.q[self.at..self.at + len]);
        }
        copied
    }

    /// The tables as halves, from the first block.
    fn blocks(&self) -> &[u16] {
        &self.q[self.at..self.at + self.len]
    }

    /// Whether the accumulator is to keep a [`Split`] and touch through [`SplitTable`].
    pub(super) fn is_split(&self) -> bool {
        self.mode == HalfMode::Split
    }

    /// The tables as [`HalfMode::Split`] reads them, if they were built for it.
    ///
    /// The offsets the split kernel takes from a list are inside the tables only if S is the square one: a
    /// list built against a split table and touched against a table of another mode would read past the end,
    /// and a caller with safe code can do that (a refresh against one network, a derive against another). So
    /// the mode is checked here, once for each derive or rebuild that takes the tables, and [`SplitTable`]
    /// carries the check to every touch.
    #[inline]
    pub(super) fn as_split(&self) -> Option<SplitTable<'_>> {
        self.is_split().then(|| SplitTable(self.blocks()))
    }

    /// The pair totals of `token` against `others`, as `quad_totals` gives them, with the reads a frame
    /// does not make left out: black's channels first, then white's.
    #[inline]
    pub(super) fn totals(
        &self,
        token: FeatureIndex,
        others: &[FeatureIndex],
        folded: [bool; 2],
    ) -> [f32; ROW] {
        // SAFETY: this module is compiled only for a build that enables AVX2 and F16C for the CPU it runs on.
        unsafe {
            match self.mode {
                HalfMode::Blend => {
                    blend_lists::totals_avx2_blend(self.blocks(), token, others, folded)
                }
                HalfMode::Lists => blend_lists::totals_avx2(self.blocks(), token, others, folded),
                HalfMode::Split => {
                    let split = Split::from_tokens(others);
                    SplitTable(self.blocks()).totals(token, &split, folded, [true, true])
                }
            }
        }
    }
}
