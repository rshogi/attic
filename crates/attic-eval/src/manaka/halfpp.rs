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

use std::arch::x86_64::*;

use crate::Aligned64;
use crate::tokens::{FeatureIndex, MAX_ACTIVE_FEATURES, mirror_row, other_frame};

use super::pair::pair_row;
use super::pair_table::ROW;
use super::{PAIR, PAIR_ROWS, TOKENS};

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
pub(super) fn is_white(token: FeatureIndex) -> bool {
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
                HalfMode::Blend => totals_avx2_blend(self.blocks(), token, others, folded),
                HalfMode::Lists => totals_avx2(self.blocks(), token, others, folded),
                HalfMode::Split => {
                    let split = Split::from_tokens(others);
                    SplitTable(self.blocks()).totals(token, &split, folded, [true, true])
                }
            }
        }
    }
}

/// Tables built for [`HalfMode::Split`], as [`HalfPairs::as_split`] gives them: only it makes one, so a
/// `SplitTable` is one whose S is square.
#[derive(Clone, Copy)]
pub(super) struct SplitTable<'a>(&'a [u16]);

impl SplitTable<'_> {
    /// The pair totals of `token` against the tokens `split` holds, in the frames `update` names (the others'
    /// channels are zero): the pairs of the other side's pieces into both frames and then the pairs of the
    /// token's own side into its own frame, each in two totals in turn, as [`totals_scalar`] has them.
    #[inline]
    pub(super) fn totals(
        self,
        token: FeatureIndex,
        split: &Split,
        folded: [bool; 2],
        update: [bool; 2],
    ) -> [f32; ROW] {
        let base = self.0.as_ptr().cast::<u8>();
        // SAFETY: this module is compiled only for a build that enables AVX2 and F16C; the tables are split
        // ones (only `as_split` makes a `SplitTable`), and every offset a list holds is a block of M or of S
        // inside them (see `Split`).
        unsafe {
            match update {
                [true, true] => split_avx2::<true, true>(base, token, split, folded),
                [true, false] => split_avx2::<true, false>(base, token, split, folded),
                [false, true] => split_avx2::<false, true>(base, token, split, folded),
                [false, false] => [0.0; ROW],
            }
        }
    }
}

/// Where in the blocks (in bytes) a frame's chunk of sixteen halves for the pair `{token, other}` is.
/// `frame` is 0 for black.
#[cfg(test)]
fn chunk_at(token: FeatureIndex, other: FeatureIndex, frame: usize, fold: bool) -> usize {
    let (kt, ko) = (
        (KW[token as usize] & 0xFFFF) as usize,
        (KW[other as usize] & 0xFFFF) as usize,
    );
    let (wt, wo) = (is_white(token), is_white(other));
    let fold = usize::from(fold);
    if wt != wo {
        // One of each: the block of M of the pair with the first side's token first.
        let (x, y) = if wt { (ko, kt) } else { (kt, ko) };
        (x * OWN + y) * M_BYTES + fold * ROW * 2 + frame * CHUNK
    } else if usize::from(wt) == frame {
        let (lo, hi) = (kt.min(ko), kt.max(ko));
        S_AT + (lo * (2 * OWN - 1 - lo) / 2 + (hi - lo - 1)) * S_BYTES + fold * CHUNK
    } else {
        ZERO_AT
    }
}

/// [`HalfPairs::totals`] one half at a time, from the same blocks: the reference the AVX2 path is held to.
/// The pairs of one of each go to two totals in turn, then the pairs of the token's side to two more, which
/// are added to the frame that reads them last.
#[cfg(test)]
pub(super) fn totals_scalar(
    blocks: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    use super::reader::half_to_f32;

    let wt = usize::from(is_white(token));
    let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
    let (mut same_even, mut same_odd) = ([0.0f32; PAIR], [0.0f32; PAIR]);
    let (mut opposite, mut alike) = (0, 0);
    for &other in others {
        if is_white(other) == is_white(token) {
            let total = if alike % 2 == 0 {
                &mut same_even
            } else {
                &mut same_odd
            };
            alike += 1;
            let at = chunk_at(token, other, wt, folded[wt]) / 2;
            for (channel, &half) in blocks[at..at + PAIR].iter().enumerate() {
                total[channel] += half_to_f32(half).expect("the reader found every half finite");
            }
        } else {
            let total = if opposite % 2 == 0 {
                &mut even
            } else {
                &mut odd
            };
            opposite += 1;
            for frame in 0..2 {
                let at = chunk_at(token, other, frame, folded[frame]) / 2;
                for (channel, &half) in blocks[at..at + PAIR].iter().enumerate() {
                    total[frame * PAIR + channel] +=
                        half_to_f32(half).expect("the reader found every half finite");
                }
            }
        }
    }
    let mut out: [f32; ROW] = std::array::from_fn(|slot| even[slot] + odd[slot]);
    for channel in 0..PAIR {
        out[wt * PAIR + channel] += same_even[channel] + same_odd[channel];
    }
    out
}

/// What [`offsets`] finds for each of the others: where its chunks are, and which loop reads it.
struct Offsets {
    /// The pair with an other of the same side as the token: its block of S, at the fold of the one frame
    /// that reads it.
    same: [u32; 48],
    /// The pair with an other of the opposite side: its block of M, at the fold of each frame, and the
    /// frame's half of the block.
    black: [u32; 48],
    white: [u32; 48],
    /// Bit `i` is set when the `i`th other is of the token's own side.
    is_same: u64,
}

/// The offsets, eight others to a register.
///
/// # Safety
/// The running CPU must support AVX2.
#[target_feature(enable = "avx2")]
unsafe fn offsets(token: FeatureIndex, others: &[FeatureIndex], folded: [bool; 2]) -> Offsets {
    let mut out = Offsets {
        same: [0; 48],
        black: [0; 48],
        white: [0; 48],
        is_same: 0,
    };
    let (kt, wt) = (
        KW[token as usize] & 0xFFFF,
        (KW[token as usize] >> 16) as usize,
    );
    let this = _mm256_set1_epi32(kt as i32);
    let side = _mm256_set1_epi32(wt as i32);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let across = _mm256_set1_epi32((2 * OWN - 1) as i32);
    let one = _mm256_set1_epi32(1);
    let own = _mm256_set1_epi32(OWN as i32);
    let s_at = _mm256_set1_epi32(S_AT as i32);
    let keep = _mm256_set1_epi32(0xFFFF);
    // The fold of the frame that reads a pair of the token's side, which is the frame `wt`.
    let s_fold = _mm256_set1_epi32(i32::from(folded[wt]) * CHUNK as i32);
    let m_black = _mm256_set1_epi32(i32::from(folded[0]) * (ROW * 2) as i32);
    let m_white = _mm256_set1_epi32(i32::from(folded[1]) * (ROW * 2) as i32 + CHUNK as i32);
    for at in (0..others.len()).step_by(8) {
        let left = others.len() - at;
        // SAFETY: a whole register is loaded only when eight entries are left, and a masked one touches
        // only the lanes below `left`; `KW` has a row for every token; the stores are unaligned and
        // `at + 8 <= 48`.
        unsafe {
            let other = if left >= 8 {
                _mm256_loadu_si256(others.as_ptr().add(at).cast())
            } else {
                let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(left as i32), lane);
                _mm256_maskload_epi32(others.as_ptr().add(at).cast(), mask)
            };
            let kw = _mm256_i32gather_epi32::<4>(KW.as_ptr().cast(), other);
            let ko = _mm256_and_si256(kw, keep);
            let same = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(kw), side);
            let (lo, hi) = (_mm256_min_epu32(this, ko), _mm256_max_epu32(this, ko));
            let triangle =
                _mm256_srli_epi32::<1>(_mm256_mullo_epi32(lo, _mm256_sub_epi32(across, lo)));
            let s_row = _mm256_add_epi32(triangle, _mm256_sub_epi32(_mm256_sub_epi32(hi, lo), one));
            let s_byte = _mm256_add_epi32(
                _mm256_add_epi32(s_at, _mm256_slli_epi32::<6>(s_row)),
                s_fold,
            );
            let (x, y) = if wt == 0 { (this, ko) } else { (ko, this) };
            let m_byte = _mm256_slli_epi32::<7>(_mm256_add_epi32(_mm256_mullo_epi32(x, own), y));
            _mm256_storeu_si256(out.same.as_mut_ptr().add(at).cast(), s_byte);
            _mm256_storeu_si256(
                out.black.as_mut_ptr().add(at).cast(),
                _mm256_add_epi32(m_byte, m_black),
            );
            _mm256_storeu_si256(
                out.white.as_mut_ptr().add(at).cast(),
                _mm256_add_epi32(m_byte, m_white),
            );
            // The lanes past `left` are masked off, as the pairs they would name are not there.
            let bits = _mm256_movemask_ps(_mm256_castsi256_ps(same)) as u64;
            out.is_same |= (bits & ((1u64 << left.min(8)) - 1)) << at;
        }
    }
    out
}

/// [`totals_scalar`] eight channels to a register, the pairs of the token's own side and the pairs of one of
/// each read in two loops: the first reads both frames' chunk of a block of M, and the second one frame's
/// chunk of a block of S, so that a pair a frame does not read costs it nothing.
///
/// The pairs of one of each go to two totals in turn, as do the pairs of the token's side, and the totals
/// of the second go into the frame that read them after the first are summed.
///
/// # Safety
/// The running CPU must support AVX2 and F16C.
#[target_feature(enable = "avx2,f16c")]
unsafe fn totals_avx2(
    blocks: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    assert!(others.len() <= 40, "a position has at most 40 tokens");
    assert_eq!(blocks.len() * 2, ZERO_AT + 2 * CHUNK);
    let wt = (KW[token as usize] >> 16) as usize;
    // SAFETY: the caller has AVX2.
    let found = unsafe { offsets(token, others, folded) };
    // The two lists, in the order the others come.
    let (mut opposite_black, mut opposite_white, mut same) = ([0u32; 48], [0u32; 48], [0u32; 48]);
    let (mut opposite, mut alike) = (0, 0);
    for i in 0..others.len() {
        let is_same = ((found.is_same >> i) & 1) as usize;
        opposite_black[opposite] = found.black[i];
        opposite_white[opposite] = found.white[i];
        same[alike] = found.same[i];
        opposite += 1 - is_same;
        alike += is_same;
    }
    let base = blocks.as_ptr().cast::<u8>();
    let mut even = [_mm256_setzero_ps(); 4];
    let mut odd = [_mm256_setzero_ps(); 4];
    let both = |totals: &mut [__m256; 4], i: usize| {
        // SAFETY: every offset is a chunk inside the blocks, sixteen halves long, and the loads are unaligned.
        unsafe {
            let (b, w) = (
                base.add(opposite_black[i] as usize),
                base.add(opposite_white[i] as usize),
            );
            totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(b.cast())));
            totals[1] = _mm256_add_ps(
                totals[1],
                _mm256_cvtph_ps(_mm_loadu_si128(b.add(16).cast())),
            );
            totals[2] = _mm256_add_ps(totals[2], _mm256_cvtph_ps(_mm_loadu_si128(w.cast())));
            totals[3] = _mm256_add_ps(
                totals[3],
                _mm256_cvtph_ps(_mm_loadu_si128(w.add(16).cast())),
            );
        }
    };
    let mut i = 0;
    while i + 2 <= opposite {
        both(&mut even, i);
        both(&mut odd, i + 1);
        i += 2;
    }
    if i < opposite {
        both(&mut even, i);
    }
    let mut out = [0.0f32; ROW];
    for ((chunk, e), o) in out.as_chunks_mut::<8>().0.iter_mut().zip(even).zip(odd) {
        // SAFETY: `chunk` is eight `f32`s long; the store is unaligned.
        unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_add_ps(e, o)) };
    }
    let mut even = [_mm256_setzero_ps(); 2];
    let mut odd = [_mm256_setzero_ps(); 2];
    let one = |totals: &mut [__m256; 2], i: usize| {
        // SAFETY: as above.
        unsafe {
            let at = base.add(same[i] as usize);
            totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(at.cast())));
            totals[1] = _mm256_add_ps(
                totals[1],
                _mm256_cvtph_ps(_mm_loadu_si128(at.add(16).cast())),
            );
        }
    };
    let mut i = 0;
    while i + 2 <= alike {
        one(&mut even, i);
        one(&mut odd, i + 1);
        i += 2;
    }
    if i < alike {
        one(&mut even, i);
    }
    for (g, (e, o)) in even.into_iter().zip(odd).enumerate() {
        // SAFETY: `wt * 16 + g * 8 + 8 <= 32`; the load and the store are unaligned.
        unsafe {
            let at = out.as_mut_ptr().add(wt * PAIR + g * 8);
            _mm256_storeu_ps(at, _mm256_add_ps(_mm256_loadu_ps(at), _mm256_add_ps(e, o)));
        }
    }
    out
}

/// The offsets of the chunks each frame reads for each of the others, eight to a register, in bytes from the
/// first block. A frame that does not read a pair is pointed at the zero chunk after the tables.
///
/// # Safety
/// The running CPU must support AVX2.
#[target_feature(enable = "avx2")]
unsafe fn chunk_offsets(
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> ([u32; 48], [u32; 48]) {
    let mut black = [0u32; 48];
    let mut white = [0u32; 48];
    let (kt, wt) = (KW[token as usize] & 0xFFFF, KW[token as usize] >> 16);
    let this = _mm256_set1_epi32(kt as i32);
    let side = _mm256_set1_epi32(wt as i32);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let across = _mm256_set1_epi32((2 * OWN - 1) as i32);
    let one = _mm256_set1_epi32(1);
    let own = _mm256_set1_epi32(OWN as i32);
    let zero_at = _mm256_set1_epi32(ZERO_AT as i32);
    let s_at = _mm256_set1_epi32(S_AT as i32);
    let fold = folded.map(i32::from);
    let keep = _mm256_set1_epi32(0xFFFF);
    for at in (0..others.len()).step_by(8) {
        let left = others.len() - at;
        // SAFETY: a whole register is loaded only when eight entries are left, and a masked one touches
        // only the lanes below `left`; `KW` has a row for every token; the stores are unaligned and
        // `at + 8 <= 48`.
        unsafe {
            let other = if left >= 8 {
                _mm256_loadu_si256(others.as_ptr().add(at).cast())
            } else {
                let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(left as i32), lane);
                _mm256_maskload_epi32(others.as_ptr().add(at).cast(), mask)
            };
            let kw = _mm256_i32gather_epi32::<4>(KW.as_ptr().cast(), other);
            let ko = _mm256_and_si256(kw, keep);
            let same = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(kw), side);
            let (lo, hi) = (_mm256_min_epu32(this, ko), _mm256_max_epu32(this, ko));
            let triangle =
                _mm256_srli_epi32::<1>(_mm256_mullo_epi32(lo, _mm256_sub_epi32(across, lo)));
            let s_row = _mm256_add_epi32(triangle, _mm256_sub_epi32(_mm256_sub_epi32(hi, lo), one));
            let s_byte = _mm256_add_epi32(s_at, _mm256_slli_epi32::<6>(s_row));
            let (x, y) = if wt == 0 { (this, ko) } else { (ko, this) };
            let m_byte = _mm256_slli_epi32::<7>(_mm256_add_epi32(_mm256_mullo_epi32(x, own), y));
            let m_black = _mm256_add_epi32(m_byte, _mm256_set1_epi32(fold[0] * (ROW * 2) as i32));
            let m_white = _mm256_add_epi32(
                m_byte,
                _mm256_set1_epi32(fold[1] * (ROW * 2) as i32 + CHUNK as i32),
            );
            let s_black = _mm256_add_epi32(s_byte, _mm256_set1_epi32(fold[0] * CHUNK as i32));
            let s_white = _mm256_add_epi32(s_byte, _mm256_set1_epi32(fold[1] * CHUNK as i32));
            // A pair of the token's side is read by that side's frame alone; one of each by both.
            let (b, w) = if wt == 0 {
                (
                    _mm256_blendv_epi8(m_black, s_black, same),
                    _mm256_blendv_epi8(m_white, zero_at, same),
                )
            } else {
                (
                    _mm256_blendv_epi8(m_black, zero_at, same),
                    _mm256_blendv_epi8(m_white, s_white, same),
                )
            };
            _mm256_storeu_si256(black.as_mut_ptr().add(at).cast(), b);
            _mm256_storeu_si256(white.as_mut_ptr().add(at).cast(), w);
        }
    }
    (black, white)
}

/// The totals of `token` against `others` in one loop: every other reads a chunk for each frame, and a
/// frame that skips the pair reads the zero chunk, which is one cache line that stays in the first level.
/// The others go to two totals in turn, as `quad_totals_avx2` has them.
///
/// # Safety
/// The running CPU must support AVX2 and F16C.
#[target_feature(enable = "avx2,f16c")]
unsafe fn totals_avx2_blend(
    blocks: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    assert!(others.len() <= 40, "a position has at most 40 tokens");
    assert_eq!(blocks.len() * 2, ZERO_AT + 2 * CHUNK);
    // SAFETY: the caller has AVX2.
    let (black, white) = unsafe { chunk_offsets(token, others, folded) };
    let base = blocks.as_ptr().cast::<u8>();
    let mut even = [_mm256_setzero_ps(); 4];
    let mut odd = [_mm256_setzero_ps(); 4];
    let add = |totals: &mut [__m256; 4], i: usize| {
        // SAFETY: every offset is a chunk inside the blocks, sixteen halves long, and the loads are unaligned.
        unsafe {
            let (b, w) = (base.add(black[i] as usize), base.add(white[i] as usize));
            totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(b.cast())));
            totals[1] = _mm256_add_ps(
                totals[1],
                _mm256_cvtph_ps(_mm_loadu_si128(b.add(16).cast())),
            );
            totals[2] = _mm256_add_ps(totals[2], _mm256_cvtph_ps(_mm_loadu_si128(w.cast())));
            totals[3] = _mm256_add_ps(
                totals[3],
                _mm256_cvtph_ps(_mm_loadu_si128(w.add(16).cast())),
            );
        }
    };
    let mut i = 0;
    while i + 2 <= others.len() {
        add(&mut even, i);
        add(&mut odd, i + 1);
        i += 2;
    }
    if i < others.len() {
        add(&mut even, i);
    }
    let mut out = [0.0f32; ROW];
    for ((chunk, e), o) in out.as_chunks_mut::<8>().0.iter_mut().zip(even).zip(odd) {
        // SAFETY: `chunk` is eight `f32`s long; the store is unaligned.
        unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_add_ps(e, o)) };
    }
    out
}

/// The tokens present, as the black frame numbers them, in two lists by owner (`theirs` 0 and 1), each entry
/// the token's own number (`KW`): the kind and square, or the hand slot, as its owner's frame reads it.
///
/// A touch of a token of owner `s` reads the other owner's list against its blocks of M and its own owner's list
/// against its blocks of S, and the offsets are a shift or a product of the numbers: no token is looked up
/// and no pair is told apart. The lists are moved as `active` is, a token taken out before its rows are and put
/// in after, so a touch sees the others present. 162 bytes, which a derive copies with its parent's sums.
#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    own: [[u16; MAX_ACTIVE_FEATURES]; 2],
    len: [u8; 2],
}

impl Default for Split {
    fn default() -> Self {
        Split::new()
    }
}

impl Split {
    pub(super) const fn new() -> Split {
        Split {
            own: [[0; MAX_ACTIVE_FEATURES]; 2],
            len: [0; 2],
        }
    }

    /// The owner of `token` and its own number.
    #[inline]
    fn entry(token: FeatureIndex) -> (usize, u16) {
        let kw = KW[token as usize];
        ((kw >> 16) as usize, (kw & 0xFFFF) as u16)
    }

    /// The lists of `tokens`, in their order.
    pub(super) fn from_tokens(tokens: &[FeatureIndex]) -> Split {
        let mut split = Split::new();
        for &token in tokens {
            split.push(token);
        }
        split
    }

    /// # Panics
    /// Panics if an owner already has [`MAX_ACTIVE_FEATURES`] tokens.
    #[inline]
    pub(super) fn push(&mut self, token: FeatureIndex) {
        let (side, own) = Self::entry(token);
        let at = usize::from(self.len[side]);
        self.own[side][at] = own;
        self.len[side] += 1;
    }

    /// Take `token` out, moving its owner's last token into its place.
    ///
    /// # Panics
    /// Panics if `token` is not in the lists.
    #[inline]
    pub(super) fn remove(&mut self, token: FeatureIndex) {
        let (side, own) = Self::entry(token);
        let len = usize::from(self.len[side]);
        // SAFETY: this module is compiled only for a build that enables AVX2 for the CPU it runs on.
        let at = unsafe { find_avx2(&self.own[side], len, own) }
            .expect("a token taken out of the lists is in them");
        self.own[side][at] = self.own[side][len - 1];
        self.len[side] -= 1;
    }

    /// Owner `side`'s tokens, as their own numbers.
    #[inline]
    pub(super) fn same(&self, side: usize) -> &[u16] {
        &self.own[side][..usize::from(self.len[side])]
    }
}

const _: () = assert!(
    MAX_ACTIVE_FEATURES == 40,
    "find_avx2 reads a list as 16 + 16 + 8 entries"
);

/// Where `own` is among the first `len` entries of `list`, the first place it is: what `iter().position` finds,
/// in three compares. The entries from `len` on are what removals left there and may hold `own`, so they are
/// masked off.
///
/// # Safety
/// The running CPU must support AVX2.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn find_avx2(list: &[u16; MAX_ACTIVE_FEATURES], len: usize, own: u16) -> Option<usize> {
    debug_assert!(len <= MAX_ACTIVE_FEATURES);
    let p = list.as_ptr();
    let key = _mm256_set1_epi16(own as i16);
    // SAFETY: 16 + 16 + 8 entries are the 40 of `list`; the loads are unaligned.
    let (a, b, c) = unsafe {
        (
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(16).cast()),
            _mm_loadu_si128(p.add(32).cast()),
        )
    };
    // Two bits an entry: entries 0 to 31 in `low`, 32 to 39 in `high`.
    let low = u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi16(a, key)) as u32)
        | u64::from(_mm256_movemask_epi8(_mm256_cmpeq_epi16(b, key)) as u32) << 32;
    let high = u64::from(_mm_movemask_epi8(_mm_cmpeq_epi16(c, _mm256_castsi256_si128(key))) as u32);
    let low = low
        & if len >= 32 {
            u64::MAX
        } else {
            (1u64 << (2 * len)) - 1
        };
    let high = high & ((1u64 << (2 * len.saturating_sub(32))) - 1);
    if low != 0 {
        Some(low.trailing_zeros() as usize / 2)
    } else if high != 0 {
        Some(32 + high.trailing_zeros() as usize / 2)
    } else {
        None
    }
}

/// [`SplitTable::totals`] for the frames `B` (black) and `W` (white).
///
/// # Safety
/// The running CPU must support AVX2 and F16C, and `base` must be the first block of tables built for
/// [`HalfMode::Split`].
#[target_feature(enable = "avx2,f16c")]
unsafe fn split_avx2<const B: bool, const W: bool>(
    base: *const u8,
    token: FeatureIndex,
    split: &Split,
    folded: [bool; 2],
) -> [f32; ROW] {
    let kw = KW[token as usize];
    let (own, side) = ((kw & 0xFFFF) as usize, (kw >> 16) as usize);
    let other = 1 - side;
    // The touched token's part of the offsets of its blocks of M: `x · OWN · 128` if it is owner 0's, `y · 128`
    // if it is owner 1's, and each frame's chunk in the block's row of its fold.
    let m = if side == 0 {
        own * OWN * M_BYTES
    } else {
        own * M_BYTES
    };
    let fold = folded.map(usize::from);
    // SAFETY: inside the tables, as the caller says.
    let (black, white) = unsafe {
        (
            base.add(m + fold[0] * ROW * 2),
            base.add(m + fold[1] * ROW * 2 + CHUNK),
        )
    };
    let cross = split.same(other);
    // The other token's part of a block of M: `y · 128` for an owner-1 other, `x · OWN · 128` for an owner-0 one.
    let stride = if side == 0 { M_BYTES } else { OWN * M_BYTES };
    let mut even = [_mm256_setzero_ps(); 4];
    let mut odd = [_mm256_setzero_ps(); 4];
    let add = |totals: &mut [__m256; 4], own: u16| {
        let at = usize::from(own) * stride;
        // SAFETY: `at` is the other token's part of a block of M inside the tables; each chunk is sixteen
        // halves, and the loads are unaligned.
        unsafe {
            if B {
                let b = black.add(at);
                totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(b.cast())));
                totals[1] = _mm256_add_ps(
                    totals[1],
                    _mm256_cvtph_ps(_mm_loadu_si128(b.add(16).cast())),
                );
            }
            if W {
                let w = white.add(at);
                totals[2] = _mm256_add_ps(totals[2], _mm256_cvtph_ps(_mm_loadu_si128(w.cast())));
                totals[3] = _mm256_add_ps(
                    totals[3],
                    _mm256_cvtph_ps(_mm_loadu_si128(w.add(16).cast())),
                );
            }
        }
    };
    let (pairs, last) = cross.as_chunks::<2>();
    for &[a, b] in pairs {
        add(&mut even, a);
        add(&mut odd, b);
    }
    for &a in last {
        add(&mut even, a);
    }
    let mut out = [0.0f32; ROW];
    for ((chunk, e), o) in out.as_chunks_mut::<8>().0.iter_mut().zip(even).zip(odd) {
        // SAFETY: `chunk` is eight `f32`s long; the store is unaligned.
        unsafe { _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_add_ps(e, o)) };
    }
    // The pairs of the token's own side, which only its own frame reads.
    if (side == 0 && B) || (side == 1 && W) {
        // SAFETY: inside the tables, as the caller says.
        let s = unsafe { base.add(S_AT + own * OWN * S_BYTES + fold[side] * CHUNK) };
        let same = split.same(side);
        let mut even = [_mm256_setzero_ps(); 2];
        let mut odd = [_mm256_setzero_ps(); 2];
        let one = |totals: &mut [__m256; 2], other: u16| {
            // SAFETY: `other · 64` is the other token's part of a block of S inside the tables; the loads are
            // unaligned.
            unsafe {
                let at = s.add(usize::from(other) * S_BYTES);
                totals[0] = _mm256_add_ps(totals[0], _mm256_cvtph_ps(_mm_loadu_si128(at.cast())));
                totals[1] = _mm256_add_ps(
                    totals[1],
                    _mm256_cvtph_ps(_mm_loadu_si128(at.add(16).cast())),
                );
            }
        };
        let (pairs, last) = same.as_chunks::<2>();
        for &[a, b] in pairs {
            one(&mut even, a);
            one(&mut odd, b);
        }
        for &a in last {
            one(&mut even, a);
        }
        for (g, (e, o)) in even.into_iter().zip(odd).enumerate() {
            // SAFETY: `side · 16 + g · 8 + 8 <= 32`; the load and the store are unaligned.
            unsafe {
                let at = out.as_mut_ptr().add(side * PAIR + g * 8);
                _mm256_storeu_ps(at, _mm256_add_ps(_mm256_loadu_ps(at), _mm256_add_ps(e, o)));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manaka::reader::half_to_f32;

    /// The main table of a random file: finite halves, so that a read of the wrong row is a different
    /// number, laid out as `PairTable::from_le_bytes` lays it out (each row, then the row of its turn to the
    /// other frame).
    fn table() -> Vec<u16> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let file: Vec<u16> = (0..PAIR_ROWS * PAIR)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // A half in [-2, 2): the sign, an exponent from 0b01110 to 0b10000, any mantissa.
                let bits = (state >> 33) as u16;
                (bits & 0x83FF) | ((14 + (bits >> 10) % 3) << 10)
            })
            .collect();
        let mut halves = vec![0u16; PAIR_ROWS * ROW];
        let mut row = 0;
        for lo in 0..TOKENS as FeatureIndex {
            for hi in lo + 1..TOKENS as FeatureIndex {
                let turned = pair_row(other_frame(lo), other_frame(hi)) * PAIR;
                halves[row * ROW..row * ROW + PAIR]
                    .copy_from_slice(&file[row * PAIR..(row + 1) * PAIR]);
                halves[row * ROW + PAIR..(row + 1) * ROW]
                    .copy_from_slice(&file[turned..turned + PAIR]);
                row += 1;
            }
        }
        halves
    }

    /// The blocks `quad` would hold of this table, for the reference.
    fn quad_of(halves: &[u16]) -> Vec<u16> {
        let mut quad = vec![0u16; PAIR_ROWS * 2 * ROW];
        let mut row = 0;
        for lo in 0..TOKENS as FeatureIndex {
            for hi in lo + 1..TOKENS as FeatureIndex {
                let reflected = pair_row(mirror_row(lo), mirror_row(hi)) * ROW;
                quad[row * 2 * ROW..row * 2 * ROW + ROW]
                    .copy_from_slice(&halves[row * ROW..(row + 1) * ROW]);
                quad[row * 2 * ROW + ROW..(row + 1) * 2 * ROW]
                    .copy_from_slice(&halves[reflected..reflected + ROW]);
                row += 1;
            }
        }
        quad
    }

    /// The totals a frame that reads every pair but those of the other side's gets, from the blocks of
    /// `quad`, added in the order the kernel adds them.
    fn reference(
        quad: &[u16],
        token: FeatureIndex,
        others: &[FeatureIndex],
        folded: [bool; 2],
    ) -> [f32; ROW] {
        let wt = usize::from(is_white(token));
        let lines = folded.map(|f| usize::from(f) * ROW);
        let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
        let (mut same_even, mut same_odd) = ([0.0f32; PAIR], [0.0f32; PAIR]);
        let (mut opposite, mut alike) = (0, 0);
        for &other in others {
            let row = pair_row(token, other) * 2 * ROW;
            if is_white(other) == is_white(token) {
                // Both pieces are the same side's, so the frame of the other side skips the pair.
                let total = if alike % 2 == 0 {
                    &mut same_even
                } else {
                    &mut same_odd
                };
                alike += 1;
                for channel in 0..PAIR {
                    total[channel] +=
                        half_to_f32(quad[row + lines[wt] + wt * PAIR + channel]).unwrap();
                }
            } else {
                let total = if opposite % 2 == 0 {
                    &mut even
                } else {
                    &mut odd
                };
                opposite += 1;
                for slot in 0..ROW {
                    total[slot] += half_to_f32(quad[row + lines[slot / PAIR] + slot]).unwrap();
                }
            }
        }
        let mut out: [f32; ROW] = std::array::from_fn(|slot| even[slot] + odd[slot]);
        for channel in 0..PAIR {
            out[wt * PAIR + channel] += same_even[channel] + same_odd[channel];
        }
        out
    }

    /// The totals of the one-loop kernel: every other adds its chunk to the frames that read the pair, in
    /// the two totals in turn over all of them.
    fn reference_blend(
        quad: &[u16],
        token: FeatureIndex,
        others: &[FeatureIndex],
        folded: [bool; 2],
    ) -> [f32; ROW] {
        let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
        for (i, &other) in others.iter().enumerate() {
            let total = if i % 2 == 0 { &mut even } else { &mut odd };
            let lines = folded.map(|f| usize::from(f) * ROW);
            let row = pair_row(token, other) * 2 * ROW;
            for slot in 0..ROW {
                let frame = usize::from(slot >= PAIR);
                // The frame reads the pair unless both pieces are the other frame's.
                let skipped = is_white(token) == (frame == 0) && is_white(other) == (frame == 0);
                if !skipped {
                    total[slot] += half_to_f32(quad[row + lines[frame] + slot]).unwrap();
                }
            }
        }
        std::array::from_fn(|slot| even[slot] + odd[slot])
    }

    #[test]
    fn the_tables_give_each_frame_the_pairs_it_reads_and_the_avx2_path_gives_the_same_bits() {
        let halves = table();
        let quad = quad_of(&halves);
        let lists = HalfPairs::build(&halves, HalfMode::Lists);
        let blend = HalfPairs::build(&halves, HalfMode::Blend);
        let split_tables = HalfPairs::build(&halves, HalfMode::Split);
        let mut state = 7u64;
        let mut next = |bound: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % bound
        };
        for count in 0..=39 {
            for round in 0..60 {
                let token = next(TOKENS) as FeatureIndex;
                let mut others: Vec<FeatureIndex> = Vec::new();
                while others.len() < count {
                    let other = next(TOKENS) as FeatureIndex;
                    if other != token && !others.contains(&other) {
                        others.push(other);
                    }
                }
                let folded = [round & 1 == 1, round & 2 == 2];
                let two_lists = reference(&quad, token, &others, folded);
                let one_loop = reference_blend(&quad, token, &others, folded);
                let plain = totals_scalar(lists.blocks(), token, &others, folded);
                let got = lists.totals(token, &others, folded);
                let blended = blend.totals(token, &others, folded);
                // The split kernel over lists built from `others` in their order holds the others of each owner
                // in the order the two-list kernel reads them, so it gives the same bits, in every frame it
                // updates.
                let split = Split::from_tokens(&others);
                for update in [[true, true], [true, false], [false, true]] {
                    let got = split_tables
                        .as_split()
                        .expect("split tables")
                        .totals(token, &split, folded, update);
                    for slot in 0..ROW {
                        if update[slot / PAIR] {
                            assert_eq!(
                                got[slot].to_bits(),
                                two_lists[slot].to_bits(),
                                "split {update:?}, slot {slot}, {count} others"
                            );
                        }
                    }
                }
                for slot in 0..ROW {
                    assert_eq!(
                        plain[slot].to_bits(),
                        two_lists[slot].to_bits(),
                        "scalar, slot {slot}, {count} others"
                    );
                    assert_eq!(
                        got[slot].to_bits(),
                        two_lists[slot].to_bits(),
                        "two lists, slot {slot}, {count} others"
                    );
                    assert_eq!(
                        blended[slot].to_bits(),
                        one_loop[slot].to_bits(),
                        "one loop, slot {slot}, {count} others"
                    );
                }
            }
        }
    }

    /// `find_avx2` is `iter().position` over the first `len` entries, whatever the entries after them hold.
    #[test]
    fn the_list_search_finds_what_position_finds_and_nothing_past_the_length() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: u64| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % n
        };
        for _ in 0..20_000 {
            let mut list = [0u16; MAX_ACTIVE_FEATURES];
            // Few distinct values, so that a key is often present, often twice, and often only past `len`.
            for entry in &mut list {
                *entry = next(48) as u16;
            }
            let len = next(MAX_ACTIVE_FEATURES as u64 + 1) as usize;
            let key = next(48) as u16;
            let want = list[..len].iter().position(|&entry| entry == key);
            // SAFETY: the module is compiled only for an AVX2 build.
            let got = unsafe { find_avx2(&list, len, key) };
            assert_eq!(got, want, "len {len}, key {key}, {list:?}");
        }
    }
}
