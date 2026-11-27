//! The kernels of [`HalfMode::Blend`](super::HalfMode::Blend) and [`HalfMode::Lists`](super::HalfMode::Lists),
//! which take the others as tokens and find their blocks at every touch: in one loop with a zero chunk for a
//! pair a frame skips, or sorted into two lists. S is triangular here, a block for each unordered pair.

use std::arch::x86_64::*;

use crate::tokens::FeatureIndex;

use super::{CHUNK, KW, OWN, PAIR, ROW, S_AT, ZERO_AT};
#[cfg(test)]
use super::{M_BYTES, S_BYTES, is_white};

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

/// [`HalfPairs::totals`](super::HalfPairs::totals) one half at a time, from the same blocks: the reference the AVX2 path is held to.
/// The pairs of one of each go to two totals in turn, then the pairs of the token's side to two more, which
/// are added to the frame that reads them last.
#[cfg(test)]
pub(super) fn totals_scalar(
    blocks: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    use super::super::reader::half_to_f32;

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
pub(super) unsafe fn totals_avx2(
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
pub(super) unsafe fn totals_avx2_blend(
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
