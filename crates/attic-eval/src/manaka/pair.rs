//! What a table over pairs of tokens needs from a token's number: which row a
//! pair is, and the add-or-subtract of the rows of one token against all the
//! others present, in both frames at once.
//!
//! The numbering itself is `tokens.rs`'s; this reads it and does not extend it,
//! so that the one file that knows how a token is numbered stays the only one.

use crate::tokens::FeatureIndex;

use super::accumulator::PairSum;
use super::pair_i8::{cube_totals, scaled_totals};
use super::pair_table::{Cells, ROW};
use super::{PAIR, PAIR_ROWS, PairTable, SymNetwork, TOKENS};

/// The row of the pair `{a, b}` in the pair table.
///
/// The upper triangle in lexicographic order, `(0,1) (0,2) … (0,2343) (1,2) …`:
/// the pair with the lower token `lo` and the higher `hi` is `lo` full rows of
/// the triangle in, `TOKENS − 1`, `TOKENS − 2`, … long, then `hi − lo − 1` into
/// its own. The division is exact, since `lo` and `2 · TOKENS − lo − 1` are not
/// both odd, and the order of the arguments does not matter.
///
/// # Panics
/// Panics, in a debug build, if the two tokens are the same one, which a
/// position never has: a token is a distinct row in a given frame.
#[inline]
pub(super) fn pair_row(a: FeatureIndex, b: FeatureIndex) -> usize {
    debug_assert!(a != b, "a token does not pair with itself");
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    let (lo, hi) = (lo as usize, hi as usize);
    lo * (2 * TOKENS - lo - 1) / 2 + (hi - lo - 1)
}

/// The most tokens a position holds, which is the most `others` a touch has to read
/// rows against (a token is never its own other, so one fewer would do; the rest is
/// slack for the padding to whole registers).
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
const MAX_OTHERS: usize = crate::tokens::MAX_ACTIVE_FEATURES;

/// What [`row_offsets`] hands back: room for [`MAX_OTHERS`] offsets, in whole
/// registers of eight.
#[cfg(any(
    test,
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(super) const OFFSETS: usize = crate::tokens::MAX_ACTIVE_FEATURES.next_multiple_of(8);

/// `pair_row(token, other) · stride` for each of `others`, in order: where in the
/// table, in units of `stride`, each row starts. The entries past `others.len()`
/// are not meaningful.
///
/// The kernels that add rows read the whole list before they add any, so the
/// arithmetic that finds a row (a compare, a multiplication and a handful of
/// additions: more instructions than the row's eight loads) is done eight rows to a
/// register, ahead of the loads and out of their way. It is `pair_row`'s formula
/// exactly, in `u32`, which holds it: `lo · (2 · TOKENS − 1 − lo)` is under 5.5
/// million and the offset under `PAIR_ROWS · stride`, asserted to fit.
///
/// # Panics
/// Panics if `others` is longer than [`OFFSETS`], or if the table is so large that
/// an offset does not fit in a `u32`.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline]
pub(super) fn row_offsets(
    token: FeatureIndex,
    others: &[FeatureIndex],
    stride: usize,
) -> [u32; OFFSETS] {
    assert!(
        others.len() <= OFFSETS,
        "a position has at most {MAX_OTHERS} tokens"
    );
    assert!(
        PAIR_ROWS * stride <= u32::MAX as usize,
        "an offset fits a u32"
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { row_offsets_avx2(token, others, stride as u32) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { row_offsets_wasm(token, others, stride as u32) }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[path = "pair_wasm.rs"]
mod pair_wasm;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use pair_wasm::{row_offsets_wasm, row_totals_wasm};

/// [`row_offsets`] one row at a time, through [`pair_row`]: the reference the AVX2
/// path is held to.
#[cfg(test)]
pub(super) fn row_offsets_scalar(
    token: FeatureIndex,
    others: &[FeatureIndex],
    stride: usize,
) -> [u32; OFFSETS] {
    let mut out = [0u32; OFFSETS];
    for (slot, &other) in out.iter_mut().zip(others) {
        *slot = (pair_row(token, other) * stride) as u32;
    }
    out
}

/// [`row_offsets_scalar`] eight rows to a register.
///
/// The last register is loaded under a mask, so that no entry past `others` is
/// read; its unused lanes see a zero token and their results are not meaningful.
///
/// # Safety
/// The running CPU must support AVX2. The `cfg` that compiles this in names it,
/// and the build is for the host CPU, so it does.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row_offsets_avx2(
    token: FeatureIndex,
    others: &[FeatureIndex],
    stride: u32,
) -> [u32; OFFSETS] {
    use std::arch::x86_64::*;

    let mut out = [0u32; OFFSETS];
    let this = _mm256_set1_epi32(token as i32);
    let across = _mm256_set1_epi32((2 * TOKENS - 1) as i32);
    let one = _mm256_set1_epi32(1);
    let stride = _mm256_set1_epi32(stride as i32);
    let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for at in (0..others.len()).step_by(LANES) {
        let left = others.len() - at;
        // SAFETY: `at + min(left, 8) <= others.len()`: a whole register is loaded
        // only when eight entries are left, and a masked one touches only the lanes
        // below `left`. `at + 8 <= OFFSETS` bounds the store, which is unaligned.
        let (lo, hi) = unsafe {
            let other = if left >= LANES {
                _mm256_loadu_si256(others.as_ptr().add(at).cast())
            } else {
                let mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(left as i32), lane);
                _mm256_maskload_epi32(others.as_ptr().add(at).cast(), mask)
            };
            (_mm256_min_epu32(this, other), _mm256_max_epu32(this, other))
        };
        // `lo · (2 · TOKENS − 1 − lo) / 2 + (hi − lo − 1)`; the product is even, so
        // the shift is the division.
        let triangle = _mm256_srli_epi32::<1>(_mm256_mullo_epi32(lo, _mm256_sub_epi32(across, lo)));
        let row = _mm256_add_epi32(triangle, _mm256_sub_epi32(_mm256_sub_epi32(hi, lo), one));
        // SAFETY: see above.
        unsafe {
            _mm256_storeu_si256(
                out.as_mut_ptr().add(at).cast(),
                _mm256_mullo_epi32(row, stride),
            );
        }
    }
    out
}

/// The group of channels the AVX2 path adds at once: a register of `f32`.
const LANES: usize = 8;

const _: () = assert!(
    PAIR.is_multiple_of(LANES),
    "pair channels come in whole groups of eight"
);

/// Add (`sign = 1`) or subtract (`sign = −1`) the pair rows of `token` against
/// every one of `others`, into both frames' sums.
///
/// `token` and `others` are numbered as the black frame numbers them, and
/// `sums` is `[black, white]`. A row of the table holds both frames' channels for
/// the pair (see [`PairTable`]), so the white frame's sum comes from the same
/// reads. That is the white frame's own computation and not an approximation of
/// it: the white frame's tokens are the black frame's through `other_frame`, in
/// the same order (`tokens.rs`), so the rows it would read and the order it
/// would add them in are the ones read here.
///
/// `others` must not contain `token`. The caller keeps that by taking a token
/// out of the set before subtracting its pairs and putting it in after adding
/// them, which is why the accumulator removes before it touches a row.
///
/// The rows are added up in `f32` first, at most thirty-nine of them, and that
/// total goes into the `f64` sum once, so the `f64` sum takes one rounding per
/// token touched. The rows go to two totals in turn, even-numbered rows to one
/// and odd to the other, a last odd row to the first, and the two are added at
/// the end; two totals let two rows be added at once. [`row_totals_scalar`] is
/// that order written plainly, and the AVX2 path is held to it to the last bit.
#[inline]
pub(super) fn touch_pairs(
    sums: &mut [Vec<PairSum>; 2],
    net: &SymNetwork,
    token: FeatureIndex,
    others: &[FeatureIndex],
    sign: PairSum,
) {
    if PAIR == 0 {
        return;
    }
    let totals = row_totals(&net.pair, token, others);
    for (frame, sum) in sums.iter_mut().enumerate() {
        add_frame(sum, &totals, frame, sign);
    }
}

/// `totals`' channels for `frame` (`0` black, `1` white) into that frame's pair sum.
#[inline]
fn add_frame(sum: &mut [PairSum], totals: &[f32; ROW], frame: usize, sign: PairSum) {
    let sum: &mut [PairSum; PAIR] = sum.try_into().expect("a pair sum is PAIR long");
    for (s, total) in sum
        .iter_mut()
        .zip(&totals[frame * PAIR..(frame + 1) * PAIR])
    {
        *s += sign * PairSum::from(*total);
    }
}

/// [`touch_pairs`] for a position read with `hm`: each frame's tokens are first reflected, or not, by that
/// frame's own fold (`folded[0]` black's, `folded[1]` white's), and the pair sums are those of the
/// reflected tokens. Only the frames `update` names are written.
///
/// `token` and `others` are numbered as the black frame numbers them and unreflected, as in
/// [`touch_pairs`]. A row of the table holds a pair's black channels and then the white channels of the
/// same two pieces. Reflecting a frame's tokens (`mirror_row`) commutes with turning them to the other
/// frame (`other_frame`), so the black frame's reflected pair `{m(a), m(b)}` is read in the black half of
/// row `{m(a), m(b)}`, and the white frame's reflected pair, in the white half of the row `{m(a), m(b)}`
/// again. The white half of that row is `T(other m(a), other m(b))`, which is the pair the white frame
/// reads once it has reflected its own tokens (`m(other(a)) = other(m(a))`).
///
/// Both frames folded alike, and both updated, take one read, as the unfolded path does, with `token` and
/// `others` reflected together. Otherwise each frame updated takes a read of its own, of which only its
/// half is used. The sums are accumulated in the order [`touch_pairs`] gives, so a position none of whose
/// frames fold is the same bits it always was.
#[inline]
pub(super) fn touch_pairs_hm(
    sums: &mut [Vec<PairSum>; 2],
    net: &SymNetwork,
    token: FeatureIndex,
    others: &[FeatureIndex],
    sign: PairSum,
    folded: [bool; 2],
    update: [bool; 2],
) {
    use crate::tokens::{MAX_ACTIVE_FEATURES, mirror_row};

    if PAIR == 0 || !(update[0] || update[1]) {
        return;
    }
    let mut buffer = [0 as FeatureIndex; MAX_ACTIVE_FEATURES];
    // `others` reflected into `buffer`, and how many there are.
    fn reflect_into(
        others: &[FeatureIndex],
        buffer: &mut [FeatureIndex; MAX_ACTIVE_FEATURES],
    ) -> usize {
        for (slot, &other) in buffer.iter_mut().zip(others) {
            *slot = mirror_row(other);
        }
        others.len()
    }
    match (folded, update) {
        ([false, false], [true, true]) => touch_pairs(sums, net, token, others, sign),
        ([true, true], [true, true]) => {
            let count = reflect_into(others, &mut buffer);
            touch_pairs(sums, net, mirror_row(token), &buffer[..count], sign);
        }
        _ => {
            for frame in 0..2 {
                if !update[frame] {
                    continue;
                }
                let totals = if folded[frame] {
                    let count = reflect_into(others, &mut buffer);
                    row_totals(&net.pair, mirror_row(token), &buffer[..count])
                } else {
                    row_totals(&net.pair, token, others)
                };
                add_frame(&mut sums[frame], &totals, frame, sign);
            }
        }
    }
}

/// The rows of `token` against each of `others`, both frames' channels, added up
/// in the order [`touch_pairs`] gives.
#[inline]
fn row_totals(table: &PairTable, token: FeatureIndex, others: &[FeatureIndex]) -> [f32; ROW] {
    match table.cells() {
        Cells::Halves(_) => half_totals(table, token, others),
        // The two byte tables add their rows in the same order; see `pair_i8.rs`.
        Cells::Cubes { q, scale } => cube_totals(q, scale, token, others),
        Cells::Scaled { q } => scaled_totals(q, token, others),
    }
}

/// [`row_totals`] for the table as the file has it, halves.
#[inline]
fn half_totals(table: &PairTable, token: FeatureIndex, others: &[FeatureIndex]) -> [f32; ROW] {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "f16c"
    ))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 and F16C for the CPU
        // it runs on.
        unsafe { row_totals_avx2(table, token, others) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { row_totals_wasm(table, token, others) }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        row_totals_scalar(table, token, others)
    }
}

/// [`row_totals`] in plain `f32`, a half widened by the reader's own conversion:
/// the reference the AVX2 path is held to.
#[cfg(any(
    test,
    not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))
))]
pub(super) fn row_totals_scalar(
    table: &PairTable,
    token: FeatureIndex,
    others: &[FeatureIndex],
) -> [f32; ROW] {
    use super::reader::half_to_f32;

    let halves = table.halves();
    let row = |other: FeatureIndex| -> &[u16] {
        let at = pair_row(token, other) * ROW;
        &halves[at..at + ROW]
    };
    let widen = |half: u16| half_to_f32(half).expect("the reader found every half finite");
    let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
    let (twos, last) = others.as_chunks::<2>();
    for &[a, b] in twos {
        for (total, &half) in even.iter_mut().zip(row(a)) {
            *total += widen(half);
        }
        for (total, &half) in odd.iter_mut().zip(row(b)) {
            *total += widen(half);
        }
    }
    for &other in last {
        for (total, &half) in even.iter_mut().zip(row(other)) {
            *total += widen(half);
        }
    }
    std::array::from_fn(|channel| even[channel] + odd[channel])
}

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    target_feature = "f16c"
))]
#[path = "pair_avx2.rs"]
mod pair_avx2;
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma",
    target_feature = "f16c"
))]
pub(super) use pair_avx2::row_totals_avx2;
