//! AVX2 kernels. Each needs only that the CPU has AVX2, which the parent module detects
//! and says why each is exact.

use std::arch::x86_64::*;
use std::array::from_fn;

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::{BLOCK, MASK_COUNT, MASK_POSITIONS, PooledInput, blocks};

/// Accumulator lanes an update keeps in registers at once, and the registers they take.
const CHUNK: usize = 128;
const REGS: usize = CHUNK / 16;

#[target_feature(enable = "avx2")]
pub(crate) fn update(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    // A move replaces one feature, or two when it captures. Fixing those counts at compile
    // time unrolls the column loops.
    match (removed, added) {
        (&[r], &[a]) => update_fixed(dst, src, [r], [a]),
        (&[r0, r1], &[a0, a1]) => update_fixed(dst, src, [r0, r1], [a0, a1]),
        _ => update_columns(dst, src, removed, added),
    }
}

#[target_feature(enable = "avx2")]
fn update_fixed<const N: usize>(
    dst: &mut Column,
    src: &Column,
    removed: [&CompactColumn; N],
    added: [&CompactColumn; N],
) {
    update_columns(dst, src, &removed, &added);
}

#[inline]
#[target_feature(enable = "avx2")]
fn update_columns(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    const { assert!(WIDTH.is_multiple_of(CHUNK)) };
    for c in (0..WIDTH).step_by(CHUNK) {
        // SAFETY (this loop's three blocks): `c + CHUNK <= WIDTH`, the length of every
        // column, and the registers cover exactly the lanes `c..c + CHUNK`. The loads and
        // stores are unaligned.
        let weights = |column: &CompactColumn, k: usize| unsafe {
            _mm256_cvtepi8_epi16(_mm_loadu_si128(column.0.as_ptr().add(c + 16 * k).cast()))
        };
        let mut acc: [__m256i; REGS] =
            from_fn(|k| unsafe { _mm256_loadu_si256(src.0.as_ptr().add(c + 16 * k).cast()) });
        for column in removed {
            for (k, lanes) in acc.iter_mut().enumerate() {
                *lanes = _mm256_sub_epi16(*lanes, weights(column, k));
            }
        }
        for column in added {
            for (k, lanes) in acc.iter_mut().enumerate() {
                *lanes = _mm256_add_epi16(*lanes, weights(column, k));
            }
        }
        for (k, &lanes) in acc.iter().enumerate() {
            unsafe { _mm256_storeu_si256(dst.0.as_mut_ptr().add(c + 16 * k).cast(), lanes) };
        }
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn pool_nnz(accumulators: [&Column; 2], out: &mut PooledInput) {
    let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
    let bytes = out.bytes.as_mut_ptr();
    let nnz = out.nnz.as_mut_ptr();
    let (mut len, mut base) = (0, _mm_setzero_si128());
    for (half, accumulator) in accumulators.into_iter().enumerate() {
        let lanes = accumulator.0.as_ptr();
        // Sixteen channels from `at`, at most 255.
        let factor = |at: usize| {
            debug_assert!(at + 16 <= WIDTH);
            // SAFETY: every `at` below is at most `WIDTH - 16`.
            _mm256_min_epi16(unsafe { _mm256_loadu_si256(lanes.add(at).cast()) }, top)
        };
        // `((a << 7) * b) >> 16` is `a * b >> 9`. Only `a` needs its lower clamp: with it, a
        // negative `b` makes the product zero or negative, which `packus` turns into zero.
        let products = |at: usize| {
            let a = _mm256_slli_epi16::<7>(_mm256_max_epi16(factor(at), zero));
            _mm256_mulhi_epi16(a, factor(at + WIDTH / 2))
        };
        for i in (0..WIDTH / 2).step_by(32) {
            // `packus` interleaves its inputs by 128-bit lane; put the channels back in
            // order before listing the groups.
            let packed = _mm256_packus_epi16(products(i), products(i + 16));
            let ordered = _mm256_permute4x64_epi64::<0b11_01_10_00>(packed);
            // No byte has its top bit set, so a group is non-zero exactly when it is
            // positive as an `i32`.
            let nonzero = _mm256_castsi256_ps(_mm256_cmpgt_epi32(ordered, zero));
            let mask = usize::from(_mm256_movemask_ps(nonzero) as u8);
            // SAFETY: the bytes end at `half * WIDTH / 2 + i + 32 <= WIDTH`. `len` grew by
            // at most eight in each earlier step, of which there are at most 31, so the
            // eight indices end at or before `GROUPS`. Each table row has eight.
            unsafe {
                _mm256_storeu_si256(bytes.add(half * WIDTH / 2 + i).cast(), ordered);
                let positions = _mm_loadu_si128(MASK_POSITIONS[mask].as_ptr().cast());
                _mm_storeu_si128(nnz.add(len).cast(), _mm_add_epi16(base, positions));
            }
            len += usize::from(MASK_COUNT[mask]);
            base = _mm_add_epi16(base, _mm_set1_epi16(8));
        }
    }
    out.nnz_len = len;
}

/// Four-way dot products of bytes in `[0, 127]` and weights.
#[inline]
#[target_feature(enable = "avx2")]
fn dot4(input: __m256i, weights: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(input, weights), _mm256_set1_epi16(1))
}

/// Adds one input group's products to the 32 outputs.
#[inline]
#[target_feature(enable = "avx2")]
fn add_group(sums: &mut [__m256i; 4], block: &[i8; BLOCK], group: [u8; 4]) {
    let input = _mm256_set1_epi32(i32::from_ne_bytes(group));
    for (sum, weights) in sums.iter_mut().zip(block.as_chunks::<32>().0) {
        // SAFETY: `weights` is the register's 32 bytes.
        let weights = unsafe { _mm256_loadu_si256(weights.as_ptr().cast()) };
        *sum = _mm256_add_epi32(*sum, dot4(input, weights));
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn load(values: &[i32; HIDDEN]) -> [__m256i; 4] {
    // SAFETY: `8 * k + 8 <= HIDDEN` for the four `k`.
    from_fn(|k| unsafe { _mm256_loadu_si256(values.as_ptr().add(8 * k).cast()) })
}

#[inline]
#[target_feature(enable = "avx2")]
fn store(out: &mut [i32; HIDDEN], lanes: &[__m256i; 4]) {
    for (k, &lanes) in lanes.iter().enumerate() {
        // SAFETY: as in `load`.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(8 * k).cast(), lanes) };
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn dense_sparse(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; WIDTH],
    nnz: &[u16],
    out: &mut [i32; HIDDEN],
) {
    let (blocks, groups) = (blocks(weights, WIDTH), input.as_chunks().0);
    let mut sums = load(bias);
    for &g in nnz {
        add_group(&mut sums, &blocks[usize::from(g)], groups[usize::from(g)]);
    }
    store(out, &sums);
}

#[target_feature(enable = "avx2")]
pub(crate) fn dense_all<const IN: usize>(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; IN],
    out: &mut [i32; HIDDEN],
) {
    const { assert!(IN.is_multiple_of(16)) };
    let mut sums = load(bias);
    for (block, &group) in blocks(weights, IN).iter().zip(input.as_chunks().0) {
        add_group(&mut sums, block, group);
    }
    store(out, &sums);
}

#[target_feature(enable = "avx2")]
pub(crate) fn activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    const { assert!(SCALE_BITS == 6 || SCALE_BITS == 7) };
    let z = load(input);
    let (a, b) = (
        _mm256_packs_epi32(z[0], z[1]),
        _mm256_packs_epi32(z[2], z[3]),
    );
    // The high half is `z^2 >> 16`; 3 or 5 more bits make the 19 or 21.
    let square = |v| {
        let high = _mm256_mulhi_epi16(v, v);
        if SCALE_BITS == 6 {
            _mm256_srli_epi16::<3>(high)
        } else {
            _mm256_srli_epi16::<5>(high)
        }
    };
    let linear = |v| {
        if SCALE_BITS == 6 {
            _mm256_srai_epi16::<6>(v)
        } else {
            _mm256_srai_epi16::<7>(v)
        }
    };
    // Saturates to `[-128, 127]`, drops the negatives and undoes both packs' interleaving
    // of 128-bit lanes.
    let pack = |a, b| {
        let bytes = _mm256_max_epi8(_mm256_packs_epi16(a, b), _mm256_setzero_si256());
        _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
    };
    let (square, linear) = (pack(square(a), square(b)), pack(linear(a), linear(b)));
    // SAFETY: two stores of `HIDDEN` bytes fill the `2 * HIDDEN` bytes of `out`.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), square);
        _mm256_storeu_si256(out.as_mut_ptr().add(HIDDEN).cast(), linear);
    }
}

#[target_feature(enable = "avx2")]
pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
    let mut sum = _mm256_setzero_si256();
    let inputs = input.as_chunks::<32>().0;
    for (w, x) in weights.as_chunks::<32>().0.iter().zip(inputs) {
        // SAFETY: both are the register's 32 bytes.
        let (w, x) = unsafe {
            (
                _mm256_loadu_si256(w.as_ptr().cast()),
                _mm256_loadu_si256(x.as_ptr().cast()),
            )
        };
        sum = _mm256_add_epi32(sum, dot4(x, w));
    }
    let half = _mm_add_epi32(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    let quarter = _mm_add_epi32(half, _mm_unpackhi_epi64(half, half));
    _mm_cvtsi128_si32(_mm_add_epi32(quarter, _mm_shuffle_epi32::<1>(quarter)))
}

#[target_feature(enable = "avx2")]
pub(crate) fn backend_name() -> &'static str {
    "avx2"
}
