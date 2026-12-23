//! The rank and diagonal slider kernels on WebAssembly SIMD128.
//!
//! The scalar forms in the parent module spend most of their time on
//! `u64::swap_bytes`, which WebAssembly has no instruction for: each one
//! becomes about twenty shift, mask and or operations. Here a whole 128-bit
//! byte reversal is one `i8x16.shuffle`, and the rest of the scheme (unpack,
//! mask, 128-bit decrement, xor) runs on `v128` values without leaving the
//! vector registers. The arithmetic is the scalar kernels' own, lane for lane,
//! so the results are bit-identical.

use core::arch::wasm32::{
    i8x16_shuffle, i64x2_add, i64x2_eq, i64x2_shuffle, i64x2_splat, u64x2, u64x2_extract_lane,
    v128, v128_and, v128_or, v128_xor,
};

#[inline(always)]
fn load(p: [u64; 2]) -> v128 {
    u64x2(p[0], p[1])
}

#[inline(always)]
fn store(v: v128) -> [u64; 2] {
    [u64x2_extract_lane::<0>(v), u64x2_extract_lane::<1>(v)]
}

/// Reverse all sixteen bytes (`lane_byte_reverse`).
#[inline(always)]
fn byte_reverse(v: v128) -> v128 {
    i8x16_shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0>(v, v)
}

/// `lane_unpack`: `(hi_out, lo_out)` with `hi_out = [lo_in[1], hi_in[1]]` and
/// `lo_out = [lo_in[0], hi_in[0]]`.
#[inline(always)]
fn unpack(hi_in: v128, lo_in: v128) -> (v128, v128) {
    (
        i64x2_shuffle::<1, 3>(lo_in, hi_in),
        i64x2_shuffle::<0, 2>(lo_in, hi_in),
    )
}

/// `lane_pair_decrement`: lane `i` decrements the 128-bit value
/// `[lo_in[i], hi_in[i]]`. Returns `(hi_out, lo_out)`.
#[inline(always)]
fn pair_decrement(hi_in: v128, lo_in: v128) -> (v128, v128) {
    // `i64x2.eq` is all ones (-1) where the low word is zero, so adding it
    // borrows from the high word exactly where the scalar form subtracts 1.
    let borrow = i64x2_eq(lo_in, i64x2_splat(0));
    (i64x2_add(hi_in, borrow), i64x2_add(lo_in, i64x2_splat(-1)))
}

/// One pass of the decrement scheme over an unpacked `(hi, lo)` occupancy pair
/// and its masks: the changed bits, still unpacked.
#[inline(always)]
fn ray_bits(hi: v128, lo: v128, mask_hi: v128, mask_lo: v128) -> (v128, v128) {
    let hi = v128_and(hi, mask_hi);
    let lo = v128_and(lo, mask_lo);
    let (t1, t0) = pair_decrement(hi, lo);
    (
        v128_and(v128_xor(t1, hi), mask_hi),
        v128_and(v128_xor(t0, lo), mask_lo),
    )
}

/// `rook_rank`: the two rank rays of the square whose masks are `mask_lo` /
/// `mask_hi`.
#[inline(always)]
pub(super) fn rook_rank(occ: [u64; 2], mask_lo: [u64; 2], mask_hi: [u64; 2]) -> [u64; 2] {
    let occ = load(occ);
    let (hi, lo) = unpack(byte_reverse(occ), occ);
    let (t1, t0) = ray_bits(hi, lo, load(mask_hi), load(mask_lo));
    let (hi2, lo2) = unpack(t1, t0);
    store(v128_or(byte_reverse(hi2), lo2))
}

/// `bishop_attacks`: the four diagonals, given the two `Bitboard256` mask rows
/// as their low and high 128-bit halves.
///
/// The AVX2 form runs the two halves side by side in one 256-bit register over
/// a broadcast occupancy and ORs them together at the end. Both halves read
/// the same unpacked occupancy, and the closing unpack and byte reversal are
/// permutations, which distribute over OR, so the halves are ORed before them
/// here and the second permutation runs once.
#[inline(always)]
pub(super) fn bishop_attacks(occ: [u64; 2], mask_lo: &[u64; 4], mask_hi: &[u64; 4]) -> [u64; 2] {
    let occ = load(occ);
    let (hi, lo) = unpack(byte_reverse(occ), occ);
    let (a1, a0) = ray_bits(
        hi,
        lo,
        u64x2(mask_hi[0], mask_hi[1]),
        u64x2(mask_lo[0], mask_lo[1]),
    );
    let (b1, b0) = ray_bits(
        hi,
        lo,
        u64x2(mask_hi[2], mask_hi[3]),
        u64x2(mask_lo[2], mask_lo[3]),
    );
    let (hi2, lo2) = unpack(v128_or(a1, b1), v128_or(a0, b0));
    store(v128_or(byte_reverse(hi2), lo2))
}

/// `lane_byte_reverse`, for the single-ray and test helpers.
#[inline(always)]
pub(super) fn lane_byte_reverse(a: [u64; 2]) -> [u64; 2] {
    store(byte_reverse(load(a)))
}
