//! WebAssembly SIMD128 (`simd128`) post-FT kernels.
//!
//! Matches [`crate::simd::scalar_post_ft`] bit for bit while exploiting
//! `i32x4_dot_i16x8`, branchless LUT-based fused `find_nnz`, and 4-row tiled
//! `affine_u7`.

use core::arch::wasm32::*;

use crate::simd::scalar_post_ft;
use crate::types::HIDDEN_SIZE;

const WEIGHT_SCALE_BITS: u32 = 6;
const SQR_SHIFT: u32 = 19;
const SQR_MAX_ABS: u32 = 8192;
const EWM_CLAMP: i16 = 127 * 2;
const EWM_SHIFT: u32 = 9;

#[path = "wasm_sparse.rs"]
mod wasm_sparse;
#[allow(unused_imports)]
pub use wasm_sparse::*;
#[path = "wasm_affine.rs"]
mod wasm_affine;
#[allow(unused_imports)]
pub use wasm_affine::*;
#[path = "wasm_ewm.rs"]
mod wasm_ewm;
#[allow(unused_imports)]
pub use wasm_ewm::*;
#[path = "wasm_txd.rs"]
mod wasm_txd;
#[allow(unused_imports)]
pub use wasm_txd::*;

/// Clipped ReLU: `output = clamp(input >> 6, 0, 127)`.
#[inline]
pub fn clipped_relu(input: &[i32], output: &mut [u8]) {
    assert_eq!(input.len(), output.len());
    let len = input.len();
    let cap = u8x16_splat(127);
    let mut i = 0usize;
    // SAFETY: bounds checked by `i + 16 <= len` and `i + 8 <= len`.
    unsafe {
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr();
        while i + 16 <= len {
            let v0 = i32x4_shr(v128_load(in_ptr.add(i).cast::<v128>()), WEIGHT_SCALE_BITS);
            let v1 = i32x4_shr(
                v128_load(in_ptr.add(i + 4).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let v2 = i32x4_shr(
                v128_load(in_ptr.add(i + 8).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let v3 = i32x4_shr(
                v128_load(in_ptr.add(i + 12).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let p0 = i16x8_narrow_i32x4(v0, v1);
            let p1 = i16x8_narrow_i32x4(v2, v3);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p1), cap);
            v128_store(out_ptr.add(i).cast::<v128>(), bytes);
            i += 16;
        }
        if i + 8 <= len {
            let v0 = i32x4_shr(v128_load(in_ptr.add(i).cast::<v128>()), WEIGHT_SCALE_BITS);
            let v1 = i32x4_shr(
                v128_load(in_ptr.add(i + 4).cast::<v128>()),
                WEIGHT_SCALE_BITS,
            );
            let p0 = i16x8_narrow_i32x4(v0, v1);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p0), cap);
            v128_store64_lane::<0>(bytes, out_ptr.add(i).cast::<u64>());
            i += 8;
        }
    }
    if i < len {
        scalar_post_ft::clipped_relu(&input[i..], &mut output[i..]);
    }
}

/// Helper: compute `(min(|v|, 8192)^2) >> 19` as `i32x4` in `0..=128`.
#[inline(always)]
fn sqr_shift_i32x4(v: v128, max_abs: v128) -> v128 {
    let a = u32x4_min(i32x4_abs(v), max_abs);
    u32x4_shr(i32x4_mul(a, a), SQR_SHIFT)
}

/// Squared Clipped ReLU: `output = clamp((input as i64)^2 >> 19, 0, 127)`.
#[inline]
pub fn sqr_clipped_relu(input: &[i32], output: &mut [u8]) {
    assert_eq!(input.len(), output.len());
    let len = input.len();
    let max_abs = u32x4_splat(SQR_MAX_ABS);
    let cap = u8x16_splat(127);
    let mut i = 0usize;
    // SAFETY: bounds checked by `i + 16 <= len` and `i + 8 <= len`.
    unsafe {
        let in_ptr = input.as_ptr();
        let out_ptr = output.as_mut_ptr();
        while i + 16 <= len {
            let s0 = sqr_shift_i32x4(v128_load(in_ptr.add(i).cast::<v128>()), max_abs);
            let s1 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 4).cast::<v128>()), max_abs);
            let s2 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 8).cast::<v128>()), max_abs);
            let s3 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 12).cast::<v128>()), max_abs);
            let p0 = i16x8_narrow_i32x4(s0, s1);
            let p1 = i16x8_narrow_i32x4(s2, s3);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p1), cap);
            v128_store(out_ptr.add(i).cast::<v128>(), bytes);
            i += 16;
        }
        if i + 8 <= len {
            let s0 = sqr_shift_i32x4(v128_load(in_ptr.add(i).cast::<v128>()), max_abs);
            let s1 = sqr_shift_i32x4(v128_load(in_ptr.add(i + 4).cast::<v128>()), max_abs);
            let p0 = i16x8_narrow_i32x4(s0, s1);
            let bytes = u8x16_min(u8x16_narrow_i16x8(p0, p0), cap);
            v128_store64_lane::<0>(bytes, out_ptr.add(i).cast::<u64>());
            i += 8;
        }
    }
    if i < len {
        scalar_post_ft::sqr_clipped_relu(&input[i..], &mut output[i..]);
    }
}

/// Fused squared + linear clipped ReLU for SFNN `fc_0 -> fc_1`.
///
/// Writes `sqr_clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[..hidden1]`
/// and `clipped_relu(fc_0_out[..hidden1])` into `fc_1_in[hidden1..2 * hidden1]`,
/// zeroing any trailing padding in `fc_1_in[2 * hidden1..]`.
#[inline]
pub fn sqr_and_clipped_relu_into(fc_0_out: &[i32], fc_1_in: &mut [u8], hidden1: usize) {
    debug_assert!(fc_0_out.len() >= hidden1);
    debug_assert!(fc_1_in.len() >= 2 * hidden1);

    let max_abs = u32x4_splat(SQR_MAX_ABS);
    let cap = u8x16_splat(127);

    if hidden1 == 15 && fc_0_out.len() >= 16 && fc_1_in.len() == 32 {
        // SAFETY: `fc_0_out.len() >= 16` and `fc_1_in.len() == 32`, so storing
        // 16 bytes at offset 0 (`0..16`) and 16 bytes at offset 15 (`15..31`)
        // are both in bounds.
        unsafe {
            let in_ptr = fc_0_out.as_ptr();
            let out_ptr = fc_1_in.as_mut_ptr();
            let v0 = v128_load(in_ptr.cast::<v128>());
            let v1 = v128_load(in_ptr.add(4).cast::<v128>());
            let v2 = v128_load(in_ptr.add(8).cast::<v128>());
            let v3 = v128_load(in_ptr.add(12).cast::<v128>());

            let s0 = sqr_shift_i32x4(v0, max_abs);
            let s1 = sqr_shift_i32x4(v1, max_abs);
            let s2 = sqr_shift_i32x4(v2, max_abs);
            let s3 = sqr_shift_i32x4(v3, max_abs);
            let sqr_bytes = u8x16_min(
                u8x16_narrow_i16x8(i16x8_narrow_i32x4(s0, s1), i16x8_narrow_i32x4(s2, s3)),
                cap,
            );

            let l0 = i32x4_shr(v0, WEIGHT_SCALE_BITS);
            let l1 = i32x4_shr(v1, WEIGHT_SCALE_BITS);
            let l2 = i32x4_shr(v2, WEIGHT_SCALE_BITS);
            let l3 = i32x4_shr(v3, WEIGHT_SCALE_BITS);
            let lin_bytes = u8x16_min(
                u8x16_narrow_i16x8(i16x8_narrow_i32x4(l0, l1), i16x8_narrow_i32x4(l2, l3)),
                cap,
            );

            v128_store(out_ptr.cast::<v128>(), sqr_bytes);
            v128_store(out_ptr.add(15).cast::<v128>(), lin_bytes);
            *out_ptr.add(30) = 0;
            *out_ptr.add(31) = 0;
        }
        return;
    }

    if hidden1 == 8 && fc_0_out.len() >= 8 && fc_1_in.len() >= 16 {
        // SAFETY: `fc_0_out.len() >= 8` and `fc_1_in.len() >= 16`.
        unsafe {
            let in_ptr = fc_0_out.as_ptr();
            let out_ptr = fc_1_in.as_mut_ptr();
            let v0 = v128_load(in_ptr.cast::<v128>());
            let v1 = v128_load(in_ptr.add(4).cast::<v128>());

            let s0 = sqr_shift_i32x4(v0, max_abs);
            let s1 = sqr_shift_i32x4(v1, max_abs);
            let sqr_p = i16x8_narrow_i32x4(s0, s1);

            let l0 = i32x4_shr(v0, WEIGHT_SCALE_BITS);
            let l1 = i32x4_shr(v1, WEIGHT_SCALE_BITS);
            let lin_p = i16x8_narrow_i32x4(l0, l1);

            let both = u8x16_min(u8x16_narrow_i16x8(sqr_p, lin_p), cap);
            v128_store(out_ptr.cast::<v128>(), both);
        }
        return;
    }

    sqr_clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[..hidden1]);
    clipped_relu(&fc_0_out[..hidden1], &mut fc_1_in[hidden1..2 * hidden1]);
}
