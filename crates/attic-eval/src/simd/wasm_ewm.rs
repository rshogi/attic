use super::wasm_sparse::emit_nnz_4;
#[allow(unused_imports)]
use super::*;

/// Standard NNUE output transform: clip `i16` accumulator to `[0, 127]` `u8`.
#[inline]
pub fn clip_i16_to_u7(half: &[i16], out: &mut [u8]) {
    assert_eq!(half.len(), out.len());
    let len = half.len();
    let cap = u8x16_splat(127);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= len` guarantees 16 `i16` reads and 16 `u8` writes.
    unsafe {
        let in_ptr = half.as_ptr();
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= len {
            let v0 = v128_load(in_ptr.add(j).cast::<v128>());
            let v1 = v128_load(in_ptr.add(j + 8).cast::<v128>());
            let bytes = u8x16_min(u8x16_narrow_i16x8(v0, v1), cap);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            j += 16;
        }
    }
    while j < len {
        out[j] = half[j].clamp(0, 127) as u8;
        j += 1;
    }
}

/// Fused standard NNUE `clip_i16_to_u7` + branchless `find_nnz` for one perspective.
///
/// # Safety
/// - `half_ptr` must be valid for `HIDDEN_SIZE` `i16` reads.
/// - `out_ptr` must be valid for `HIDDEN_SIZE` `u8` writes.
/// - `nnz_out` must be valid for `HIDDEN_SIZE / 4 + 4` `u16` writes.
#[inline]
pub unsafe fn clip_i16_to_u7_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const { assert!(HIDDEN_SIZE.is_multiple_of(16)) };
        let cap = u8x16_splat(127);
        let zero = i32x4_splat(0);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let mut j = 0usize;
        while j < HIDDEN_SIZE {
            let v0 = v128_load(half_ptr.add(j).cast::<v128>());
            let v1 = v128_load(half_ptr.add(j + 8).cast::<v128>());
            let bytes = u8x16_min(u8x16_narrow_i16x8(v0, v1), cap);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
    }
}

/// Pairwise element-wise multiply for one perspective (`[0, 254]`, `>> 9`).
#[inline]
pub fn ewm_one_perspective(half: &[i16], out: &mut [u8]) {
    const HALF: usize = HIDDEN_SIZE / 2;
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(EWM_CLAMP);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= HALF` guarantees both halves and `out` are in bounds.
    unsafe {
        let lo_ptr = half.as_ptr();
        let hi_ptr = half.as_ptr().add(HALF);
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), EWM_SHIFT);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), EWM_SHIFT);

            v128_store(out_ptr.add(j).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
            j += 16;
        }
    }
    while j < HALF {
        let s0 = (half[j] as i32).clamp(0, EWM_CLAMP as i32);
        let s1 = (half[j + HALF] as i32).clamp(0, EWM_CLAMP as i32);
        out[j] = ((s0 * s1) >> EWM_SHIFT) as u8;
        j += 1;
    }
}

/// Fused pairwise element-wise multiply + branchless `find_nnz` for one perspective.
///
/// # Safety
/// - `half_ptr` must be valid for `HIDDEN_SIZE` `i16` reads.
/// - `out_ptr` must be valid for `HIDDEN_SIZE / 2` `u8` writes.
/// - `nnz_out` must be valid for `HIDDEN_SIZE / 8 + 4` `u16` writes.
#[inline]
pub unsafe fn ewm_one_perspective_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const HALF: usize = HIDDEN_SIZE / 2;
        const { assert!(HALF.is_multiple_of(16)) };
        let zero = i16x8_splat(0);
        let max_v = i16x8_splat(EWM_CLAMP);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let lo_ptr = half_ptr;
        let hi_ptr = half_ptr.add(HALF);
        let mut j = 0usize;
        while j < HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), EWM_SHIFT);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), EWM_SHIFT);

            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
    }
}

/// Pairwise element-wise multiply for one perspective at file scale (`[0, 127]`, `>> 7`).
///
/// Since `0 <= a, b <= 127`, `a * b <= 16_129` fits in signed `i16`, so
/// `u16x8_shr(i16x8_mul(a, b), 7)` is exact with no widening to `i32`.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub fn ewm_one_perspective_file_scale(half: &[i16], out: &mut [u8]) {
    const HALF: usize = HIDDEN_SIZE / 2;
    assert_eq!(half.len(), HIDDEN_SIZE);
    assert_eq!(out.len(), HALF);
    let zero = i16x8_splat(0);
    let max_v = i16x8_splat(127);
    let mut j = 0usize;
    // SAFETY: `j + 16 <= HALF` guarantees both halves and `out` are in bounds.
    unsafe {
        let lo_ptr = half.as_ptr();
        let hi_ptr = half.as_ptr().add(HALF);
        let out_ptr = out.as_mut_ptr();
        while j + 16 <= HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), 7);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), 7);

            v128_store(out_ptr.add(j).cast::<v128>(), u8x16_narrow_i16x8(q0, q1));
            j += 16;
        }
    }
    while j < HALF {
        let s0 = (half[j] as i32).clamp(0, 127);
        let s1 = (half[j + HALF] as i32).clamp(0, 127);
        out[j] = ((s0 * s1) >> 7) as u8;
        j += 1;
    }
}

/// [`ewm_one_perspective_file_scale`] fused with branchless SIMD `find_nnz`
/// over 4-byte chunks of `out`.
///
/// # Safety
/// `half_ptr` must be readable for `HIDDEN_SIZE` `i16`, `out_ptr` writable for
/// `HIDDEN_SIZE / 2` bytes, and `nnz_out` writable for at least
/// `HIDDEN_SIZE / 8 + 8` `u16` elements.
#[cfg(feature = "sfnn_threat")]
#[inline]
pub unsafe fn ewm_one_perspective_file_scale_with_nnz_ptr(
    half_ptr: *const i16,
    out_ptr: *mut u8,
    nnz_out: *mut u16,
    base_chunk: u16,
) -> usize {
    unsafe {
        const HALF: usize = HIDDEN_SIZE / 2;
        const { assert!(HALF.is_multiple_of(16)) };
        let zero = i16x8_splat(0);
        let max_v = i16x8_splat(127);
        let step_v = i16x8_splat(4);
        let mut base_v = i16x8_splat(base_chunk as i16);
        let mut count = 0usize;
        let lo_ptr = half_ptr;
        let hi_ptr = half_ptr.add(HALF);
        let mut j = 0usize;
        while j < HALF {
            let a0 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let b0 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j).cast::<v128>()), zero),
                max_v,
            );
            let q0 = u16x8_shr(i16x8_mul(a0, b0), 7);

            let a1 = i16x8_min(
                i16x8_max(v128_load(lo_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let b1 = i16x8_min(
                i16x8_max(v128_load(hi_ptr.add(j + 8).cast::<v128>()), zero),
                max_v,
            );
            let q1 = u16x8_shr(i16x8_mul(a1, b1), 7);

            let bytes = u8x16_narrow_i16x8(q0, q1);
            v128_store(out_ptr.add(j).cast::<v128>(), bytes);
            count += emit_nnz_4(bytes, zero, base_v, nnz_out.add(count));
            base_v = i16x8_add(base_v, step_v);
            j += 16;
        }
        count
    }
}
