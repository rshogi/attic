#[allow(unused_imports)]
use super::*;
use std::mem::MaybeUninit;

/// Branchless 4-bit mask -> packed `u16` lane offsets (`0..4`) for SIMD `find_nnz`.
#[repr(align(16))]
struct NnzLut([[u16; 4]; 16]);

static NNZ_LUT: NnzLut = NnzLut([
    [0, 0, 0, 0], // 0b0000
    [0, 0, 0, 0], // 0b0001
    [1, 0, 0, 0], // 0b0010
    [0, 1, 0, 0], // 0b0011
    [2, 0, 0, 0], // 0b0100
    [0, 2, 0, 0], // 0b0101
    [1, 2, 0, 0], // 0b0110
    [0, 1, 2, 0], // 0b0111
    [3, 0, 0, 0], // 0b1000
    [0, 3, 0, 0], // 0b1001
    [1, 3, 0, 0], // 0b1010
    [0, 1, 3, 0], // 0b1011
    [2, 3, 0, 0], // 0b1100
    [0, 2, 3, 0], // 0b1101
    [1, 2, 3, 0], // 0b1110
    [0, 1, 2, 3], // 0b1111
]);

/// Emit non-zero 4-byte chunk indices for a 16-byte `v128` vector into `nnz_out`
/// using a branchless 16-entry LUT + 64-bit lane store.
///
/// # Safety
/// `nnz_out` must have at least 4 writable `u16` slots.
#[inline(always)]
pub(super) unsafe fn emit_nnz_4(bytes: v128, zero: v128, base_v: v128, nnz_out: *mut u16) -> usize {
    unsafe {
        let eq = i32x4_eq(bytes, zero);
        let mask = (!i32x4_bitmask(eq)) & 0xF;
        let lut = v128_load64_zero(NNZ_LUT.0.as_ptr().add(mask as usize).cast::<u64>());
        let idx_v = i16x8_add(base_v, lut);
        v128_store64_lane::<0>(idx_v, nnz_out.cast::<u64>());
        mask.count_ones() as usize
    }
}

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`)
/// using precomputed non-zero 4-byte chunk indices `nnz`.
///
/// # Safety
/// Every index in `nnz` must be `< input.len() / 4`.
#[inline]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    unsafe {
        let in_dims = input.len();
        let out_dims = output.len();
        debug_assert_eq!(biases.len(), out_dims);
        debug_assert_eq!(in_dims % 32, 0);
        debug_assert_eq!(out_dims % 8, 0);
        debug_assert!(out_dims <= 64);
        debug_assert_eq!(weights_col.len(), in_dims * out_dims);

        let zero = i32x4_splat(0);
        let in_ptr = input.as_ptr();
        let nnz_ptr = nnz.as_ptr();
        let count = nnz.len();
        let w_ptr = weights_col.as_ptr();

        macro_rules! finish_4 {
            ($acc_lo:expr, $acc_hi:expr, $off:expr) => {{
                let lo = i32x4_shuffle::<0, 2, 4, 6>($acc_lo, $acc_hi);
                let hi = i32x4_shuffle::<1, 3, 5, 7>($acc_lo, $acc_hi);
                let b = v128_load(biases.as_ptr().add($off).cast::<v128>());
                v128_store(
                    output.as_mut_ptr().add($off).cast::<v128>(),
                    i32x4_add(i32x4_add(lo, hi), b),
                );
            }};
        }

        if out_dims == 16 {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            let mut a6 = zero;
            let mut a7 = zero;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
                let col = w_ptr.add(idx * 64);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));

                let w2 = v128_load(col.add(32).cast::<v128>());
                a4 = i32x4_add(a4, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xv));
                a5 = i32x4_add(a5, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xv));

                let w3 = v128_load(col.add(48).cast::<v128>());
                a6 = i32x4_add(a6, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xv));
                a7 = i32x4_add(a7, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xv));
            }
            finish_4!(a0, a1, 0);
            finish_4!(a2, a3, 4);
            finish_4!(a4, a5, 8);
            finish_4!(a6, a7, 12);
            return;
        }

        if out_dims == 8 {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut b0 = zero;
            let mut b1 = zero;
            let mut b2 = zero;
            let mut b3 = zero;
            let mut j = 0usize;
            while j + 2 <= count {
                let i0 = *nnz_ptr.add(j) as usize;
                let i1 = *nnz_ptr.add(j + 1) as usize;
                let xv0 =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(i0 * 4).cast::<u32>()));
                let xv1 =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(i1 * 4).cast::<u32>()));
                let c0 = w_ptr.add(i0 * 32);
                let c1 = w_ptr.add(i1 * 32);

                let w00 = v128_load(c0.cast::<v128>());
                let w10 = v128_load(c1.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w00), xv0));
                b0 = i32x4_add(b0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w10), xv1));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w00), xv0));
                b1 = i32x4_add(b1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w10), xv1));

                let w01 = v128_load(c0.add(16).cast::<v128>());
                let w11 = v128_load(c1.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w01), xv0));
                b2 = i32x4_add(b2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w11), xv1));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w01), xv0));
                b3 = i32x4_add(b3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w11), xv1));
                j += 2;
            }
            a0 = i32x4_add(a0, b0);
            a1 = i32x4_add(a1, b1);
            a2 = i32x4_add(a2, b2);
            a3 = i32x4_add(a3, b3);
            if j < count {
                let idx = *nnz_ptr.add(j) as usize;
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
                let col = w_ptr.add(idx * 32);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));
            }
            finish_4!(a0, a1, 0);
            finish_4!(a2, a3, 4);
            return;
        }

        if out_dims == 32 {
            for pass in 0..2 {
                let base_out = pass * 16;
                let tile_off = base_out * 4;
                let mut a0 = zero;
                let mut a1 = zero;
                let mut a2 = zero;
                let mut a3 = zero;
                let mut a4 = zero;
                let mut a5 = zero;
                let mut a6 = zero;
                let mut a7 = zero;
                for j in 0..count {
                    let idx = *nnz_ptr.add(j) as usize;
                    let xv = u16x8_extend_low_u8x16(v128_load32_splat(
                        in_ptr.add(idx * 4).cast::<u32>(),
                    ));
                    let col = w_ptr.add(idx * 128 + tile_off);

                    let w0 = v128_load(col.cast::<v128>());
                    a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                    a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                    let w1 = v128_load(col.add(16).cast::<v128>());
                    a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                    a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));

                    let w2 = v128_load(col.add(32).cast::<v128>());
                    a4 = i32x4_add(a4, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xv));
                    a5 = i32x4_add(a5, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xv));

                    let w3 = v128_load(col.add(48).cast::<v128>());
                    a6 = i32x4_add(a6, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xv));
                    a7 = i32x4_add(a7, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xv));
                }
                finish_4!(a0, a1, base_out);
                finish_4!(a2, a3, base_out + 4);
                finish_4!(a4, a5, base_out + 8);
                finish_4!(a6, a7, base_out + 12);
            }
            return;
        }

        // General path (`out_dims == 24, 48, 64`): tile 16 outputs per pass so
        // accumulators stay in registers.
        let col_stride = out_dims * 4;
        let mut base_out = 0usize;
        while base_out + 16 <= out_dims {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            let mut a6 = zero;
            let mut a7 = zero;
            let tile_off = base_out * 4;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
                let col = w_ptr.add(idx * col_stride + tile_off);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));

                let w2 = v128_load(col.add(32).cast::<v128>());
                a4 = i32x4_add(a4, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w2), xv));
                a5 = i32x4_add(a5, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w2), xv));

                let w3 = v128_load(col.add(48).cast::<v128>());
                a6 = i32x4_add(a6, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w3), xv));
                a7 = i32x4_add(a7, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w3), xv));
            }
            finish_4!(a0, a1, base_out);
            finish_4!(a2, a3, base_out + 4);
            finish_4!(a4, a5, base_out + 8);
            finish_4!(a6, a7, base_out + 12);
            base_out += 16;
        }
        if base_out < out_dims {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let tile_off = base_out * 4;
            for j in 0..count {
                let idx = *nnz_ptr.add(j) as usize;
                let xv =
                    u16x8_extend_low_u8x16(v128_load32_splat(in_ptr.add(idx * 4).cast::<u32>()));
                let col = w_ptr.add(idx * col_stride + tile_off);

                let w0 = v128_load(col.cast::<v128>());
                a0 = i32x4_add(a0, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w0), xv));
                a1 = i32x4_add(a1, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w0), xv));

                let w1 = v128_load(col.add(16).cast::<v128>());
                a2 = i32x4_add(a2, i32x4_dot_i16x8(i16x8_extend_low_i8x16(w1), xv));
                a3 = i32x4_add(a3, i32x4_dot_i16x8(i16x8_extend_high_i8x16(w1), xv));
            }
            finish_4!(a0, a1, base_out);
            finish_4!(a2, a3, base_out + 4);
        }
    }
}

/// Sparse-input `fc_0` kernel over column-major `weights_col` (`[in/4][out][4]`),
/// matching [`scalar_post_ft::affine`] bit for bit for 7-bit inputs (`0..=127`).
#[inline]
pub fn affine_u7_sparse(output: &mut [i32], biases: &[i32], weights_col: &[i8], input: &[u8]) {
    let in_dims = input.len();
    let out_dims = output.len();
    assert_eq!(biases.len(), out_dims);
    assert_eq!(in_dims % 32, 0);
    assert!(in_dims / 4 <= 1024);
    assert_eq!(out_dims % 8, 0);
    assert!(out_dims <= 64);
    assert_eq!(weights_col.len(), in_dims * out_dims);

    let mut nnz = [MaybeUninit::<u16>::uninit(); 1024 + 8];
    let mut count = 0usize;
    let zero = i32x4_splat(0);
    let in_ptr = input.as_ptr();
    let nnz_ptr = nnz.as_mut_ptr().cast::<u16>();
    let num_chunks16 = in_dims / 16;

    // SAFETY: `in_dims` is a multiple of 32, `nnz` has `1024 + 8` slack slots.
    unsafe {
        let mut base_v = i16x8_splat(0);
        let step_v = i16x8_splat(4);
        for g in 0..num_chunks16 {
            let v = v128_load(in_ptr.add(g * 16).cast::<v128>());
            count += emit_nnz_4(v, zero, base_v, nnz_ptr.add(count));
            base_v = i16x8_add(base_v, step_v);
        }
        let nnz_slice = core::slice::from_raw_parts(nnz_ptr, count);
        affine_u7_sparse_with_nnz(output, biases, weights_col, input, nnz_slice);
    }
}
