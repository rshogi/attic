//! The dense layers over one four-way dot product, compiled once with `sdot` and once without.

use std::arch::aarch64::*;
use std::array::from_fn;

/// `sum[o] += sum(weights[4 * o + j] * input[4 * o + j])` for the four `j`, without `sdot`.
#[inline]
#[target_feature(enable = "neon")]
fn dot4_widening(sum: int32x4_t, weights: int8x16_t, input: int8x16_t) -> int32x4_t {
    let low = vmull_s8(vget_low_s8(weights), vget_low_s8(input));
    let high = vmull_high_s8(weights, input);
    vpadalq_s16(sum, vpaddq_s16(low, high))
}

/// The kernels over one dot product. A macro, not a generic function: each variant is compiled
/// whole with its own CPU features, so the dot product always inlines.
///
/// `$full_from` is how many of every 256 chunks must be listed for `sparse` to take all of them
/// instead, which needs no index: first for 32 outputs, then for fewer.
macro_rules! dense_kernels {
    ($name:ident, $features:literal, $dot4:path, $full_from:expr) => {
        pub(super) mod $name {
            use super::*;

            /// Add the products of one 4-byte input chunk, repeated in `x`, to `4 * R` outputs.
            ///
            /// # Safety
            /// `block` must be readable for `16 * R` bytes.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn add_chunk<const R: usize>(
                sums: &mut [int32x4_t; R],
                block: *const i8,
                x: uint32x4_t,
            ) {
                let x = vreinterpretq_s8_u32(x);
                for (k, sum) in sums.iter_mut().enumerate() {
                    // SAFETY: `16 * k + 16 <= 16 * R`.
                    *sum = $dot4(*sum, unsafe { vld1q_s8(block.add(16 * k)) }, x);
                }
            }

            /// `out = biases + sums`.
            ///
            /// # Safety
            /// `biases` must be readable and `out` writable for `4 * R` values.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn finish<const R: usize, const U: usize>(
                sums: [[int32x4_t; R]; U],
                biases: *const i32,
                out: *mut i32,
            ) {
                for k in 0..R {
                    // SAFETY: `4 * k + 4 <= 4 * R`.
                    unsafe {
                        let mut total = vld1q_s32(biases.add(4 * k));
                        for set in &sums {
                            total = vaddq_s32(total, set[k]);
                        }
                        vst1q_s32(out.add(4 * k), total);
                    }
                }
            }

            /// `4 * R` outputs from the chunks in `nnz`, `U` chunks at a time, each into sums of
            /// its own so that none waits for the one before.
            ///
            /// # Safety
            /// `biases` and `out` must hold `4 * R` values, every index in `nnz` must name a
            /// chunk of `x`, and `w` must hold `16 * R` bytes from `stride` times each index.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn sparse_block<const R: usize, const U: usize>(
                out: *mut i32,
                biases: *const i32,
                w: *const i8,
                stride: usize,
                x: *const u8,
                nnz: &[u16],
            ) {
                let mut sums = [[vdupq_n_s32(0); R]; U];
                let (groups, rest) = nnz.as_chunks::<U>();
                // SAFETY: as the caller promises.
                unsafe {
                    let chunk = |i: usize| vld1q_dup_u32(x.add(4 * i).cast::<u32>());
                    for group in groups {
                        for (set, &i) in sums.iter_mut().zip(group) {
                            let i = usize::from(i);
                            add_chunk(set, w.add(stride * i), chunk(i));
                        }
                    }
                    for (set, &i) in sums.iter_mut().zip(rest) {
                        let i = usize::from(i);
                        add_chunk(set, w.add(stride * i), chunk(i));
                    }
                    finish(sums, biases, out);
                }
            }

            /// `4 * R` outputs from all `chunks` chunks of `x`, a multiple of four. One load
            /// serves four chunks, and nothing is looked up.
            ///
            /// # Safety
            /// `biases` and `out` must hold `4 * R` values, `x` `4 * chunks` bytes, and `w`
            /// `16 * R` bytes from `stride` times each chunk's index.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn full_block<const R: usize>(
                out: *mut i32,
                biases: *const i32,
                w: *const i8,
                stride: usize,
                x: *const u8,
                chunks: usize,
            ) {
                let mut sums = [[vdupq_n_s32(0); R]; 4];
                for i in (0..chunks).step_by(4) {
                    // SAFETY: as the caller promises, `i + 4 <= chunks`.
                    unsafe {
                        let four = vreinterpretq_u32_u8(vld1q_u8(x.add(4 * i)));
                        let block = |j: usize| w.add(stride * (i + j));
                        let [s0, s1, s2, s3] = &mut sums;
                        add_chunk(s0, block(0), vdupq_laneq_u32::<0>(four));
                        add_chunk(s1, block(1), vdupq_laneq_u32::<1>(four));
                        add_chunk(s2, block(2), vdupq_laneq_u32::<2>(four));
                        add_chunk(s3, block(3), vdupq_laneq_u32::<3>(four));
                    }
                }
                // SAFETY: as the caller promises.
                unsafe { finish(sums, biases, out) }
            }

            fn check(output: &[i32], biases: &[i32], weights: &[i8], input: &[u8]) {
                assert!(output.len().is_multiple_of(8) && input.len().is_multiple_of(16));
                assert_eq!(biases.len(), output.len());
                assert_eq!(Some(weights.len()), output.len().checked_mul(input.len()));
            }

            /// # Safety
            /// Every index in `nnz` must be below `input.len() / 4`.
            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) unsafe fn sparse(
                output: &mut [i32],
                biases: &[i32],
                weights: &[i8],
                input: &[u8],
                nnz: &[u16],
            ) {
                check(output, biases, weights, input);
                if input.is_empty() || output.is_empty() {
                    output.copy_from_slice(biases);
                    return;
                }
                debug_assert!(nnz.iter().all(|&i| usize::from(i) < input.len() / 4));
                let full_from = $full_from[usize::from(output.len() < 32)];
                if nnz.len() * 256 >= input.len() / 4 * full_from {
                    return full(output, biases, weights, input);
                }
                let stride = 4 * output.len();
                let (o, b) = (output.as_mut_ptr(), biases.as_ptr());
                let (w, x) = (weights.as_ptr(), input.as_ptr());
                // SAFETY: the lengths were checked, and the caller answers for `nnz`.
                unsafe {
                    match output.len() {
                        8 => sparse_block::<2, 4>(o, b, w, stride, x, nnz),
                        16 => sparse_block::<4, 4>(o, b, w, stride, x, nnz),
                        32 => sparse_block::<8, 2>(o, b, w, stride, x, nnz),
                        n => {
                            for j in (0..n).step_by(8) {
                                let (o, b, w) = (o.add(j), b.add(j), w.add(4 * j));
                                sparse_block::<2, 4>(o, b, w, stride, x, nnz);
                            }
                        }
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) fn full(output: &mut [i32], biases: &[i32], weights: &[i8], input: &[u8]) {
                check(output, biases, weights, input);
                if input.is_empty() || output.is_empty() {
                    output.copy_from_slice(biases);
                    return;
                }
                let (stride, chunks) = (4 * output.len(), input.len() / 4);
                let (o, b) = (output.as_mut_ptr(), biases.as_ptr());
                let (w, x) = (weights.as_ptr(), input.as_ptr());
                // SAFETY: the lengths were checked.
                unsafe {
                    match output.len() {
                        16 => full_block::<4>(o, b, w, stride, x, chunks),
                        // Four sets of sums for all 32 outputs do not fit the registers.
                        n => {
                            for j in (0..n).step_by(8) {
                                let (o, b, w) = (o.add(j), b.add(j), w.add(4 * j));
                                full_block::<2>(o, b, w, stride, x, chunks);
                            }
                        }
                    }
                }
            }

            /// Four rows of `IN` weights, a multiple of sixteen, against `x`.
            ///
            /// # Safety
            /// `x` and each row must be readable for `IN` bytes.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn four_rows<const IN: usize>(rows: [*const i8; 4], x: *const u8) -> int32x4_t {
                let mut sums = [vdupq_n_s32(0); 4];
                for i in (0..IN).step_by(16) {
                    // SAFETY: `i + 16 <= IN`.
                    unsafe {
                        let x = vreinterpretq_s8_u8(vld1q_u8(x.add(i)));
                        for (sum, row) in sums.iter_mut().zip(rows) {
                            *sum = $dot4(*sum, vld1q_s8(row.add(i)), x);
                        }
                    }
                }
                let [a, b, c, d] = sums;
                vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
            }

            /// [`four_rows`] for eight inputs: two rows to a register.
            ///
            /// # Safety
            /// `x` and each row must be readable for eight bytes.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn four_rows_of_8(rows: [*const i8; 4], x: *const u8) -> int32x4_t {
                // SAFETY: as the caller promises.
                unsafe {
                    let x = vreinterpretq_s8_u8(vcombine_u8(vld1_u8(x), vld1_u8(x)));
                    let [a, b, c, d] = from_fn(|k| vld1_s8(rows[k]));
                    let zero = vdupq_n_s32(0);
                    let ab = $dot4(zero, vcombine_s8(a, b), x);
                    let cd = $dot4(zero, vcombine_s8(c, d), x);
                    vpaddq_s32(ab, cd)
                }
            }

            /// One row of `n` weights against `x`.
            ///
            /// # Safety
            /// `x` and `row` must be readable for `n` bytes.
            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn one_row(row: *const i8, x: *const u8, n: usize) -> i32 {
                let mut sums = [vdupq_n_s32(0); 2];
                let whole = n / 16;
                // SAFETY: every access is below `n`.
                unsafe {
                    for i in 0..whole {
                        let bytes = vreinterpretq_s8_u8(vld1q_u8(x.add(16 * i)));
                        sums[i % 2] = $dot4(sums[i % 2], vld1q_s8(row.add(16 * i)), bytes);
                    }
                    let tail = (16 * whole..n)
                        .map(|i| i32::from(*row.add(i)) * i32::from(*x.add(i)))
                        .sum::<i32>();
                    vaddvq_s32(vaddq_s32(sums[0], sums[1])).wrapping_add(tail)
                }
            }

            #[inline]
            #[target_feature(enable = $features)]
            pub(crate) fn affine(
                output: &mut [i32],
                biases: &[i32],
                weights: &[i8],
                input: &[u8],
                in_dims: usize,
                padded_in: usize,
            ) {
                assert_eq!(biases.len(), output.len());
                assert_eq!(weights.len(), output.len() * padded_in);
                assert!(in_dims <= padded_in && in_dims <= input.len());
                let x = input.as_ptr();
                let row = |j: usize| weights[j * padded_in..][..padded_in].as_ptr();
                let (fours, _) = output.as_chunks_mut::<4>();
                let done = if matches!(in_dims, 8 | 16 | 32 | 64) {
                    4 * fours.len()
                } else {
                    0
                };
                for (j, out) in fours[..done / 4].iter_mut().enumerate() {
                    let rows = from_fn(|k| row(4 * j + k));
                    // SAFETY: the input and every row have `in_dims` bytes, `biases` and
                    // `output` the same length.
                    unsafe {
                        let sums = match in_dims {
                            8 => four_rows_of_8(rows, x),
                            16 => four_rows::<16>(rows, x),
                            32 => four_rows::<32>(rows, x),
                            _ => four_rows::<64>(rows, x),
                        };
                        let bias = vld1q_s32(biases.as_ptr().add(4 * j));
                        vst1q_s32(out.as_mut_ptr(), vaddq_s32(bias, sums));
                    }
                }
                for (j, out) in output.iter_mut().enumerate().skip(done) {
                    // SAFETY: as above.
                    *out = biases[j].wrapping_add(unsafe { one_row(row(j), x, in_dims) });
                }
            }
        }
    };
}

// Measured on an M1 with the layer sizes of the standard shapes. With `sdot` a chunk costs its
// loads, of which a listed one has two more (its index and its bytes): next to the 128 bytes of
// weights of 32 outputs that is little, next to the 32 bytes of eight it is much. Without
// `sdot` the arithmetic decides, and skipping it pays for longer.
dense_kernels!(sdot, "neon,dotprod", vdotq_s32, [204, 136]);
dense_kernels!(widening, "neon", dot4_widening, [212, 205]);
