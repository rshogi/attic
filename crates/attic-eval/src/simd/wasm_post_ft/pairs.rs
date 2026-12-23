//! Sparse-input `fc_0` over `i16` input pairs, for the standard (`nnue_standard`)
//! shapes on WebAssembly SIMD128.
//!
//! The standard shapes feed fc_0 `clamp(acc, 0, 127)` straight off the
//! accumulator, so the input is already an `i16` array in memory and no byte
//! narrowing is needed. The weights are kept at load time as `i16` in the layout
//! `[input pair][output][2]`: one 16-byte load holds four outputs' weights for
//! one pair of inputs, which is exactly what a pair of `i16` multiplies wants.
//!
//! For every non-zero input *pair* (the chunk is two inputs wide, half the
//! granularity of the byte kernel in [`super::sparse`]) and a group of four
//! outputs, `i16x8_mul` of the weight vector with the splatted `(x0, x1)` gives
//! `[w[o][0]*x0, w[o][1]*x1]` per output, exactly (`|w| <= 128`, `x <= 127`, so
//! `|w*x| <= 16256`). Two pairs' products are added in `i16` before widening
//! (`<= 32512` in magnitude, so still exact) and `i32x4_extadd_pairwise_i16x8`
//! folds each output's two lanes into the `i32` accumulator. There is no
//! horizontal reduction at the end, and nothing to unscale or flush: the whole
//! sum is at most `4096 * 16256`, far inside `i32`.
//!
//! The result is bit-identical to [`crate::simd::scalar_post_ft::affine`] for
//! every input in `0..=127`.

use core::arch::wasm32::*;

/// `i16` lanes per 4-output group of one input pair.
const GROUP: usize = 8;

/// Accumulate `N` groups (`4 * N` outputs) starting at output `base`.
///
/// # Safety
/// `nnz[..count]` are valid pair indices of `input`/`weights`; `stride` is the
/// distance in `i16`s between consecutive pairs' rows (`out_dims * 2`); the output
/// range `[base, base + 4 * N)` lies inside `biases`/`output`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pass<const N: usize>(
    nnz: *const u16,
    count: usize,
    input: *const i16,
    weights: *const i16,
    stride: usize,
    base: usize,
    biases: *const i32,
    output: *mut i32,
) {
    // SAFETY: the caller upholds this function's `# Safety` contract.
    unsafe {
        let tile = weights.add(base * 2);
        let mut acc = [i32x4_splat(0); N];
        let mut j = 0usize;
        while j + 2 <= count {
            let i0 = *nnz.add(j) as usize;
            let i1 = *nnz.add(j + 1) as usize;
            let x0 = v128_load32_splat(input.add(i0 * 2).cast::<u32>());
            let x1 = v128_load32_splat(input.add(i1 * 2).cast::<u32>());
            let c0 = tile.add(i0 * stride);
            let c1 = tile.add(i1 * stride);
            for (k, a) in acc.iter_mut().enumerate() {
                let w0 = v128_load(c0.add(k * GROUP).cast::<v128>());
                let w1 = v128_load(c1.add(k * GROUP).cast::<v128>());
                let m = i16x8_add(i16x8_mul(w0, x0), i16x8_mul(w1, x1));
                *a = i32x4_add(*a, i32x4_extadd_pairwise_i16x8(m));
            }
            j += 2;
        }
        if j < count {
            let i0 = *nnz.add(j) as usize;
            let x0 = v128_load32_splat(input.add(i0 * 2).cast::<u32>());
            let c0 = tile.add(i0 * stride);
            for (k, a) in acc.iter_mut().enumerate() {
                let w0 = v128_load(c0.add(k * GROUP).cast::<v128>());
                *a = i32x4_add(*a, i32x4_extadd_pairwise_i16x8(i16x8_mul(w0, x0)));
            }
        }
        for (k, a) in acc.into_iter().enumerate() {
            let b = v128_load(biases.add(base + k * 4).cast::<v128>());
            v128_store(output.add(base + k * 4).cast::<v128>(), i32x4_add(a, b));
        }
    }
}

/// `output[o] = biases[o] + Σ weights[o][i] * input[i]` for inputs in `0..=127`,
/// over `weights` laid out `[input pair][output][2]` (`i16`, from the row-major
/// `i8` weights). `nnz` lists the input pairs that are not both zero, as
/// [`super::clip_i16_to_u7_pairs_with_nnz_ptr`] finds them.
///
/// `output.len()` must be a multiple of 4, and `weights.len() == input.len() * output.len()`.
///
/// # Safety
/// Every index in `nnz` must be `< input.len() / 2`.
#[inline]
pub unsafe fn affine_u7_pairs(
    output: &mut [i32],
    biases: &[i32],
    weights: &[i16],
    input: &[i16],
    nnz: &[u16],
) {
    let out_dims = output.len();
    assert_eq!(biases.len(), out_dims);
    assert_eq!(out_dims % 4, 0);
    assert_eq!(input.len().checked_mul(out_dims), Some(weights.len()));
    debug_assert!(input.iter().all(|&x| (0..=127).contains(&x)));
    debug_assert!(nnz.iter().all(|&i| (i as usize) < input.len() / 2));
    if nnz.is_empty() || out_dims == 0 {
        output.copy_from_slice(biases);
        return;
    }

    // SAFETY: every index is `< input.len() / 2`, so each row read stays inside `weights`
    // (`input.len() * out_dims` lanes, row stride `out_dims * 2`), and `biases`/`output` have
    // `out_dims` (a multiple of 4) elements.
    unsafe {
        let count = nnz.len();
        let nnz = nnz.as_ptr();
        let (inp, w) = (input.as_ptr(), weights.as_ptr());
        let (b, o) = (biases.as_ptr(), output.as_mut_ptr());
        let stride = out_dims * 2;
        let mut base = 0usize;
        while out_dims - base >= 32 {
            pass::<8>(nnz, count, inp, w, stride, base, b, o);
            base += 32;
        }
        match (out_dims - base) / 4 {
            0 => {}
            1 => pass::<1>(nnz, count, inp, w, stride, base, b, o),
            2 => pass::<2>(nnz, count, inp, w, stride, base, b, o),
            3 => pass::<3>(nnz, count, inp, w, stride, base, b, o),
            4 => pass::<4>(nnz, count, inp, w, stride, base, b, o),
            5 => pass::<5>(nnz, count, inp, w, stride, base, b, o),
            6 => pass::<6>(nnz, count, inp, w, stride, base, b, o),
            _ => pass::<7>(nnz, count, inp, w, stride, base, b, o),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::scalar_post_ft;

    /// Repack row-major `i8` weights as `[pair][output][2]` `i16`.
    fn pack(weights: &[i8], out_dims: usize, in_dims: usize) -> Vec<i16> {
        let mut packed = vec![0i16; in_dims * out_dims];
        for p in 0..in_dims / 2 {
            for o in 0..out_dims {
                for k in 0..2 {
                    packed[(p * out_dims + o) * 2 + k] =
                        i16::from(weights[o * in_dims + p * 2 + k]);
                }
            }
        }
        packed
    }

    fn check(out_dims: usize, in_dims: usize, weights: &[i8], input: &[i16]) {
        let biases: Vec<i32> = (0..out_dims as i32).map(|i| i * 1_000 - 7_000).collect();
        let bytes: Vec<u8> = input.iter().map(|&x| x as u8).collect();
        let mut want = vec![0i32; out_dims];
        scalar_post_ft::affine(&mut want, &biases, weights, &bytes, in_dims, in_dims);
        let mut got = vec![0i32; out_dims];
        let nnz: Vec<u16> = (0..in_dims as u16 / 2)
            .filter(|&p| input[p as usize * 2] != 0 || input[p as usize * 2 + 1] != 0)
            .collect();
        let packed = pack(weights, out_dims, in_dims);
        // SAFETY: every index is below `in_dims / 2`.
        unsafe { affine_u7_pairs(&mut got, &biases, &packed, input, &nnz) };
        assert_eq!(got, want, "out {out_dims} in {in_dims}");
    }

    #[test]
    fn pairs_match_the_scalar_affine_on_random_and_extreme_inputs() {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 11
        };
        for (out_dims, in_dims) in [
            (32, 512),
            (32, 256),
            (4, 16),
            (8, 32),
            (28, 64),
            (36, 128),
            (64, 2048),
        ] {
            for round in 0..40u32 {
                let weights: Vec<i8> = (0..out_dims * in_dims)
                    .map(|_| match round % 4 {
                        // Both extremes, including -128 whose pair sums are the tightest.
                        0 => {
                            if next() & 1 == 0 {
                                -128
                            } else {
                                127
                            }
                        }
                        1 => -128,
                        _ => (next() % 256) as u8 as i8,
                    })
                    .collect();
                let input: Vec<i16> = (0..in_dims)
                    .map(|_| match (round % 3, next() % 4) {
                        (0, _) => 127,
                        (1, 0) => 127,
                        (1, 1) => 0,
                        (2, 0 | 1) => 0,
                        _ => (next() % 128) as i16,
                    })
                    .collect();
                check(out_dims, in_dims, &weights, &input);
            }
            // Every input zero, and every input at the ceiling.
            let weights: Vec<i8> = (0..out_dims * in_dims).map(|_| -128).collect();
            check(out_dims, in_dims, &weights, &vec![0i16; in_dims]);
            check(out_dims, in_dims, &weights, &vec![127i16; in_dims]);
        }
    }
}
