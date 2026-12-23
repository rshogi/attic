//! Sparse-input affine transform over a precomputed list of non-zero chunks.

use super::*;

/// Sparse-input `fc_0` affine transform consuming precomputed non-zero 4-byte
/// chunk indices `nnz` (produced during the fused FT output transform).
///
/// # Safety
/// The running CPU must support `avx2` (and `avxvnni` when compiled with
/// `target_feature = "avxvnni"`). Every index in `nnz` must be `< input.len() / 4`.
#[inline]
#[target_feature(enable = "avx2")]
#[cfg_attr(target_feature = "avxvnni", target_feature(enable = "avxvnni"))]
pub unsafe fn affine_u7_sparse_with_nnz(
    output: &mut [i32],
    biases: &[i32],
    weights_col: &[i8],
    input: &[u8],
    nnz: &[u16],
) {
    let in_dims = input.len();
    let out_dims = output.len();
    debug_assert_eq!(biases.len(), out_dims);
    debug_assert_eq!(in_dims % 32, 0);
    debug_assert!(in_dims / 4 <= 1024);
    debug_assert_eq!(out_dims % 8, 0);
    debug_assert!(out_dims <= 64);
    debug_assert_eq!(weights_col.len(), in_dims * out_dims);

    let in32 = input.as_ptr().cast::<i32>();
    let w = weights_col.as_ptr();
    let nnz_ptr = nnz.as_ptr();
    let count = nnz.len();
    let out_regs = out_dims / 8;
    let col_stride = out_dims * 4;
    let zero = _mm256_setzero_si256();

    // Specialized fast path for `out_dims == 16` (2 YMM accumulators: Rijin, SFNN-1024/1536/2304, HalfKP-768).
    // SAFETY: caller guarantees every index in `nnz` is `< in_dims / 4`.
    unsafe {
        if out_regs == 2 {
            let mut acc0 = _mm256_loadu_si256(biases.as_ptr().cast::<__m256i>());
            let mut acc1 = _mm256_loadu_si256(biases.as_ptr().add(8).cast::<__m256i>());
            #[cfg(target_feature = "avxvnni")]
            {
                // 4x unrolled with 8 independent YMM accumulators to hide vpdpbusd latency.
                let mut acc0b = zero;
                let mut acc1b = zero;
                let mut acc0c = zero;
                let mut acc1c = zero;
                let mut acc0d = zero;
                let mut acc1d = zero;
                let mut j = 0usize;
                while j + 3 < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let i1 = *nnz_ptr.add(j + 1) as usize;
                    let i2 = *nnz_ptr.add(j + 2) as usize;
                    let i3 = *nnz_ptr.add(j + 3) as usize;
                    let in0 = _mm256_set1_epi32(*in32.add(i0));
                    let in1 = _mm256_set1_epi32(*in32.add(i1));
                    let in2 = _mm256_set1_epi32(*in32.add(i2));
                    let in3 = _mm256_set1_epi32(*in32.add(i3));
                    let c0 = w.add(i0 * 64);
                    let c1 = w.add(i1 * 64);
                    let c2 = w.add(i2 * 64);
                    let c3 = w.add(i3 * 64);
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        in0,
                        _mm256_loadu_si256(c0.cast::<__m256i>()),
                    );
                    acc1 = _mm256_dpbusd_avx_epi32(
                        acc1,
                        in0,
                        _mm256_loadu_si256(c0.add(32).cast::<__m256i>()),
                    );
                    acc0b = _mm256_dpbusd_avx_epi32(
                        acc0b,
                        in1,
                        _mm256_loadu_si256(c1.cast::<__m256i>()),
                    );
                    acc1b = _mm256_dpbusd_avx_epi32(
                        acc1b,
                        in1,
                        _mm256_loadu_si256(c1.add(32).cast::<__m256i>()),
                    );
                    acc0c = _mm256_dpbusd_avx_epi32(
                        acc0c,
                        in2,
                        _mm256_loadu_si256(c2.cast::<__m256i>()),
                    );
                    acc1c = _mm256_dpbusd_avx_epi32(
                        acc1c,
                        in2,
                        _mm256_loadu_si256(c2.add(32).cast::<__m256i>()),
                    );
                    acc0d = _mm256_dpbusd_avx_epi32(
                        acc0d,
                        in3,
                        _mm256_loadu_si256(c3.cast::<__m256i>()),
                    );
                    acc1d = _mm256_dpbusd_avx_epi32(
                        acc1d,
                        in3,
                        _mm256_loadu_si256(c3.add(32).cast::<__m256i>()),
                    );
                    j += 4;
                }
                acc0 = _mm256_add_epi32(
                    _mm256_add_epi32(acc0, acc0b),
                    _mm256_add_epi32(acc0c, acc0d),
                );
                acc1 = _mm256_add_epi32(
                    _mm256_add_epi32(acc1, acc1b),
                    _mm256_add_epi32(acc1c, acc1d),
                );
                while j < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let in0 = _mm256_set1_epi32(*in32.add(i0));
                    let c0 = w.add(i0 * 64);
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        in0,
                        _mm256_loadu_si256(c0.cast::<__m256i>()),
                    );
                    acc1 = _mm256_dpbusd_avx_epi32(
                        acc1,
                        in0,
                        _mm256_loadu_si256(c0.add(32).cast::<__m256i>()),
                    );
                    j += 1;
                }
            }
            #[cfg(not(target_feature = "avxvnni"))]
            {
                let ones = _mm256_set1_epi16(1);
                let mut acc0b = zero;
                let mut acc1b = zero;
                let mut j = 0usize;
                while j + 1 < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let i1 = *nnz_ptr.add(j + 1) as usize;
                    let in0 = _mm256_set1_epi32(*in32.add(i0));
                    let in1 = _mm256_set1_epi32(*in32.add(i1));
                    let c0 = w.add(i0 * 64);
                    let c1 = w.add(i1 * 64);
                    let p0 = _mm256_maddubs_epi16(in0, _mm256_loadu_si256(c0.cast::<__m256i>()));
                    let p1 =
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(c0.add(32).cast::<__m256i>()));
                    let q0 = _mm256_maddubs_epi16(in1, _mm256_loadu_si256(c1.cast::<__m256i>()));
                    let q1 =
                        _mm256_maddubs_epi16(in1, _mm256_loadu_si256(c1.add(32).cast::<__m256i>()));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
                    acc0b = _mm256_add_epi32(acc0b, _mm256_madd_epi16(q0, ones));
                    acc1b = _mm256_add_epi32(acc1b, _mm256_madd_epi16(q1, ones));
                    j += 2;
                }
                acc0 = _mm256_add_epi32(acc0, acc0b);
                acc1 = _mm256_add_epi32(acc1, acc1b);
                if j < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let in0 = _mm256_set1_epi32(*in32.add(i0));
                    let c0 = w.add(i0 * 64);
                    let p0 = _mm256_maddubs_epi16(in0, _mm256_loadu_si256(c0.cast::<__m256i>()));
                    let p1 =
                        _mm256_maddubs_epi16(in0, _mm256_loadu_si256(c0.add(32).cast::<__m256i>()));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
                }
            }
            _mm256_storeu_si256(output.as_mut_ptr().cast::<__m256i>(), acc0);
            _mm256_storeu_si256(output.as_mut_ptr().add(8).cast::<__m256i>(), acc1);
            return;
        }

        // Specialized fast path for `out_dims == 8` (KA2 2048 / 4096): 4 independent
        // accumulators cover `vpdpbusd` / `madd` latency instead of chaining on one register.
        if out_regs == 1 {
            let mut acc0 = _mm256_loadu_si256(biases.as_ptr().cast::<__m256i>());
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            #[cfg(target_feature = "avxvnni")]
            {
                let mut j = 0usize;
                while j + 3 < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let i1 = *nnz_ptr.add(j + 1) as usize;
                    let i2 = *nnz_ptr.add(j + 2) as usize;
                    let i3 = *nnz_ptr.add(j + 3) as usize;
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        _mm256_set1_epi32(*in32.add(i0)),
                        _mm256_loadu_si256(w.add(i0 * 32).cast::<__m256i>()),
                    );
                    acc1 = _mm256_dpbusd_avx_epi32(
                        acc1,
                        _mm256_set1_epi32(*in32.add(i1)),
                        _mm256_loadu_si256(w.add(i1 * 32).cast::<__m256i>()),
                    );
                    acc2 = _mm256_dpbusd_avx_epi32(
                        acc2,
                        _mm256_set1_epi32(*in32.add(i2)),
                        _mm256_loadu_si256(w.add(i2 * 32).cast::<__m256i>()),
                    );
                    acc3 = _mm256_dpbusd_avx_epi32(
                        acc3,
                        _mm256_set1_epi32(*in32.add(i3)),
                        _mm256_loadu_si256(w.add(i3 * 32).cast::<__m256i>()),
                    );
                    j += 4;
                }
                acc0 = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
                while j < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    acc0 = _mm256_dpbusd_avx_epi32(
                        acc0,
                        _mm256_set1_epi32(*in32.add(i0)),
                        _mm256_loadu_si256(w.add(i0 * 32).cast::<__m256i>()),
                    );
                    j += 1;
                }
            }
            #[cfg(not(target_feature = "avxvnni"))]
            {
                let ones = _mm256_set1_epi16(1);
                let mut j = 0usize;
                while j + 3 < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let i1 = *nnz_ptr.add(j + 1) as usize;
                    let i2 = *nnz_ptr.add(j + 2) as usize;
                    let i3 = *nnz_ptr.add(j + 3) as usize;
                    let p0 = _mm256_maddubs_epi16(
                        _mm256_set1_epi32(*in32.add(i0)),
                        _mm256_loadu_si256(w.add(i0 * 32).cast::<__m256i>()),
                    );
                    let p1 = _mm256_maddubs_epi16(
                        _mm256_set1_epi32(*in32.add(i1)),
                        _mm256_loadu_si256(w.add(i1 * 32).cast::<__m256i>()),
                    );
                    let p2 = _mm256_maddubs_epi16(
                        _mm256_set1_epi32(*in32.add(i2)),
                        _mm256_loadu_si256(w.add(i2 * 32).cast::<__m256i>()),
                    );
                    let p3 = _mm256_maddubs_epi16(
                        _mm256_set1_epi32(*in32.add(i3)),
                        _mm256_loadu_si256(w.add(i3 * 32).cast::<__m256i>()),
                    );
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(p2, ones));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(p3, ones));
                    j += 4;
                }
                acc0 = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
                while j < count {
                    let i0 = *nnz_ptr.add(j) as usize;
                    let p0 = _mm256_maddubs_epi16(
                        _mm256_set1_epi32(*in32.add(i0)),
                        _mm256_loadu_si256(w.add(i0 * 32).cast::<__m256i>()),
                    );
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
                    j += 1;
                }
            }
            _mm256_storeu_si256(output.as_mut_ptr().cast::<__m256i>(), acc0);
            return;
        }

        // Specialized fast path for `out_dims == 32` (4 YMM accumulators: KP-128/256, HalfKP-128/256).
        #[cfg(target_feature = "avxvnni")]
        if out_regs == 4 {
            let mut acc0 = _mm256_loadu_si256(biases.as_ptr().cast::<__m256i>());
            let mut acc1 = _mm256_loadu_si256(biases.as_ptr().add(8).cast::<__m256i>());
            let mut acc2 = _mm256_loadu_si256(biases.as_ptr().add(16).cast::<__m256i>());
            let mut acc3 = _mm256_loadu_si256(biases.as_ptr().add(24).cast::<__m256i>());
            let mut acc0b = zero;
            let mut acc1b = zero;
            let mut acc2b = zero;
            let mut acc3b = zero;
            let mut j = 0usize;
            while j + 1 < count {
                let i0 = *nnz_ptr.add(j) as usize;
                let i1 = *nnz_ptr.add(j + 1) as usize;
                let in0 = _mm256_set1_epi32(*in32.add(i0));
                let in1 = _mm256_set1_epi32(*in32.add(i1));
                let c0 = w.add(i0 * 128);
                let c1 = w.add(i1 * 128);
                acc0 = _mm256_dpbusd_avx_epi32(acc0, in0, _mm256_loadu_si256(c0.cast::<__m256i>()));
                acc1 = _mm256_dpbusd_avx_epi32(
                    acc1,
                    in0,
                    _mm256_loadu_si256(c0.add(32).cast::<__m256i>()),
                );
                acc2 = _mm256_dpbusd_avx_epi32(
                    acc2,
                    in0,
                    _mm256_loadu_si256(c0.add(64).cast::<__m256i>()),
                );
                acc3 = _mm256_dpbusd_avx_epi32(
                    acc3,
                    in0,
                    _mm256_loadu_si256(c0.add(96).cast::<__m256i>()),
                );
                acc0b =
                    _mm256_dpbusd_avx_epi32(acc0b, in1, _mm256_loadu_si256(c1.cast::<__m256i>()));
                acc1b = _mm256_dpbusd_avx_epi32(
                    acc1b,
                    in1,
                    _mm256_loadu_si256(c1.add(32).cast::<__m256i>()),
                );
                acc2b = _mm256_dpbusd_avx_epi32(
                    acc2b,
                    in1,
                    _mm256_loadu_si256(c1.add(64).cast::<__m256i>()),
                );
                acc3b = _mm256_dpbusd_avx_epi32(
                    acc3b,
                    in1,
                    _mm256_loadu_si256(c1.add(96).cast::<__m256i>()),
                );
                j += 2;
            }
            acc0 = _mm256_add_epi32(acc0, acc0b);
            acc1 = _mm256_add_epi32(acc1, acc1b);
            acc2 = _mm256_add_epi32(acc2, acc2b);
            acc3 = _mm256_add_epi32(acc3, acc3b);
            if j < count {
                let i0 = *nnz_ptr.add(j) as usize;
                let in0 = _mm256_set1_epi32(*in32.add(i0));
                let c0 = w.add(i0 * 128);
                acc0 = _mm256_dpbusd_avx_epi32(acc0, in0, _mm256_loadu_si256(c0.cast::<__m256i>()));
                acc1 = _mm256_dpbusd_avx_epi32(
                    acc1,
                    in0,
                    _mm256_loadu_si256(c0.add(32).cast::<__m256i>()),
                );
                acc2 = _mm256_dpbusd_avx_epi32(
                    acc2,
                    in0,
                    _mm256_loadu_si256(c0.add(64).cast::<__m256i>()),
                );
                acc3 = _mm256_dpbusd_avx_epi32(
                    acc3,
                    in0,
                    _mm256_loadu_si256(c0.add(96).cast::<__m256i>()),
                );
            }
            _mm256_storeu_si256(output.as_mut_ptr().cast::<__m256i>(), acc0);
            _mm256_storeu_si256(output.as_mut_ptr().add(8).cast::<__m256i>(), acc1);
            _mm256_storeu_si256(output.as_mut_ptr().add(16).cast::<__m256i>(), acc2);
            _mm256_storeu_si256(output.as_mut_ptr().add(24).cast::<__m256i>(), acc3);
            return;
        }

        // General path for 24, 32, 48, 64 outputs (`out_regs <= 8`).
        let mut acc = [zero; 8];
        for (r, slot) in acc.iter_mut().enumerate().take(out_regs) {
            *slot = _mm256_loadu_si256(biases.as_ptr().add(r * 8).cast::<__m256i>());
        }
        #[cfg(target_feature = "avxvnni")]
        {
            for j in 0..count {
                let i0 = *nnz_ptr.add(j) as usize;
                let in0 = _mm256_set1_epi32(*in32.add(i0));
                let c0 = w.add(i0 * col_stride);
                for (r, slot) in acc.iter_mut().enumerate().take(out_regs) {
                    *slot = _mm256_dpbusd_avx_epi32(
                        *slot,
                        in0,
                        _mm256_loadu_si256(c0.add(r * 32).cast::<__m256i>()),
                    );
                }
            }
        }
        #[cfg(not(target_feature = "avxvnni"))]
        {
            let ones = _mm256_set1_epi16(1);
            for j in 0..count {
                let i0 = *nnz_ptr.add(j) as usize;
                let in0 = _mm256_set1_epi32(*in32.add(i0));
                let c0 = w.add(i0 * col_stride);
                for (r, slot) in acc.iter_mut().enumerate().take(out_regs) {
                    let p = _mm256_maddubs_epi16(
                        in0,
                        _mm256_loadu_si256(c0.add(r * 32).cast::<__m256i>()),
                    );
                    *slot = _mm256_add_epi32(*slot, _mm256_madd_epi16(p, ones));
                }
            }
        }
        for (r, &val) in acc.iter().enumerate().take(out_regs) {
            _mm256_storeu_si256(output.as_mut_ptr().add(r * 8).cast::<__m256i>(), val);
        }
    }
}
