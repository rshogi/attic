//! AVX2 forward-pass kernels for DenseConcat 1024x16x64:
//! runtime-adaptive 16-input block permutation (`LocalSparse`), sparse 4-byte group
//! L1 accumulation, and register-resident fused L1 activation -> L2 -> L2 activation -> L3.

use std::arch::x86_64::*;

use super::super::model::{AlignedRow, HALF_FT, Head, L1_GROUPS, L1_OUT, L2_OUT, SPARSE_BLOCKS};
pub use super::avx2_update::{has_wide_small, prefetch_rows, update_rows};
use super::{LocalSparse, NNZ_OFFSETS};

/// Runtime-adaptive frequency observation and block-local column reordering.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn observe_sparse(h: &Head, work: &mut LocalSparse, words: &[i32; L1_GROUPS]) {
    unsafe {
        let src = words.as_ptr().cast::<__m256i>();
        const SIDE_REGS: usize = HALF_FT / 32;
        let ones = _mm256_set1_epi8(1);
        for j in 0..SIDE_REGS {
            let s0 = _mm256_min_epu8(_mm256_load_si256(src.add(j)), ones);
            let s1 = _mm256_min_epu8(_mm256_load_si256(src.add(j + SIDE_REGS)), ones);
            let dst = work.seen.as_mut_ptr().add(j * 32).cast::<__m256i>();
            _mm256_store_si256(
                dst,
                _mm256_add_epi8(_mm256_load_si256(dst), _mm256_add_epi8(s0, s1)),
            );
        }
        if !work.calls.is_multiple_of(32 * 32) {
            return;
        }
        for block in 0..SPARSE_BLOCKS {
            let perm = &mut work.index[block * 16..(block + 1) * 16];
            let freq_ptr = work.seen.as_mut_ptr().add(block * 16).cast::<__m128i>();
            let count = _mm_load_si128(freq_ptr);
            let mut order = [0u8; 16];
            let mut n = 0usize;
            let mut left = 0xffffu32;
            for bound in [1i8, 4, 16, 32, 52, 64, 65] {
                let m = _mm_movemask_epi8(_mm_cmplt_epi8(count, _mm_set1_epi8(bound))) as u32;
                let mut bits = m & left;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    order[n] = perm[bit];
                    n += 1;
                }
                left &= !m;
            }
            perm.copy_from_slice(&order);
            _mm_store_si128(freq_ptr, _mm_setzero_si128());

            for side in [0, HALF_FT] {
                for j in (0..16).step_by(4) {
                    let col = |k: usize| {
                        _mm_loadu_si128(
                            h.block_columns[side + 16 * block + usize::from(order[j + k])]
                                .as_ptr()
                                .cast(),
                        )
                    };
                    let (a, b, c, d) = (col(0), col(1), col(2), col(3));
                    let ab0 = _mm_unpacklo_epi8(a, b);
                    let ab1 = _mm_unpackhi_epi8(a, b);
                    let cd0 = _mm_unpacklo_epi8(c, d);
                    let cd1 = _mm_unpackhi_epi8(c, d);
                    let dst = work
                        .weights
                        .as_mut_ptr()
                        .add((side + 16 * block + j) * L1_OUT)
                        .cast::<__m128i>();
                    _mm_store_si128(dst, _mm_unpacklo_epi16(ab0, cd0));
                    _mm_store_si128(dst.add(1), _mm_unpackhi_epi16(ab0, cd0));
                    _mm_store_si128(dst.add(2), _mm_unpacklo_epi16(ab1, cd1));
                    _mm_store_si128(dst.add(3), _mm_unpackhi_epi16(ab1, cd1));
                }
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn first_sparse(
    h: &Head,
    us: &AlignedRow,
    them: &AlignedRow,
    out: &mut [i32; L1_OUT],
    work: &mut LocalSparse,
) {
    const REGS: usize = L1_OUT / 8;
    const SIDE_GROUPS: usize = HALF_FT / 4;

    #[repr(C, align(64))]
    struct AlignedWords([i32; L1_GROUPS]);
    #[repr(C, align(64))]
    struct AlignedIds([u16; L1_GROUPS + 8]);

    let mut words = AlignedWords([0; L1_GROUPS]);
    let mut ids = AlignedIds([0; L1_GROUPS + 8]);
    let mut count = 0usize;

    unsafe {
        let zero = _mm256_setzero_si256();
        let cap = _mm256_set1_epi16(127);
        let ones = _mm256_set1_epi16(1);

        let mut sums0 = [
            _mm256_load_si256(h.b1.as_ptr().cast()),
            _mm256_load_si256(h.b1.as_ptr().add(8).cast()),
        ];
        let mut sums1 = [zero; REGS];

        for (side, row) in [us, them].into_iter().enumerate() {
            let v = row.0.as_ptr();
            let mut off = 0usize;
            while off < HALF_FT {
                let clip = |k: usize| {
                    _mm256_max_epi16(
                        zero,
                        _mm256_min_epi16(cap, _mm256_load_si256(v.add(off + k).cast())),
                    )
                };
                let prod = |k: usize| {
                    _mm256_mulhi_epu16(_mm256_slli_epi16::<9>(clip(k)), clip(k + HALF_FT))
                };
                let raw = _mm256_packus_epi16(prod(0), prod(16));
                let start = SIDE_GROUPS * side + off / 4;
                let perm = _mm256_load_si256(work.index.as_ptr().add(off).cast());
                let x = _mm256_shuffle_epi8(raw, perm);
                _mm256_store_si256(words.0.as_mut_ptr().add(start).cast(), x);
                let mask =
                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(x, zero))) as usize;
                let off8 = _mm_load_si128(NNZ_OFFSETS[mask].as_ptr().cast());
                _mm_storeu_si128(
                    ids.0.as_mut_ptr().add(count).cast(),
                    _mm_add_epi16(off8, _mm_set1_epi16(start as i16)),
                );
                count += mask.count_ones() as usize;
                off += 32;
            }
        }

        let w_base = work.weights.as_ptr();
        let mut j = 0usize;
        while j + 1 < count {
            let idx0 = usize::from(ids.0[j]);
            let idx1 = usize::from(ids.0[j + 1]);
            let x0 = _mm256_set1_epi32(words.0[idx0]);
            let w0 = w_base.add(idx0 * (4 * L1_OUT)).cast::<__m256i>();
            sums0[0] = _mm256_add_epi32(
                sums0[0],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_load_si256(w0)), ones),
            );
            sums0[1] = _mm256_add_epi32(
                sums0[1],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x0, _mm256_load_si256(w0.add(1))), ones),
            );

            let x1 = _mm256_set1_epi32(words.0[idx1]);
            let w1 = w_base.add(idx1 * (4 * L1_OUT)).cast::<__m256i>();
            sums1[0] = _mm256_add_epi32(
                sums1[0],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_load_si256(w1)), ones),
            );
            sums1[1] = _mm256_add_epi32(
                sums1[1],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x1, _mm256_load_si256(w1.add(1))), ones),
            );
            j += 2;
        }
        if j < count {
            let idx = usize::from(ids.0[j]);
            let x = _mm256_set1_epi32(words.0[idx]);
            let w = w_base.add(idx * (4 * L1_OUT)).cast::<__m256i>();
            sums0[0] = _mm256_add_epi32(
                sums0[0],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w)), ones),
            );
            sums0[1] = _mm256_add_epi32(
                sums0[1],
                _mm256_madd_epi16(_mm256_maddubs_epi16(x, _mm256_load_si256(w.add(1))), ones),
            );
        }

        _mm256_store_si256(
            out.as_mut_ptr().cast(),
            _mm256_add_epi32(sums0[0], sums1[0]),
        );
        _mm256_store_si256(
            out.as_mut_ptr().add(8).cast(),
            _mm256_add_epi32(sums0[1], sums1[1]),
        );

        work.calls = work.calls.wrapping_add(1);
        if work.calls.is_multiple_of(32) {
            observe_sparse(h, work, &words.0);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn finish_sparse(h: &Head, a: &[i32; L1_OUT], scale: i32) -> i32 {
    const OUT_REGS: usize = L2_OUT / 8;

    unsafe {
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);

        let pack16 = |lo: __m256i, hi: __m256i| {
            _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(lo, hi))
        };
        let square = |x: __m256i| _mm256_srli_epi16::<3>(_mm256_mulhi_epi16(x, x));
        let linear6 = |x: __m256i| _mm256_srai_epi16::<6>(x);
        let bytes = |lo: __m256i, hi: __m256i| {
            _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_max_epi8(
                zero,
                _mm256_packs_epi16(lo, hi),
            ))
        };

        let first_lo = _mm256_load_si256(a.as_ptr().cast());
        let first_hi = _mm256_load_si256(a.as_ptr().add(8).cast());
        let last_high = _mm256_extracti128_si256::<1>(first_hi);
        let skip = (_mm_extract_epi32::<2>(last_high) as u32)
            .wrapping_sub(_mm_extract_epi32::<3>(last_high) as u32);
        let x0 = pack16(first_lo, first_hi);
        let c0 = bytes(square(x0), linear6(x0));

        let mut acc: [__m256i; OUT_REGS] =
            std::array::from_fn(|r| _mm256_load_si256(h.b2.as_ptr().add(r * 8).cast()));
        let mut step = |group: usize, inp: __m256i| {
            let w = h.w2.as_ptr().add(group * 4 * L2_OUT).cast::<__m256i>();
            for (r, a_reg) in acc.iter_mut().enumerate() {
                let p = _mm256_maddubs_epi16(inp, _mm256_load_si256(w.add(r)));
                *a_reg = _mm256_add_epi32(*a_reg, _mm256_madd_epi16(p, ones));
            }
        };
        let in0 = _mm256_permute2x128_si256::<0x00>(c0, c0);
        let in1 = _mm256_permute2x128_si256::<0x11>(c0, c0);
        step(0, _mm256_shuffle_epi32::<0x00>(in0));
        step(1, _mm256_shuffle_epi32::<0x55>(in0));
        step(2, _mm256_shuffle_epi32::<0xaa>(in0));
        step(3, _mm256_shuffle_epi32::<0xff>(in0));
        step(4, _mm256_shuffle_epi32::<0x00>(in1));
        step(5, _mm256_shuffle_epi32::<0x55>(in1));
        step(6, _mm256_shuffle_epi32::<0xaa>(in1));
        step(7, _mm256_shuffle_epi32::<0xff>(in1));

        let y0 = pack16(acc[0], acc[1]);
        let y1 = pack16(acc[2], acc[3]);
        let y2 = pack16(acc[4], acc[5]);
        let y3 = pack16(acc[6], acc[7]);
        let concat = [
            c0,
            bytes(square(y0), square(y1)),
            bytes(square(y2), square(y3)),
            bytes(linear6(y0), linear6(y1)),
            bytes(linear6(y2), linear6(y3)),
        ];

        let w3 = h.w3.as_ptr().cast::<__m256i>();
        let mut dots = [zero, zero];
        for (i, &c_reg) in concat.iter().enumerate() {
            let p = _mm256_maddubs_epi16(c_reg, _mm256_load_si256(w3.add(i)));
            dots[i & 1] = _mm256_add_epi32(dots[i & 1], _mm256_madd_epi16(p, ones));
        }
        let total = _mm256_add_epi32(dots[0], dots[1]);
        let lo = _mm256_castsi256_si128(total);
        let hi = _mm256_extracti128_si256::<1>(total);
        let mut sum128 = _mm_add_epi32(lo, hi);
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<0b01_00_11_10>(sum128));
        sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<0b10_11_00_01>(sum128));
        let score = (h.b3 as u32)
            .wrapping_add(skip)
            .wrapping_add(_mm_cvtsi128_si32(sum128) as u32);
        (score as i32) / scale
    }
}

/// # Safety
/// Caller must ensure AVX2 is available.
#[target_feature(enable = "avx2")]
pub unsafe fn sparse_forward(
    h: &Head,
    work: &mut LocalSparse,
    us: &AlignedRow,
    them: &AlignedRow,
    scale: i32,
) -> i32 {
    #[repr(C, align(64))]
    struct AlignedL1([i32; L1_OUT]);
    let mut a = AlignedL1([0; L1_OUT]);
    unsafe {
        first_sparse(h, us, them, &mut a.0, work);
        finish_sparse(h, &a.0, scale)
    }
}
