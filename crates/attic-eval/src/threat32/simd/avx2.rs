//! AVX2 kernels (Zen2 and every other `x86-64-v3` CPU), with inline `{vex} vpdpbusd`
//! when the build enables `avxvnni`. See the parent module for why each is bit-exact.

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

use super::super::model::{Dense, WIDTH};
use super::{Delta, NNZ_LUT};

/// `i16` columns an update keeps in registers at once: eight `ymm` accumulators.
const CHUNK: usize = 128;
const REGS: usize = CHUNK / 16;

#[cfg(target_feature = "avxvnni")]
#[inline(always)]
unsafe fn dpbusd_vex(mut acc: __m256i, xs: __m256i, ws: __m256i) -> __m256i {
    // SAFETY: caller guarantees `avxvnni` via `#[cfg(target_feature = "avxvnni")]`.
    // Inline `{vex} vpdpbusd` avoids rustc's non-inlining `core::arch::_mm256_dpbusd_epi32`.
    unsafe {
        core::arch::asm!(
            "{{vex}} vpdpbusd {acc}, {xs}, {ws}",
            acc = inout(ymm_reg) acc,
            xs = in(ymm_reg) xs,
            ws = in(ymm_reg) ws,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `dst = src + Σ added rows - Σ subtracted rows`, chunk by chunk: each 128 columns are
/// loaded once, take every row, and are stored once.
///
/// # Safety
/// The CPU must have AVX2, and every row of `d` must lie inside its table.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn update(
    dst: &mut [i16; WIDTH],
    src: &[i16; WIDTH],
    primary: &[i16],
    aux: &[i8],
    d: &Delta,
) {
    let (out, inp) = (dst.as_mut_ptr(), src.as_ptr());
    let (p16, p8) = (primary.as_ptr(), aux.as_ptr());
    for c in (0..WIDTH).step_by(CHUNK) {
        // SAFETY (every block below): `c + CHUNK <= WIDTH`, so each access stays inside
        // `src`, `dst` or a row of `WIDTH` columns, which the caller guarantees is
        // inside its table. The loads and stores are unaligned.
        unsafe {
            let mut acc: [__m256i; REGS] =
                std::array::from_fn(|k| _mm256_loadu_si256(inp.add(c + 16 * k).cast()));
            // 新しく生じた利きから読み、駒配置を最後に加減算する。
            for &r in d.add_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k).cast()));
                    *a = _mm256_add_epi16(*a, w);
                }
            }
            for &r in d.sub_aux {
                let row = p8.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    let w = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k).cast()));
                    *a = _mm256_sub_epi16(*a, w);
                }
            }
            for &r in d.add_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_add_epi16(*a, _mm256_loadu_si256(row.add(16 * k).cast()));
                }
            }
            for &r in d.sub_primary {
                let row = p16.add(r as usize * WIDTH + c);
                for (k, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_sub_epi16(*a, _mm256_loadu_si256(row.add(16 * k).cast()));
                }
            }
            for (k, a) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.add(c + 16 * k).cast(), *a);
            }
        }
    }
}

/// 差分の進行度を計算する前に各行の先頭だけ先読みする。
/// 範囲の検査は実際の加減算の直前に行う。
#[inline(always)]
pub(super) fn prefetch_chunk(p16: *const i16, p8: *const i8, d: &Delta, c: usize) {
    for &r in d.add_primary.iter().chain(d.sub_primary) {
        let row = p16.wrapping_add(r as usize * WIDTH + c).cast::<i8>();
        for line in 0..CHUNK * 2 / 64 {
            // SAFETY: a prefetch is a hint: it neither reads into the program nor faults.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(64 * line)) };
        }
    }
    for &r in d.add_aux.iter().chain(d.sub_aux) {
        let row = p8.wrapping_add(r as usize * WIDTH + c);
        for line in 0..CHUNK / 64 {
            // SAFETY: as above.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(row.wrapping_add(64 * line)) };
        }
    }
}

/// One perspective's 512 clipped products into `out`, and its non-zero groups
/// (numbered from `base`) appended to `nnz` from `len` on. Returns the new length.
///
/// # Safety
/// The CPU must have AVX2, and `len + 128 <= nnz.len()` (eight indices are written
/// for every eight groups, however many of them count).
#[target_feature(enable = "avx2")]
unsafe fn transform_impl<const PERMUTE: bool>(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [MaybeUninit<u16>],
    mut len: usize,
    base: u16,
) -> usize {
    debug_assert!(len + WIDTH / 8 <= nnz.len());
    let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(127));
    let clip = |v: __m256i| _mm256_min_epi16(_mm256_max_epi16(v, zero), top);
    let (a, o, idx) = (acc.as_ptr(), out.as_mut_ptr(), nnz.as_mut_ptr());
    let mut base_vec = _mm_set1_epi16(base as i16);
    let step_vec = _mm_set1_epi16(8);
    for i in (0..WIDTH / 2).step_by(32) {
        // SAFETY: `i + 32 <= WIDTH / 2`, so the loads stay inside `acc` and the store
        // inside `out`; the 16-byte index store ends at `len + 8 <= nnz.len()` by the
        // caller's bound, `len` growing by at most eight per step; `mask < 256`.
        unsafe {
            let load = |at: usize| clip(_mm256_loadu_si256(a.add(at).cast()));
            let p0 = _mm256_srli_epi16::<7>(_mm256_mullo_epi16(load(i), load(i + WIDTH / 2)));
            let p1 =
                _mm256_srli_epi16::<7>(_mm256_mullo_epi16(load(i + 16), load(i + 16 + WIDTH / 2)));
            let packed = _mm256_packus_epi16(p0, p1);
            let bytes = if PERMUTE {
                _mm256_permute4x64_epi64::<0b11_01_10_00>(packed)
            } else {
                packed
            };
            _mm256_storeu_si256(o.add(i).cast(), bytes);
            let nonzero = _mm256_cmpgt_epi32(bytes, zero);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(nonzero)) as usize;
            let slots = _mm_loadu_si128(NNZ_LUT.get_unchecked(mask).as_ptr().cast());
            let slots = _mm_add_epi16(slots, base_vec);
            _mm_storeu_si128(idx.add(len).cast(), slots);
            len += mask.count_ones() as usize;
            base_vec = _mm_add_epi16(base_vec, step_vec);
        }
    }
    len
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn transform(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [MaybeUninit<u16>],
    len: usize,
    base: u16,
) -> usize {
    unsafe { transform_impl::<true>(acc, out, nnz, len, base) }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dpbusd_acc(acc: __m256i, xs: __m256i, ws: __m256i) -> __m256i {
    #[cfg(target_feature = "avxvnni")]
    {
        unsafe { dpbusd_vex(acc, xs, ws) }
    }
    #[cfg(not(target_feature = "avxvnni"))]
    {
        let ones = _mm256_set1_epi16(1);
        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xs, ws), ones))
    }
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn activate_regs<const PERMUTE: bool>(v: [__m256i; 4]) -> (__m256i, __m256i) {
    let a = _mm256_packs_epi32(v[0], v[1]);
    let b = _mm256_packs_epi32(v[2], v[3]);
    let zero = _mm256_setzero_si256();
    let pack = |x, y| {
        let bytes = _mm256_max_epi8(zero, _mm256_packs_epi16(x, y));
        if PERMUTE {
            _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
        } else {
            bytes
        }
    };
    let sq = pack(
        _mm256_srli_epi16::<3>(_mm256_mulhi_epi16(a, a)),
        _mm256_srli_epi16::<3>(_mm256_mulhi_epi16(b, b)),
    );
    let lin = pack(_mm256_srai_epi16::<6>(a), _mm256_srai_epi16::<6>(b));
    (sq, lin)
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32(sum: __m256i) -> i32 {
    let half = _mm_add_epi32(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    let quarter = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
    _mm_cvtsi128_si32(_mm_add_epi32(
        quarter,
        _mm_shuffle_epi32::<0b10_11_00_01>(quarter),
    ))
}

/// `biases + W x` over the listed four-byte groups of `input`.
///
/// # Safety
/// The CPU must have AVX2; every group must be below `input.len() / 4` and
/// `weights.len() >= 128 * input.len() / 4`; every byte of `input` at most 127.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dense(
    input: &[u8],
    groups: &[u16],
    biases: &[i32; 32],
    weights: &[i8],
) -> [i32; 32] {
    let (x, w, b) = (input.as_ptr(), weights.as_ptr(), biases.as_ptr());
    let mut out = MaybeUninit::<[i32; 32]>::uninit();
    unsafe {
        let mut acc: [__m256i; 4] =
            std::array::from_fn(|k| _mm256_loadu_si256(b.add(8 * k).cast()));
        for &g in groups {
            let g = usize::from(g);
            let xs = _mm256_set1_epi32(x.add(4 * g).cast::<i32>().read_unaligned());
            let block = w.add(128 * g);
            for (k, a) in acc.iter_mut().enumerate() {
                *a = dpbusd_acc(*a, xs, _mm256_loadu_si256(block.add(32 * k).cast()));
            }
        }
        let dst = out.as_mut_ptr().cast::<i32>();
        for (k, a) in acc.iter().enumerate() {
            _mm256_storeu_si256(dst.add(8 * k).cast(), *a);
        }
        out.assume_init()
    }
}

/// `activate` on 256-bit registers.
///
/// # Safety
/// The CPU must have AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn activate(input: &[i32; 32], out: &mut [u8; 64]) {
    unsafe {
        let src = input.as_ptr().cast::<__m256i>();
        let v = std::array::from_fn(|k| _mm256_loadu_si256(src.add(k)));
        let (sq, lin) = activate_regs::<true>(v);
        let dst = out.as_mut_ptr().cast::<__m256i>();
        _mm256_storeu_si256(dst, sq);
        _mm256_storeu_si256(dst.add(1), lin);
    }
}

/// `Σ x[i] * w[i]` over 128 bytes.
///
/// # Safety
/// The CPU must have AVX2, and every byte of `x` must be at most 127.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    unsafe {
        let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for k in 0..2 {
            s0 = dpbusd_acc(
                s0,
                _mm256_loadu_si256(x.as_ptr().add(64 * k).cast()),
                _mm256_loadu_si256(w.as_ptr().add(64 * k).cast()),
            );
            s1 = dpbusd_acc(
                s1,
                _mm256_loadu_si256(x.as_ptr().add(64 * k + 32).cast()),
                _mm256_loadu_si256(w.as_ptr().add(64 * k + 32).cast()),
            );
        }
        hsum_epi32(_mm256_add_epi32(s0, s1))
    }
}

/// Fused `L1 -> activate -> L2 -> activate -> L3` keeping activations and hidden outputs
/// in YMM registers (eliminating intermediate stack round-trips and `ALL_HIDDEN` loads).
///
/// # Safety
/// The CPU must have AVX2; `net.w0.len() >= 32768`, `net.w1.len() >= 2048`; every group
/// in `groups` is `< WIDTH / 4`, and every byte of `input` is `<= 127`.
#[target_feature(enable = "avx2")]
unsafe fn propagate_impl<const PERMUTE: bool>(
    net: &Dense,
    input: &[u8; WIDTH],
    groups: &[u16],
) -> i32 {
    unsafe {
        let (x0, w0, b0) = (input.as_ptr(), net.w0.as_ptr(), net.b0.as_ptr());
        let mut first: [__m256i; 4] =
            std::array::from_fn(|k| _mm256_loadu_si256(b0.add(8 * k).cast()));
        for &g in groups {
            let g = usize::from(g);
            let xs = _mm256_set1_epi32(x0.add(4 * g).cast::<i32>().read_unaligned());
            let block = w0.add(128 * g);
            for (k, a) in first.iter_mut().enumerate() {
                *a = dpbusd_acc(*a, xs, _mm256_loadu_si256(block.add(32 * k).cast()));
            }
        }
        let hi3 = _mm256_extracti128_si256::<1>(first[3]);
        let shortcut = _mm_extract_epi32::<2>(hi3).wrapping_sub(_mm_extract_epi32::<3>(hi3));
        let (f_sq, f_lin) = activate_regs::<PERMUTE>(first);

        let w2 = net.w2.as_ptr();
        let mut s0 = dpbusd_acc(_mm256_setzero_si256(), f_sq, _mm256_loadu_si256(w2.cast()));
        let mut s1 = dpbusd_acc(
            _mm256_setzero_si256(),
            f_lin,
            _mm256_loadu_si256(w2.add(32).cast()),
        );

        let mut front = MaybeUninit::<[u8; 64]>::uninit();
        let fp = front.as_mut_ptr().cast::<u8>();
        _mm256_storeu_si256(fp.cast(), f_sq);
        _mm256_storeu_si256(fp.add(32).cast(), f_lin);

        let (w1, b1) = (net.w1.as_ptr(), net.b1.as_ptr());
        let mut second: [__m256i; 4] =
            std::array::from_fn(|k| _mm256_loadu_si256(b1.add(8 * k).cast()));
        for g in 0..16usize {
            let xs = _mm256_set1_epi32(fp.add(4 * g).cast::<i32>().read_unaligned());
            let block = w1.add(128 * g);
            for (k, a) in second.iter_mut().enumerate() {
                *a = dpbusd_acc(*a, xs, _mm256_loadu_si256(block.add(32 * k).cast()));
            }
        }
        let (b_sq, b_lin) = activate_regs::<PERMUTE>(second);
        s0 = dpbusd_acc(s0, b_sq, _mm256_loadu_si256(w2.add(64).cast()));
        s1 = dpbusd_acc(s1, b_lin, _mm256_loadu_si256(w2.add(96).cast()));

        let dot = hsum_epi32(_mm256_add_epi32(s0, s1));
        let out = net.b2.wrapping_add(shortcut).wrapping_add(dot);
        (out / 28).clamp(-31_753, 31_753)
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn propagate(net: &Dense, input: &[u8; WIDTH], groups: &[u16]) -> i32 {
    unsafe { propagate_impl::<true>(net, input, groups) }
}

/// Fused transform + propagate with pre-permuted `Dense` weights (zero `vpermq`/`vpermd`).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn evaluate_permuted(
    net: &Dense,
    first: &[i16; WIDTH],
    second: &[i16; WIDTH],
) -> i32 {
    let mut bytes = MaybeUninit::<[u8; WIDTH]>::uninit();
    let mut nnz = [const { MaybeUninit::uninit() }; WIDTH / 4];
    unsafe {
        let base_ptr = bytes.as_mut_ptr().cast::<u8>();
        let lo = &mut *base_ptr.cast::<[u8; WIDTH / 2]>();
        let len = transform_impl::<false>(first, lo, &mut nnz, 0, 0);
        let hi = &mut *base_ptr.add(WIDTH / 2).cast::<[u8; WIDTH / 2]>();
        let len = transform_impl::<false>(second, hi, &mut nnz, len, (WIDTH / 8) as u16);
        let nnz = std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len);
        propagate_impl::<false>(net, bytes.assume_init_ref(), nnz)
    }
}

pub(crate) fn permute_dense(d: &mut Dense, p: [usize; 8]) {
    for blk in d.w0.as_chunks_mut::<{ 8 * 128 }>().0 {
        let (lo, hi) = blk.split_at_mut(4 * 128);
        lo[2 * 128..4 * 128].swap_with_slice(&mut hi[..2 * 128]);
    }
    let (w1, w2) = (d.w1, d.w2);
    for half in 0..2 {
        let base = half * 8 * 128;
        for (dst, &src) in p.iter().enumerate() {
            d.w1[base + dst * 128..base + (dst + 1) * 128]
                .copy_from_slice(&w1[base + src * 128..base + (src + 1) * 128]);
        }
    }
    for blk in 0..4 {
        let base = blk * 32;
        for (dst, &src) in p.iter().enumerate() {
            d.w2[base + dst * 4..base + (dst + 1) * 4]
                .copy_from_slice(&w2[base + src * 4..base + (src + 1) * 4]);
        }
    }
}
