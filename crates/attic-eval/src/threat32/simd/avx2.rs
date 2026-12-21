//! AVX2 kernels (Zen2 and every other `x86-64-v3` CPU). See the parent module for why
//! each is bit-exact.

use std::arch::x86_64::*;

use super::super::model::WIDTH;
use super::{Delta, NNZ_LUT};

/// `i16` columns an update keeps in registers at once: eight `ymm` accumulators.
const CHUNK: usize = 128;
const REGS: usize = CHUNK / 16;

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
    prefetch_chunk(p16, p8, d, 0);
    for c in (0..WIDTH).step_by(CHUNK) {
        if c + CHUNK < WIDTH {
            prefetch_chunk(p16, p8, d, c + CHUNK);
        }
        let mut acc = [_mm256_setzero_si256(); REGS];
        // SAFETY (every block below): `c + CHUNK <= WIDTH`, so each access stays inside
        // `src`, `dst` or a row of `WIDTH` columns, which the caller guarantees is
        // inside its table. The loads and stores are unaligned.
        unsafe {
            for (k, a) in acc.iter_mut().enumerate() {
                *a = _mm256_loadu_si256(inp.add(c + 16 * k).cast());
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
            for (k, a) in acc.iter().enumerate() {
                _mm256_storeu_si256(out.add(c + 16 * k).cast(), *a);
            }
        }
    }
}

/// Asks for the `CHUNK` columns from `c` of every row of `d` (four cache lines of a
/// transformer row, two of an auxiliary one), so that the rows, which are rarely
/// cached (the tables are hundreds of megabytes), arrive while other work runs: the
/// chunk before is summed, or (from [`super::prefetch`]) the caller computes something
/// else. A prefetch reads nothing and cannot fault, and the addresses are formed with
/// wrapping arithmetic, so any row number is safe here.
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
pub(super) unsafe fn transform(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [u16],
    mut len: usize,
    mut base: u16,
) -> usize {
    debug_assert!(len + WIDTH / 8 <= nnz.len());
    let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(127));
    let clip = |v: __m256i| _mm256_min_epi16(_mm256_max_epi16(v, zero), top);
    let (a, o, idx) = (acc.as_ptr(), out.as_mut_ptr(), nnz.as_mut_ptr());
    for i in (0..WIDTH / 2).step_by(32) {
        // SAFETY: `i + 32 <= WIDTH / 2`, so the loads stay inside `acc` and the store
        // inside `out`; the 16-byte index store ends at `len + 8 <= nnz.len()` by the
        // caller's bound, `len` growing by at most eight per step.
        unsafe {
            let load = |at: usize| clip(_mm256_loadu_si256(a.add(at).cast()));
            let p0 = _mm256_srli_epi16::<7>(_mm256_mullo_epi16(load(i), load(i + WIDTH / 2)));
            let p1 =
                _mm256_srli_epi16::<7>(_mm256_mullo_epi16(load(i + 16), load(i + 16 + WIDTH / 2)));
            // `packus` interleaves the two inputs by 128-bit lane; put them back.
            let bytes = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(p0, p1));
            _mm256_storeu_si256(o.add(i).cast(), bytes);
            // A group's bytes are at most 127, so as an `i32` it is positive exactly
            // when it is not zero.
            let nonzero = _mm256_cmpgt_epi32(bytes, zero);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(nonzero)) as usize;
            let slots = _mm_loadu_si128(NNZ_LUT[mask].as_ptr().cast());
            let slots = _mm_add_epi16(slots, _mm_set1_epi16(base as i16));
            _mm_storeu_si128(idx.add(len).cast(), slots);
            len += mask.count_ones() as usize;
            base += 8;
        }
    }
    len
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
    let ones = _mm256_set1_epi16(1);
    let mut out = [0i32; 32];
    // SAFETY: the biases and `out` are 32 `i32`s, four `ymm`s; each group's four input
    // bytes and 128 weights are inside `input` and `weights` by the caller's bounds.
    unsafe {
        let mut acc: [__m256i; 4] =
            std::array::from_fn(|k| _mm256_loadu_si256(b.add(8 * k).cast()));
        for &g in groups {
            let g = usize::from(g);
            let xs = _mm256_set1_epi32(x.add(4 * g).cast::<i32>().read_unaligned());
            let block = w.add(128 * g);
            for (k, a) in acc.iter_mut().enumerate() {
                let ws = _mm256_loadu_si256(block.add(32 * k).cast());
                let pairs = _mm256_maddubs_epi16(xs, ws);
                *a = _mm256_add_epi32(*a, _mm256_madd_epi16(pairs, ones));
            }
        }
        for (k, a) in acc.iter().enumerate() {
            _mm256_storeu_si256(out.as_mut_ptr().add(8 * k).cast(), *a);
        }
    }
    out
}

/// `activate` on 256-bit registers.
///
/// # Safety
/// The CPU must have AVX2.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn activate(input: &[i32; 32], out: &mut [u8; 64]) {
    let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi32(127));
    let (lo, hi) = (_mm256_set1_epi32(-8192), _mm256_set1_epi32(8192));
    let mut square = [zero; 4];
    let mut linear = [zero; 4];
    for k in 0..4 {
        // SAFETY: `8 * k + 8 <= 32`.
        let x = unsafe { _mm256_loadu_si256(input.as_ptr().add(8 * k).cast()) };
        let c = _mm256_min_epi32(_mm256_max_epi32(x, lo), hi);
        square[k] = _mm256_min_epi32(_mm256_srli_epi32::<19>(_mm256_mullo_epi32(c, c)), top);
        linear[k] = _mm256_min_epi32(_mm256_srli_epi32::<6>(_mm256_max_epi32(c, zero)), top);
    }
    // Two lane-wise packs leave the dwords in the order 0 4 1 5 2 6 3 7.
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let pack = |v: [__m256i; 4]| {
        let words = (
            _mm256_packs_epi32(v[0], v[1]),
            _mm256_packs_epi32(v[2], v[3]),
        );
        _mm256_permutevar8x32_epi32(_mm256_packus_epi16(words.0, words.1), order)
    };
    // SAFETY: two 32-byte stores into the 64 bytes of `out`.
    unsafe {
        _mm256_storeu_si256(out.as_mut_ptr().cast(), pack(square));
        _mm256_storeu_si256(out.as_mut_ptr().add(32).cast(), pack(linear));
    }
}

/// `Σ x[i] * w[i]` over 128 bytes.
///
/// # Safety
/// The CPU must have AVX2, and every byte of `x` must be at most 127.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mut sum = _mm256_setzero_si256();
    for k in 0..4 {
        // SAFETY: `32 * k + 32 <= 128`.
        let (xs, ws) = unsafe {
            (
                _mm256_loadu_si256(x.as_ptr().add(32 * k).cast()),
                _mm256_loadu_si256(w.as_ptr().add(32 * k).cast()),
            )
        };
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(xs, ws), ones));
    }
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
