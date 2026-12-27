//! Threat32's SIMD kernels: the accumulator update, the pairwise clipped product with
//! its list of non-zero input groups, the dense layers, the activation and the output
//! dot product, each bit for bit the scalar reference of [`scalar`].
//!
//! The backend is chosen at compile time from the target features the build enables,
//! as in [`crate::simd`] (the repo builds with `-C target-cpu=native` and runs each
//! binary on the machine that built it):
//!
//! * `x86_64` with `avx2`: [`avx2`]; the dense layers use [`avx512`]'s `vpdpbusd` when
//!   `avx512f`, `avx512bw` and `avx512vnni` are on too;
//! * `aarch64`: [`neon`]; the dense layers and the output dot product need `dotprod`
//!   (`sdot`) and fall back to the scalar ones without it;
//! * `wasm32` with `simd128`: [`wasm`];
//! * anything else: [`scalar`].
//!
//! Every backend of the target architecture is compiled whatever the build selects, so
//! that the tests (which probe the CPU at run time) compare each one with the scalar
//! reference.
//!
//! ## Why the vector arithmetic is exact
//!
//! * The accumulator sums wrap in `i16`, as the reference's do. Wrapping addition is
//!   associative and commutative, so applying the rows chunk by chunk, in any order,
//!   gives the reference's sum; the `i8` rows are sign-extended first.
//! * The pairwise product clamps both halves to `[0, 127]`, so `a * b <= 16129` fits a
//!   signed 16-bit lane, and `>> 7` leaves at most 126: the narrowing never saturates.
//! * Every byte reaching a dense layer is in `[0, 127]` ([`Input`] and the activation
//!   guarantee it), so `u8 x i8` pairs summed in 16 bits (`vpmaddubsw`) stay within
//!   `[-32512, 32258]` and never saturate, and reading the bytes as `i8` (`sdot`)
//!   changes nothing. The `i32` sums wrap, as the reference's do.
//! * `activate`'s linear half `(c / 64).clamp(0, 127)` is `min(max(c, 0) >> 6, 127)`:
//!   for `c <= 0` both are zero, and for `c > 0` division truncates like the shift.

use std::mem::MaybeUninit;

use super::model::{Dense, Model, WIDTH};

#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
mod avx2;
#[cfg(target_arch = "x86_64")]
#[allow(dead_code)]
mod avx512;
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
mod neon;
#[allow(dead_code)]
pub(super) mod scalar;
#[cfg(test)]
mod tests;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

/// Four-byte input groups of the first dense layer.
pub(super) const GROUPS: usize = WIDTH / 4;
/// Input groups of the second dense layer (`activate`'s 64 bytes).
const HIDDEN_GROUPS: usize = 64 / 4;

/// `0, 1, .., 15`: every input group of the second dense layer.
const ALL_HIDDEN: [u16; HIDDEN_GROUPS] = {
    let mut all = [0u16; HIDDEN_GROUPS];
    let mut i = 0;
    while i < HIDDEN_GROUPS {
        all[i] = i as u16;
        i += 1;
    }
    all
};

/// For every 8-bit mask, the positions of its set bits in ascending order (the rest
/// zero): one table lookup turns eight groups' "non-zero" bits into their indices.
static NNZ_LUT: [[u16; 8]; 256] = {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let (mut n, mut bit) = (0, 0);
        while bit < 8 {
            if mask >> bit & 1 == 1 {
                table[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    table
};

/// The first dense layer's input: the 1,024 clipped products (the side to move's 512
/// first) and, in ascending order, the four-byte groups of them that are not all zero.
///
/// Built only by [`transform`] (or, in the tests, `Input::from_bytes`), which keeps the two
/// invariants the kernels rely on: every byte is at most 127, and the first `len`
/// entries of `nnz` are exactly the non-zero groups, each below [`GROUPS`].
pub(super) struct Input {
    bytes: [u8; WIDTH],
    nnz: [MaybeUninit<u16>; GROUPS],
    len: usize,
}

impl Input {
    #[cfg(test)]
    const fn new() -> Input {
        Input {
            bytes: [0; WIDTH],
            nnz: [const { MaybeUninit::uninit() }; GROUPS],
            len: 0,
        }
    }

    /// The input of the given bytes, each of which must be at most 127 (the largest
    /// clipped product is 126).
    #[cfg(test)]
    pub(super) fn from_bytes(bytes: &[u8; WIDTH]) -> Input {
        assert!(bytes.iter().all(|&b| b <= 127), "an input byte above 127");
        let mut input = Input::new();
        input.bytes = *bytes;
        for (g, group) in bytes.as_chunks::<4>().0.iter().enumerate() {
            if *group != [0; 4] {
                input.nnz[input.len] = MaybeUninit::new(g as u16);
                input.len += 1;
            }
        }
        input
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> &[u8; WIDTH] {
        &self.bytes
    }

    #[inline(always)]
    pub(super) fn nnz(&self) -> &[u16] {
        // SAFETY: `transform` and `from_bytes` initialize `nnz[..self.len]`.
        unsafe { std::slice::from_raw_parts(self.nnz.as_ptr().cast(), self.len) }
    }
}

/// The rows one accumulator update adds and subtracts: rows of the `HalfKA_hm2`
/// transformer (`i16`) and of the auxiliary transformer (`i8`).
#[derive(Clone, Copy, Default)]
pub(super) struct Delta<'a> {
    pub(super) add_primary: &'a [u32],
    pub(super) sub_primary: &'a [u32],
    pub(super) add_aux: &'a [u32],
    pub(super) sub_aux: &'a [u32],
}

/// `dst = src + Σ added rows - Σ subtracted rows`, every sum wrapping in `i16`.
///
/// Panics if a row is past its table, before anything is read.
#[inline]
pub(super) fn update(dst: &mut [i16; WIDTH], src: &[i16; WIDTH], model: &Model, d: &Delta) {
    let (primary, aux) = (model.primary.as_slice(), model.auxiliary.as_slice());
    let in_range = |rows: &[u32], len: usize| rows.iter().all(|&r| (r as usize) < len / WIDTH);
    assert!(
        in_range(d.add_primary, primary.len())
            && in_range(d.sub_primary, primary.len())
            && in_range(d.add_aux, aux.len())
            && in_range(d.sub_aux, aux.len()),
        "a Threat32 row past its table"
    );
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: every row is in its table (checked above), and the build enables
            // AVX2, so the CPU running it has it (see the module documentation).
            unsafe { avx2::update(dst, src, primary, aux, d) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: rows checked above; NEON is enabled by the build.
            unsafe { neon::update(dst, src, primary, aux, d) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: rows checked above; SIMD128 is enabled by the build.
            unsafe { wasm::update(dst, src, primary, aux, d) }
        }
        _ => { scalar::update(dst, src, primary, aux, d) }
    }
}

/// Starts loading the first columns of every row of `d`, so that a later [`update`]
/// with the same rows finds them on the way. A hint only: rows past their table are
/// harmless here (the update checks them). Does nothing off `x86_64` with AVX2.
#[inline]
pub(super) fn prefetch(model: &Model, d: &Delta) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            avx2::prefetch_chunk(model.primary.as_ptr(), model.auxiliary.as_ptr(), d, 0);
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            neon::prefetch_chunk(model.primary.as_ptr(), model.auxiliary.as_ptr(), d, 0);
        }
        _ => { let _ = (model, d); }
    }
}

/// Prefetches the first chunk of a single auxiliary row (`128` bytes).
#[inline(always)]
pub(super) fn prefetch_aux_row(p8: *const i8, row: usize) {
    let ptr = p8.wrapping_add(row * WIDTH);
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            // SAFETY: prefetch is a non-faulting hint.
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(ptr);
                _mm_prefetch::<_MM_HINT_T0>(ptr.wrapping_add(64));
            }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: `prfm` is a non-faulting hint.
            unsafe {
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr, options(nostack, preserves_flags));
                #[cfg(not(target_vendor = "apple"))]
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) ptr.wrapping_add(64), options(nostack, preserves_flags));
            }
        }
        _ => { let _ = ptr; }
    }
}

/// Prefetches only the primary rows of `d` (used when aux rows were prefetched early).
#[inline(always)]
pub(super) fn prefetch_primary(model: &Model, d: &Delta) {
    let only_primary = Delta {
        add_primary: d.add_primary,
        sub_primary: d.sub_primary,
        add_aux: &[],
        sub_aux: &[],
    };
    prefetch(model, &only_primary);
}

/// The pairwise clipped products of both perspectives (`first`'s accumulator, then
/// `second`'s) and their non-zero groups: `((clamp(a, 0, 127) * clamp(b, 0, 127)) >> 7)`
/// of each column `i < 512` and its partner `i + 512`.
#[inline]
pub(super) fn transform(first: &[i16; WIDTH], second: &[i16; WIDTH]) -> Input {
    let mut bytes = MaybeUninit::<[u8; WIDTH]>::uninit();
    let mut nnz = [const { MaybeUninit::uninit() }; GROUPS];
    let mut len = 0usize;
    let halves = [first, second];
    for (p, acc) in halves.into_iter().enumerate() {
        // SAFETY: `bytes` is `WIDTH` contiguous `u8`s; each half writes every byte of its
        // disjoint `WIDTH / 2` slice before `bytes.assume_init()` below.
        let out: &mut [u8; WIDTH / 2] =
            unsafe { &mut *bytes.as_mut_ptr().cast::<u8>().add(p * (WIDTH / 2)).cast() };
        let base = (p * GROUPS / 2) as u16;
        len = cfg_select! {
            all(target_arch = "x86_64", target_feature = "avx2") => {
                // SAFETY: `len <= GROUPS / 2` before each half, so the half's at
                // most `GROUPS / 2` indices, written eight at a time, stay inside
                // `nnz`; AVX2 is enabled by the build.
                unsafe { avx2::transform(acc, out, &mut nnz, len, base) }
            }
            all(target_arch = "aarch64", target_feature = "neon") => {
                // SAFETY: as above; NEON is enabled by the build.
                unsafe { neon::transform(acc, out, &mut nnz, len, base) }
            }
            all(target_arch = "wasm32", target_feature = "simd128") => {
                // SAFETY: as above; SIMD128 is enabled by the build.
                unsafe { wasm::transform(acc, out, &mut nnz, len, base) }
            }
            _ => { scalar::transform(acc, out, &mut nnz, len, base) }
        };
    }
    Input {
        // SAFETY: both disjoint `WIDTH / 2` halves of `bytes` were fully written above.
        bytes: unsafe { bytes.assume_init() },
        nnz,
        len,
    }
}

/// One dense layer, `out = biases + W x`, over the listed input groups only (the
/// others being zero). Every byte of `input` is at most 127 and every group below
/// `input.len() / 4`, which the callers' types guarantee.
#[inline]
fn dense(input: &[u8], groups: &[u16], biases: &[i32; 32], weights: &[i8]) -> [i32; 32] {
    assert_eq!(weights.len(), input.len() * 32, "a dense layer's weights");
    debug_assert!(groups.iter().all(|&g| usize::from(g) < input.len() / 4));
    debug_assert!(input.iter().all(|&b| b <= 127));
    cfg_select! {
        all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ) => {
            // SAFETY: every group is an input group, whose 128 weights are in
            // `weights` (its length checked above); the features are the build's.
            unsafe { avx512::dense(input, groups, biases, weights) }
        }
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: as above, and every byte is at most 127, which keeps
            // `vpmaddubsw` from saturating; AVX2 is enabled by the build.
            unsafe { avx2::dense(input, groups, biases, weights) }
        }
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod") => {
            // SAFETY: as above, and every byte is at most 127, so it reads the same
            // as `i8`; NEON and dotprod are enabled by the build.
            unsafe { neon::dense(input, groups, biases, weights) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: as above; SIMD128 is enabled by the build.
            unsafe { wasm::dense(input, groups, biases, weights) }
        }
        _ => { scalar::dense(input, groups, biases, weights) }
    }
}

#[inline]
fn activate_into(input: &[i32; 32], out: &mut [u8; 64]) {
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: AVX2 is enabled by the build.
            unsafe { avx2::activate(input, out) }
        }
        all(target_arch = "aarch64", target_feature = "neon") => {
            // SAFETY: NEON is enabled by the build.
            unsafe { neon::activate(input, out) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: SIMD128 is enabled by the build.
            unsafe { wasm::activate(input, out) }
        }
        _ => { scalar::activate(input, out) }
    }
}

/// `activate`: each output twice, squared (`c^2 >> 19`) and linear (`c / 64`), both
/// clipped to `[0, 127]` after the input is clipped to `[-8192, 8192]`.
#[cfg(test)]
#[inline]
pub(super) fn activate(input: &[i32; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    activate_into(input, &mut out);
    out
}

/// `Σ x[i] * w[i]` over the 128 activated bytes (each at most 127).
#[inline]
fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    debug_assert!(x.iter().all(|&b| b <= 127));
    cfg_select! {
        all(target_arch = "x86_64", target_feature = "avx2") => {
            // SAFETY: every byte is at most 127 (the activation's ceiling), so
            // `vpmaddubsw` does not saturate; AVX2 is enabled by the build.
            unsafe { avx2::dot128(x, w) }
        }
        all(target_arch = "aarch64", target_feature = "neon", target_feature = "dotprod") => {
            // SAFETY: bytes at most 127 read the same as `i8`; the features are the
            // build's.
            unsafe { neon::dot128(x, w) }
        }
        all(target_arch = "wasm32", target_feature = "simd128") => {
            // SAFETY: SIMD128 is enabled by the build.
            unsafe { wasm::dot128(x, w) }
        }
        _ => { scalar::dot128(x, w) }
    }
}

/// `neural_score`: the bucket's network on `input`, a shortcut from the first layer's
/// last two outputs, divided by 28 and clipped to `±31753`.
#[inline]
pub(super) fn propagate(net: &Dense, input: &Input) -> i32 {
    let first = dense(&input.bytes, input.nnz(), &net.b0, &net.w0);
    let mut act = MaybeUninit::<[u8; 128]>::uninit();
    // SAFETY: `front` and `back` are disjoint 64-byte halves of `act`, both completely
    // initialized by `activate_into` before `act.assume_init()`.
    let act = unsafe {
        let base = act.as_mut_ptr().cast::<u8>();
        let front = &mut *base.cast::<[u8; 64]>();
        activate_into(&first, front);
        let second = dense(front, &ALL_HIDDEN, &net.b1, &net.w1);
        let back = &mut *base.add(64).cast::<[u8; 64]>();
        activate_into(&second, back);
        act.assume_init()
    };
    let output = net
        .b2
        .wrapping_add(first[30])
        .wrapping_sub(first[31])
        .wrapping_add(dot128(&act, &net.w2));
    (output / 28).clamp(-31_753, 31_753)
}
