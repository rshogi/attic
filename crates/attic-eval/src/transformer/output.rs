//! The output transform: a filled [`Accumulator`] to fc_0's input.
//!
//! [`Accumulator::output_transform`] makes the bytes alone. A build with a sparse fc_0 uses the
//! fused forms, which list the non-zero 4-byte chunks in the same pass over the accumulator, so
//! that fc_0 need not look for them again.

use attic_state::Color;

use super::{Accumulator, FT_OUTPUT_DIMS};
use crate::simd::post_ft_kernel;
#[cfg(feature = "sfnn_txd")]
use crate::types::NnueNetwork;

/// fc_0 input bytes per perspective.
const HALF: usize = FT_OUTPUT_DIMS / 2;

/// Unfilled storage for one evaluation's fc_0 input and its non-zero chunk indices. Never
/// zeroed: the transform that borrows it returns the parts it wrote.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(attic_neon, feature = "nnue_standard")
))]
#[repr(C, align(64))]
pub(crate) struct SparseInput {
    #[cfg(not(all(feature = "nnue_standard", target_arch = "wasm32")))]
    lanes: [std::mem::MaybeUninit<u8>; FT_OUTPUT_DIMS],
    /// Eight slots over the most there can be, since a kernel stores eight at a time.
    #[cfg(not(all(feature = "nnue_standard", target_arch = "wasm32")))]
    nnz: [std::mem::MaybeUninit<u16>; FT_OUTPUT_DIMS / 4 + 8],
    /// The standard shapes' WASM fc_0 reads `i16` lanes, and lists pairs of them.
    #[cfg(all(feature = "nnue_standard", target_arch = "wasm32"))]
    lanes: [std::mem::MaybeUninit<i16>; FT_OUTPUT_DIMS],
    #[cfg(all(feature = "nnue_standard", target_arch = "wasm32"))]
    nnz: [std::mem::MaybeUninit<u16>; FT_OUTPUT_DIMS / 2 + 8],
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(attic_neon, feature = "nnue_standard")
))]
impl SparseInput {
    #[inline(always)]
    pub(crate) fn new() -> Self {
        SparseInput {
            lanes: [const { std::mem::MaybeUninit::uninit() }; _],
            nnz: [const { std::mem::MaybeUninit::uninit() }; _],
        }
    }

    /// Fill both halves with `half(is_second, lanes, nnz, first_index)`, which returns how many
    /// indices it wrote, and return the input with the list of its non-zero chunks.
    ///
    /// # Safety
    /// `half` must write all `HALF` lanes at the pointer it is given and, from `nnz` on, as many
    /// indices as it returns: at most one per chunk of the half, each `first_index` plus the
    /// chunk's place in it. It may scribble on up to eight slots past the last.
    #[cfg(not(all(feature = "nnue_standard", target_arch = "wasm32")))]
    #[inline(always)]
    unsafe fn fill(
        &mut self,
        half: impl Fn(bool, *mut u8, *mut u16, u16) -> usize,
    ) -> (&[u8; FT_OUTPUT_DIMS], &[u16]) {
        let lanes = self.lanes.as_mut_ptr().cast::<u8>();
        let nnz = self.nnz.as_mut_ptr().cast::<u16>();
        // SAFETY: by the contract above the two calls initialise every lane and the first
        // `count` indices, inside the two arrays.
        unsafe {
            let first = half(false, lanes, nnz, 0);
            let second = half(true, lanes.add(HALF), nnz.add(first), (HALF / 4) as u16);
            (
                &*lanes.cast::<[u8; FT_OUTPUT_DIMS]>(),
                std::slice::from_raw_parts(nnz, first + second),
            )
        }
    }
}

impl Accumulator {
    /// The two perspectives' accumulators, the side to move's first.
    #[inline(always)]
    fn halves(&self, stm: Color) -> [&[i16]; 2] {
        [self.perspective(stm), self.perspective(stm.flip())]
    }

    /// Pack the accumulator into `out`, the byte input buffer for L1, as the
    /// [`transformer`](super) module head describes.
    ///
    /// The threat shape's accumulator is at the scale the file holds, so there each lane is
    /// clamped to `[0, 127]` and the product shifted by 7.
    #[cfg(feature = "sfnn")]
    pub fn output_transform(&self, stm: Color, out: &mut [u8; FT_OUTPUT_DIMS]) {
        for (half, out) in self
            .halves(stm)
            .into_iter()
            .zip(out.as_chunks_mut::<HALF>().0)
        {
            #[cfg(not(feature = "sfnn_threat"))]
            post_ft_kernel::ewm_one_perspective(half, out);
            #[cfg(feature = "sfnn_threat")]
            post_ft_kernel::ewm_one_perspective_file_scale(half, out);
        }
    }

    /// The standard shapes' output transform: clip each accumulator to a byte
    /// and lay the two perspectives side by side.
    ///
    /// No element-wise multiply and so no halving — `nnue_feature_transformer.h`
    /// clamps to `[0, 127]` with no shift, and fc_0 reads both halves, which is
    /// why [`FT_OUTPUT_DIMS`] is twice [`HIDDEN_SIZE`](crate::types::HIDDEN_SIZE) here and
    /// equal to it for the SFNN shapes above.
    #[cfg(feature = "nnue_standard")]
    pub fn output_transform(&self, stm: Color, out: &mut [u8; FT_OUTPUT_DIMS]) {
        for (half, out) in self
            .halves(stm)
            .into_iter()
            .zip(out.as_chunks_mut::<HALF>().0)
        {
            post_ft_kernel::clip_i16_to_u7(half, out);
        }
    }

    /// [`Self::output_transform`] into `buf`, with the indices of the non-zero 4-byte chunks.
    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128", feature = "sfnn"),
            all(attic_neon, feature = "nnue_standard")
        ),
        not(feature = "sfnn_txd")
    ))]
    #[inline]
    pub(crate) fn output_transform_with_nnz<'a>(
        &self,
        stm: Color,
        buf: &'a mut SparseInput,
    ) -> (&'a [u8; FT_OUTPUT_DIMS], &'a [u16]) {
        #[cfg(feature = "nnue_standard")]
        use post_ft_kernel::clip_i16_to_u7_with_nnz_ptr as kernel;
        #[cfg(feature = "sfnn_threat")]
        use post_ft_kernel::ewm_one_perspective_file_scale_with_nnz_ptr as kernel;
        #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
        use post_ft_kernel::ewm_one_perspective_with_nnz_ptr as kernel;

        let halves = self.halves(stm);
        // SAFETY: a perspective is `HIDDEN_SIZE` lanes, from which the kernel fills `HALF`
        // bytes and lists their non-zero chunks from the index it is given.
        unsafe {
            buf.fill(|second, out, nnz, base| {
                kernel(halves[usize::from(second)].as_ptr(), out, nnz, base)
            })
        }
    }

    /// [`Self::output_transform`] with the bytes kept as `i16`, which the WASM SIMD128 fc_0
    /// reads without narrowing, and the indices of the non-zero lane pairs.
    #[cfg(all(
        feature = "nnue_standard",
        target_arch = "wasm32",
        target_feature = "simd128"
    ))]
    #[inline]
    pub(crate) fn output_transform_pairs<'a>(
        &self,
        stm: Color,
        buf: &'a mut SparseInput,
    ) -> (&'a [i16; FT_OUTPUT_DIMS], &'a [u16]) {
        use post_ft_kernel::clip_i16_to_u7_pairs_with_nnz_ptr as kernel;
        let [first, second] = self.halves(stm);
        let lanes = buf.lanes.as_mut_ptr().cast::<i16>();
        let nnz = buf.nnz.as_mut_ptr().cast::<u16>();
        // SAFETY: a perspective is `HIDDEN_SIZE == HALF` lanes. Each call fills as many lanes
        // and lists at most `HALF / 2` pairs, inside the two arrays.
        unsafe {
            let a = kernel(first.as_ptr(), lanes, nnz, 0);
            let b = kernel(
                second.as_ptr(),
                lanes.add(HALF),
                nnz.add(a),
                (HALF / 2) as u16,
            );
            (
                &*lanes.cast::<[i16; FT_OUTPUT_DIMS]>(),
                std::slice::from_raw_parts(nnz, a + b),
            )
        }
    }
}

#[cfg(feature = "sfnn_txd")]
impl Accumulator {
    /// Rijin's output transform: the same layout and the same clamp and multiply, on each half
    /// with the doubled threat rows of `pos` added onto its lanes `0..128` and `384..512` first
    /// (see [`crate::threat_txd`]). The accumulator itself carries no threat rows; they are
    /// enumerated afresh here, as Rijin does at every evaluation.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    pub fn output_transform_txd(
        &self,
        net: &NnueNetwork,
        pos: &attic_state::Position,
        out: &mut [u8; FT_OUTPUT_DIMS],
    ) {
        let mut rows = crate::threat_txd::ThreatRows::new();
        crate::threat_txd::collect(pos, &mut rows);
        self.output_transform_txd_with_rows(net, pos.side_to_move(), &rows, out);
    }

    /// [`Self::output_transform_txd`] using pre-collected (and early-prefetched)
    /// threat rows.
    #[inline]
    pub fn output_transform_txd_with_rows(
        &self,
        net: &NnueNetwork,
        stm: Color,
        rows: &crate::threat_txd::ThreatRows,
        out: &mut [u8; FT_OUTPUT_DIMS],
    ) {
        for (color, out) in [stm, stm.flip()]
            .into_iter()
            .zip(out.as_chunks_mut::<HALF>().0)
        {
            post_ft_kernel::ewm_one_perspective_txd(
                self.perspective(color),
                &net.threat_weights,
                rows.of(color),
                out,
            );
        }
    }

    /// [`Self::output_transform_txd_with_rows`] into `buf`, with the indices of the non-zero
    /// 4-byte chunks.
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    #[inline]
    pub(crate) fn output_transform_txd_with_nnz<'a>(
        &self,
        net: &NnueNetwork,
        stm: Color,
        rows: &crate::threat_txd::ThreatRows,
        buf: &'a mut SparseInput,
    ) -> (&'a [u8; FT_OUTPUT_DIMS], &'a [u16]) {
        // SAFETY: the kernel fills `HALF` bytes and lists their non-zero chunks from the index
        // it is given; the network holds every row `collect` can name.
        unsafe {
            buf.fill(|second, out, nnz, base| {
                let color = if second { stm.flip() } else { stm };
                post_ft_kernel::ewm_one_perspective_txd_with_nnz_ptr(
                    self.perspective(color),
                    &net.threat_weights,
                    rows.of(color),
                    out,
                    nnz,
                    base,
                )
            })
        }
    }
}
