//! Feature-transformer accumulator and its output transform, ported from the
//! reference engine. The layer-stack forward pass lives in [`crate::network`],
//! the per-lane kernels in [`crate::simd`].
//!
//! ## Incremental update
//!
//! Each perspective is derived from the pre-move accumulator independently: one
//! whose own king moved is rebuilt from scratch, and every other copies the
//! previous half and applies an add/sub feature delta. The accumulator being a
//! linear sum of `i16` weight columns, `prev - removed + added` equals a
//! from-scratch refresh of the post-move position **exactly**, bit for bit
//! under wrapping arithmetic.
//!
//! ## Layout
//!
//! Index `[Color::Black]` always holds Black's half and `[Color::White]`
//! White's; the side-to-move reordering happens only in the output transform,
//! as it does in the reference.
//!
//! ## The threat shape
//!
//! Under `sfnn_halfkahm2_threat_1024_15_64_8gp` each half also carries the sum of the rows of
//! the position's active threat features ([`crate::threat`]), and the accumulator keeps the
//! list of rows each half was built from. Those rows depend on *every* piece's attacks, so a
//! quiet move can change dozens of them and no per-piece delta says which. The update is
//! therefore: enumerate the child's list from scratch, compare it with the parent's, and
//! apply the difference. The child's list is never made by patching the parent's, because
//! the cap at 128 edges makes a list depend on the order of the whole enumeration. A half
//! whose own king moved is rebuilt, threat rows included, as the HalfKA part always is.
//!
//! `threat_force_refresh` turns every update into a rebuild; a search must come out the same
//! either way, which is the end-to-end check of the diff.
//!
//! ## Output transform
//!
//! The transform folds each perspective's [`HIDDEN_SIZE`] values to half as
//! many bytes by pairing lane `j` with lane `j + HIDDEN_SIZE/2`, clamping each
//! to `[0, 254]` — the post-×2-scale analogue of `[0, 127]` — then multiplying
//! and shifting right by 9. The two perspectives are laid out
//! `[stm-half | ~stm-half]`.

use attic_state::{Color, Move, Position};

use crate::aligned::Aligned64;
use crate::features::{
    FeatureIndex, MoveDelta, active_features, changed_indices, requires_full_refresh,
};
use crate::finny::FinnyCache;
#[cfg(any(
    feature = "sfnn",
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use crate::simd::post_ft_kernel;
use crate::simd::transformer_kernel;
#[cfg(feature = "sfnn_threat")]
use crate::threat::{MAX_LIST, ThreatDiff, ThreatList, build_lists};
use crate::types::{FC_0_INPUT_DIMS, HIDDEN_SIZE, NnueNetwork};

/// Width of the byte buffer the output transform fills: one lane per fc_0
/// input.
pub const FT_OUTPUT_DIMS: usize = FC_0_INPUT_DIMS;

/// Per-perspective feature-transformer accumulator: one `i16` vector of
/// [`HIDDEN_SIZE`] per perspective, each in its own cache-line-aligned buffer.
#[derive(Debug)]
pub struct Accumulator {
    /// Indexed by [`Color::index`]; see the module head on the layout.
    perspectives: [Aligned64<i16>; Color::COUNT],
    /// The threat rows each half's sum was built from, so that the next position's list
    /// can be compared with it. Meaningful only once the accumulator has been filled by a
    /// refresh or a derive.
    #[cfg(feature = "sfnn_threat")]
    threats: [ThreatList; Color::COUNT],
}

impl Accumulator {
    /// Allocates a zeroed accumulator (both perspectives all-zero).
    pub fn new() -> Self {
        Accumulator {
            perspectives: [
                Aligned64::<i16>::zeroed(HIDDEN_SIZE),
                Aligned64::<i16>::zeroed(HIDDEN_SIZE),
            ],
            #[cfg(feature = "sfnn_threat")]
            threats: [ThreatList::EMPTY; Color::COUNT],
        }
    }

    /// The threat rows `color`'s half was built from.
    #[cfg(feature = "sfnn_threat")]
    pub fn threat_list(&self, color: Color) -> &ThreatList {
        &self.threats[color.index()]
    }

    /// Read-only view of one perspective's accumulator half.
    pub fn perspective(&self, color: Color) -> &[i16] {
        &self.perspectives[color.index()]
    }

    /// Rebuild both perspectives from the network's FT biases plus the sum of
    /// the weight columns for each perspective's active features.
    ///
    /// The column addition wraps. Overflow there is intentional and matches
    /// upstream: the downstream clipped output transform saturates anyway.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king (via [`active_features`]).
    pub fn refresh(&mut self, net: &NnueNetwork, pos: &Position) {
        #[cfg(feature = "sfnn_threat")]
        let lists = build_lists(pos);
        for color in [Color::Black, Color::White] {
            let feats = active_features(pos, color);
            refresh_perspective(
                &mut self.perspectives[color.index()],
                &net.ft_biases,
                &net.ft_weights,
                &feats,
            );
            #[cfg(feature = "sfnn_threat")]
            {
                let i = color.index();
                self.threats[i] = lists[i];
                add_threat_list(&mut self.perspectives[i], net, &lists[i]);
            }
        }
    }

    /// Incrementally derive the accumulator *after* `mv` from `self`, the
    /// accumulator for the position *before* it.
    ///
    /// `pos` must be the pre-move position. This does its own
    /// `do_move`/`undo_move` internally to read the post-move active features,
    /// so `pos` comes back byte-for-byte unchanged and the caller still applies
    /// the real move itself.
    ///
    /// # Panics
    /// Panics if `pos` (before or after `mv`) is missing either king.
    pub fn update_after_move(
        &self,
        net: &NnueNetwork,
        pos: &mut Position,
        mv: Move,
    ) -> Accumulator {
        let refresh = [
            requires_full_refresh(mv, Color::Black),
            requires_full_refresh(mv, Color::White),
        ];

        // A perspective that will refresh needs no pre-move feature scan.
        let before: [Vec<FeatureIndex>; Color::COUNT] = [
            if refresh[Color::Black.index()] {
                Vec::new()
            } else {
                active_features(pos, Color::Black)
            },
            if refresh[Color::White.index()] {
                Vec::new()
            } else {
                active_features(pos, Color::White)
            },
        ];

        let undo = pos.do_move(mv);

        #[cfg(feature = "sfnn_threat")]
        let lists = build_lists(pos);
        let mut next = Accumulator::new();
        for color in [Color::Black, Color::White] {
            let i = color.index();
            if refresh[i] {
                refresh_perspective(
                    &mut next.perspectives[i],
                    &net.ft_biases,
                    &net.ft_weights,
                    &active_features(pos, color),
                );
                #[cfg(feature = "sfnn_threat")]
                {
                    next.threats[i] = lists[i];
                    add_threat_list(&mut next.perspectives[i], net, &lists[i]);
                }
            } else {
                let after = active_features(pos, color);
                let (removed, added) = changed_indices(&before[i], &after);
                next.perspectives[i].copy_from_slice(&self.perspectives[i]);
                apply_diff(&mut next.perspectives[i], &net.ft_weights, &added, &removed);
                #[cfg(feature = "sfnn_threat")]
                {
                    next.threats[i] = lists[i];
                    apply_threat_change(
                        &mut next.perspectives[i],
                        net,
                        &self.threats[i],
                        &lists[i],
                    );
                }
            }
        }

        pos.undo_move(mv, undo);
        next
    }

    /// Write the post-move accumulator into `dst`, deriving each perspective
    /// from `src` plus a move-derived [`MoveDelta`] — the hot-path form, with no
    /// feature scan and no internal `do_move`/`undo_move`.
    ///
    /// `post_pos` must be the position **after** the move, and is read only to
    /// full-refresh a perspective whose own king moved. Writing into a
    /// caller-owned `dst` lets the search reuse a preallocated per-worker stack.
    ///
    /// # Panics
    /// Panics if `post_pos` is missing either king (via [`active_features`] on a
    /// refreshed perspective).
    pub fn derive_into(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        post_pos: &Position,
        delta: &MoveDelta,
    ) {
        #[cfg(feature = "sfnn_threat")]
        let lists = build_lists(post_pos);
        for color in [Color::Black, Color::White] {
            let i = color.index();
            match delta.half(color) {
                Some(pd) if !FORCE_REFRESH => {
                    transformer_kernel::derive_features(
                        &mut dst.perspectives[i],
                        &src.perspectives[i],
                        &net.ft_weights,
                        pd.added(),
                        pd.removed(),
                    );
                    #[cfg(feature = "sfnn_threat")]
                    {
                        dst.threats[i] = lists[i];
                        apply_threat_change(
                            &mut dst.perspectives[i],
                            net,
                            &src.threats[i],
                            &lists[i],
                        );
                    }
                }
                _ => {
                    refresh_perspective(
                        &mut dst.perspectives[i],
                        &net.ft_biases,
                        &net.ft_weights,
                        &active_features(post_pos, color),
                    );
                    #[cfg(feature = "sfnn_threat")]
                    {
                        dst.threats[i] = lists[i];
                        add_threat_list(&mut dst.perspectives[i], net, &lists[i]);
                    }
                }
            }
        }
    }

    /// [`Accumulator::derive_into`] with the king-move rebuild routed through a
    /// worker-private finny table, which diffs the post-move feature list
    /// against a cached refreshed half instead of rebuilding from the biases.
    ///
    /// Still bit-identical to [`Accumulator::refresh`] on `post_pos`: the cache
    /// stores a *sum of columns*, and wrapping `i16` addition does not care how
    /// that sum is decomposed.
    ///
    /// The reference ships its own finny tables dormant behind an undefined
    /// `USE_FINNY_TABLES`, so this adapts code it does not itself run. Being
    /// value-invariant, it changes no search behaviour and no node count.
    ///
    /// # Panics
    /// Panics if `post_pos` is missing either king.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        post_pos: &Position,
        delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        // A forced-refresh build leaves the finny table out as well: it is the build that
        // has nothing incremental in it, to be compared with one that has.
        if FORCE_REFRESH {
            Self::derive_into(src, dst, net, post_pos, delta);
            return;
        }
        #[cfg(feature = "sfnn_threat")]
        let lists = build_lists(post_pos);
        for color in [Color::Black, Color::White] {
            let i = color.index();
            match delta.half(color) {
                Some(pd) => {
                    transformer_kernel::derive_features(
                        &mut dst.perspectives[i],
                        &src.perspectives[i],
                        &net.ft_weights,
                        pd.added(),
                        pd.removed(),
                    );
                    #[cfg(feature = "sfnn_threat")]
                    {
                        dst.threats[i] = lists[i];
                        apply_threat_change(
                            &mut dst.perspectives[i],
                            net,
                            &src.threats[i],
                            &lists[i],
                        );
                    }
                }
                None => {
                    // The cached half is bias plus HalfKA rows; the threat rows go on top.
                    cache.refresh_into(net, post_pos, color, &mut dst.perspectives[i]);
                    #[cfg(feature = "sfnn_threat")]
                    {
                        dst.threats[i] = lists[i];
                        add_threat_list(&mut dst.perspectives[i], net, &lists[i]);
                    }
                }
            }
        }
    }

    /// Incremental-only derive for lazy accumulator materialization when both
    /// halves have deltas (`delta.is_both_incremental()`) and no threat list
    /// lives inside the accumulator.
    #[cfg(not(feature = "sfnn_threat"))]
    #[inline]
    pub fn derive_incremental(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        delta: &MoveDelta,
    ) {
        for color in [Color::Black, Color::White] {
            Self::derive_incremental_perspective(src, dst, net, delta, color);
        }
    }

    /// Incremental derive for a single perspective `color`.
    #[cfg(not(feature = "sfnn_threat"))]
    #[inline]
    pub fn derive_incremental_perspective(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        delta: &MoveDelta,
        color: Color,
    ) {
        let i = color.index();
        let pd = delta
            .half(color)
            .expect("derive_incremental_perspective requires an incremental half");
        transformer_kernel::derive_features(
            &mut dst.perspectives[i],
            &src.perspectives[i],
            &net.ft_weights,
            pd.added(),
            pd.removed(),
        );
    }

    /// Refresh a single perspective `color` through the worker's [`FinnyCache`]
    /// (or from scratch when `FORCE_REFRESH` is enabled).
    #[cfg(not(feature = "sfnn_threat"))]
    #[inline]
    pub fn refresh_perspective_cached(
        &mut self,
        net: &NnueNetwork,
        pos: &Position,
        color: Color,
        cache: &mut FinnyCache,
    ) {
        let i = color.index();
        if FORCE_REFRESH {
            refresh_perspective(
                &mut self.perspectives[i],
                &net.ft_biases,
                &net.ft_weights,
                &active_features(pos, color),
            );
        } else {
            cache.refresh_into(net, pos, color, &mut self.perspectives[i]);
        }
    }

    /// Placeholder for `sfnn_threat` (never called because threat accumulators
    /// update eagerly against `post_pos`).
    #[cfg(feature = "sfnn_threat")]
    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &NnueNetwork,
        _delta: &MoveDelta,
    ) {
        unreachable!("sfnn_threat updates eagerly in push_accumulator");
    }

    /// Pack the accumulator into `out`, the byte input buffer for L1, as the
    /// module head describes.
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub fn output_transform(&self, stm: Color, out: &mut [u8; FT_OUTPUT_DIMS]) {
        const HALF: usize = HIDDEN_SIZE / 2;
        let stm_half = &self.perspectives[stm.index()];
        let other_half = &self.perspectives[stm.flip().index()];
        post_ft_kernel::ewm_one_perspective(stm_half, &mut out[..HALF]);
        post_ft_kernel::ewm_one_perspective(other_half, &mut out[HALF..]);
    }

    /// Rijin's output transform: the same layout and the same clamp and multiply, on each half
    /// with the doubled threat rows of `pos` added onto its lanes `0..128` and `384..512` first
    /// (see [`crate::threat_txd`]). The accumulator itself carries no threat rows; they are
    /// enumerated afresh here, as Rijin does at every evaluation.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    #[cfg(feature = "sfnn_txd")]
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
    #[cfg(feature = "sfnn_txd")]
    #[inline]
    pub fn output_transform_txd_with_rows(
        &self,
        net: &NnueNetwork,
        stm: Color,
        rows: &crate::threat_txd::ThreatRows,
        out: &mut [u8; FT_OUTPUT_DIMS],
    ) {
        const HALF: usize = HIDDEN_SIZE / 2;
        for (color, dst) in [(stm, 0), (stm.flip(), HALF)] {
            post_ft_kernel::ewm_one_perspective_txd(
                &self.perspectives[color.index()],
                &net.threat_weights,
                rows.of(color),
                &mut out[dst..dst + HALF],
            );
        }
    }

    /// Fused [`Self::output_transform_txd_with_rows`] + SIMD NNZ scan writing
    /// directly to uninitialized `out` and `nnz_buf` (with +8 slack).
    #[cfg(all(
        feature = "sfnn_txd",
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    #[inline]
    pub fn output_transform_txd_with_rows_uninit_with_nnz(
        &self,
        net: &NnueNetwork,
        stm: Color,
        rows: &crate::threat_txd::ThreatRows,
        out: &mut [std::mem::MaybeUninit<u8>; FT_OUTPUT_DIMS],
        nnz_buf: &mut [std::mem::MaybeUninit<u16>; FT_OUTPUT_DIMS / 4 + 8],
    ) -> usize {
        const HALF: usize = HIDDEN_SIZE / 2;
        let out_ptr = out.as_mut_ptr().cast::<u8>();
        let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();
        let other = stm.flip();
        // SAFETY: `out` has `2 * HALF == FT_OUTPUT_DIMS` bytes, and `nnz_buf`
        // has `FT_OUTPUT_DIMS / 4 + 8` slots; both halves emit at most
        // `FT_OUTPUT_DIMS / 4` indices, leaving >= 8 slack slots.
        unsafe {
            let c0 = post_ft_kernel::ewm_one_perspective_txd_with_nnz_ptr(
                &self.perspectives[stm.index()],
                &net.threat_weights,
                rows.of(stm),
                out_ptr,
                nnz_ptr,
                0,
            );
            let c1 = post_ft_kernel::ewm_one_perspective_txd_with_nnz_ptr(
                &self.perspectives[other.index()],
                &net.threat_weights,
                rows.of(other),
                out_ptr.add(HALF),
                nnz_ptr.add(c0),
                (HALF / 4) as u16,
            );
            c0 + c1
        }
    }

    /// The threat shape's output transform: the same layout, on an accumulator at the scale
    /// the file holds, so each lane is clamped to `[0, 127]` and the product shifted by 7.
    #[cfg(feature = "sfnn_threat")]
    pub fn output_transform(&self, stm: Color, out: &mut [u8; FT_OUTPUT_DIMS]) {
        const HALF: usize = HIDDEN_SIZE / 2;
        let stm_half = &self.perspectives[stm.index()];
        let other_half = &self.perspectives[stm.flip().index()];
        post_ft_kernel::ewm_one_perspective_file_scale(stm_half, &mut out[..HALF]);
        post_ft_kernel::ewm_one_perspective_file_scale(other_half, &mut out[HALF..]);
    }

    /// The standard shapes' output transform: clip each accumulator to a byte
    /// and lay the two perspectives side by side.
    ///
    /// No element-wise multiply and so no halving — `nnue_feature_transformer.h`
    /// clamps to `[0, 127]` with no shift, and fc_0 reads both halves, which is
    /// why [`FT_OUTPUT_DIMS`] is twice [`HIDDEN_SIZE`] here and equal to it for
    /// the SFNN shapes above.
    #[cfg(feature = "nnue_standard")]
    pub fn output_transform(&self, stm: Color, out: &mut [u8; FT_OUTPUT_DIMS]) {
        let stm_half = &self.perspectives[stm.index()];
        let other_half = &self.perspectives[stm.flip().index()];
        #[cfg(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        {
            post_ft_kernel::clip_i16_to_u7(stm_half, &mut out[..HIDDEN_SIZE]);
            post_ft_kernel::clip_i16_to_u7(other_half, &mut out[HIDDEN_SIZE..]);
        }
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            let halves = [stm_half, other_half];
            let (chunks, _) = out.as_chunks_mut::<HIDDEN_SIZE>();
            for (half, chunk) in halves.iter().zip(chunks) {
                for (slot, &sum) in chunk.iter_mut().zip(half.iter()) {
                    *slot = sum.clamp(0, 127) as u8;
                }
            }
        }
    }

    /// Fused output transform + branchless SIMD `find_nnz` directly into an
    /// uninitialized `FT_OUTPUT_DIMS`-byte buffer and an uninitialized `nnz`
    /// buffer (with +8 slack slots). Returns the number of non-zero 4-byte
    /// chunks written to `nnz_buf`.
    #[cfg(all(
        any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        not(feature = "sfnn_txd"),
        not(all(
            feature = "sfnn_halfkahm2_1536_15_32_k3k3",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vnni"
        ))
    ))]
    #[inline]
    pub fn output_transform_uninit_with_nnz(
        &self,
        stm: Color,
        out: &mut [std::mem::MaybeUninit<u8>; FT_OUTPUT_DIMS],
        nnz_buf: &mut [std::mem::MaybeUninit<u16>; FT_OUTPUT_DIMS / 4 + 8],
    ) -> usize {
        let stm_half = &self.perspectives[stm.index()];
        let other_half = &self.perspectives[stm.flip().index()];
        let out_ptr = out.as_mut_ptr().cast::<u8>();
        let nnz_ptr = nnz_buf.as_mut_ptr().cast::<u16>();

        #[cfg(feature = "sfnn")]
        {
            const HALF: usize = HIDDEN_SIZE / 2;
            // SAFETY: `out` has `2 * HALF == FT_OUTPUT_DIMS` bytes, and `nnz_buf` has
            // `FT_OUTPUT_DIMS / 4 + 8` slots; both halves together emit at most
            // `FT_OUTPUT_DIMS / 4` indices, leaving >= 8 slack slots for the final
            // 16-byte SIMD store.
            #[cfg(feature = "sfnn_threat")]
            unsafe {
                let c0 = post_ft_kernel::ewm_one_perspective_file_scale_with_nnz_ptr(
                    stm_half.as_ptr(),
                    out_ptr,
                    nnz_ptr,
                    0,
                );
                let c1 = post_ft_kernel::ewm_one_perspective_file_scale_with_nnz_ptr(
                    other_half.as_ptr(),
                    out_ptr.add(HALF),
                    nnz_ptr.add(c0),
                    (HALF / 4) as u16,
                );
                c0 + c1
            }
            #[cfg(not(feature = "sfnn_threat"))]
            unsafe {
                let c0 = post_ft_kernel::ewm_one_perspective_with_nnz_ptr(
                    stm_half.as_ptr(),
                    out_ptr,
                    nnz_ptr,
                    0,
                );
                let c1 = post_ft_kernel::ewm_one_perspective_with_nnz_ptr(
                    other_half.as_ptr(),
                    out_ptr.add(HALF),
                    nnz_ptr.add(c0),
                    (HALF / 4) as u16,
                );
                c0 + c1
            }
        }
        #[cfg(feature = "nnue_standard")]
        {
            // SAFETY: `out` has `2 * HIDDEN_SIZE == FT_OUTPUT_DIMS` bytes, and `nnz_buf`
            // has `FT_OUTPUT_DIMS / 4 + 8` slots.
            unsafe {
                let c0 = post_ft_kernel::clip_i16_to_u7_with_nnz_ptr(
                    stm_half.as_ptr(),
                    out_ptr,
                    nnz_ptr,
                    0,
                );
                let c1 = post_ft_kernel::clip_i16_to_u7_with_nnz_ptr(
                    other_half.as_ptr(),
                    out_ptr.add(HIDDEN_SIZE),
                    nnz_ptr.add(c0),
                    (HIDDEN_SIZE / 4) as u16,
                );
                c0 + c1
            }
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether every update is a rebuild (the `threat_force_refresh` checking build). Under
/// Rijin's shape the threat rows are always summed afresh, so what it rebuilds there is the
/// HalfKA half, which the search otherwise derives move by move.
const FORCE_REFRESH: bool = cfg!(all(
    any(feature = "sfnn_threat", feature = "sfnn_txd"),
    feature = "threat_force_refresh"
));

/// Put every row of `list` on `out`: the refresh of the threat part of a half.
#[cfg(feature = "sfnn_threat")]
fn add_threat_list(out: &mut [i16], net: &NnueNetwork, list: &ThreatList) {
    let mut rows = [0u32; MAX_LIST];
    let n = list.rows_into(&mut rows);
    transformer_kernel::apply_threat_rows(out, &net.threat_weights, &[], &rows[..n]);
}

/// Turn the threat part of `out`, built from `old`, into the one `new` calls for.
#[cfg(feature = "sfnn_threat")]
fn apply_threat_change(out: &mut [i16], net: &NnueNetwork, old: &ThreatList, new: &ThreatList) {
    let mut diff = ThreatDiff::new();
    diff.between(old, new);
    transformer_kernel::apply_threat_rows(out, &net.threat_weights, diff.removed(), diff.added());
}

/// Rebuild one perspective's half: copy the biases, then add each active
/// feature's weight column. `ft_weights` is a row-major `[feature][lane]`
/// block.
pub(crate) fn refresh_perspective(
    out: &mut [i16],
    ft_biases: &[i16],
    ft_weights: &[i16],
    indices: &[FeatureIndex],
) {
    out.copy_from_slice(ft_biases);
    transformer_kernel::add_features(out, ft_weights, indices);
}

/// Apply a feature delta to an already-copied perspective half: subtract every
/// removed column and add every added column. Under wrapping `i16` the two
/// passes commute.
///
/// The common arities route to a fused kernel, one accumulator round-trip per
/// lane; any other shape falls back to a separate sub-then-add.
pub(crate) fn apply_diff(
    out: &mut [i16],
    weights: &[i16],
    added: &[FeatureIndex],
    removed: &[FeatureIndex],
) {
    match (added.len(), removed.len()) {
        (1, 1) => transformer_kernel::add_sub_features(out, weights, added, removed),
        (1, 2) => transformer_kernel::add_sub_sub_features(
            out,
            weights,
            &added[..1],
            &removed[..1],
            &removed[1..2],
        ),
        _ => {
            #[cfg(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(all(
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    feature = "sfnn_halfkahm2_1536_15_32_k3k3"
                ))
            ))]
            transformer_kernel::add_sub_features(out, weights, added, removed);
            #[cfg(not(all(
                target_arch = "x86_64",
                target_feature = "avx2",
                not(all(
                    target_feature = "avx512f",
                    target_feature = "avx512bw",
                    feature = "sfnn_halfkahm2_1536_15_32_k3k3"
                ))
            )))]
            {
                transformer_kernel::sub_features(out, weights, removed);
                transformer_kernel::add_features(out, weights, added);
            }
        }
    }
}

#[cfg(test)]
#[allow(unused_imports, dead_code)]
mod tests {
    use super::*;
    use crate::types::{NetHeader, NnueNetworkBuilder};
    use attic_state::{Move, PieceKind, format_usi_move, parse_sfen, parse_usi_move};

    pub(super) const STARTPOS: &str =
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    #[cfg(feature = "sfnn")]
    pub(super) const HALF: usize = HIDDEN_SIZE / 2;

    // Mirrored from the scalar kernel, so that these tests can transcribe the
    // reference formula independently.
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub(super) const EWM_CLAMP: i32 = 127 * 2;
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub(super) const EWM_SHIFT: i32 = 9;

    #[test]
    fn new_is_zeroed_and_cache_line_aligned() {
        let acc = Accumulator::new();
        for color in [Color::Black, Color::White] {
            let half = acc.perspective(color);
            assert_eq!(half.len(), HIDDEN_SIZE);
            assert!(half.iter().all(|&x| x == 0));
            assert_eq!(
                half.as_ptr() as usize % 64,
                0,
                "{color:?} half is not 64-byte aligned"
            );
        }
    }

    #[test]
    fn refresh_perspective_sums_bias_and_active_columns() {
        // With `biases[i] = i` and `weights[c][i] = c*100 + i`, active indices
        // `{2, 5}` give `out[i] = i + (200 + i) + (500 + i)`.
        const N_FEATURES: usize = 8;
        let biases: Vec<i16> = (0..HIDDEN_SIZE as i16).collect();
        let mut weights = vec![0i16; N_FEATURES * HIDDEN_SIZE];
        for c in 0..N_FEATURES {
            for i in 0..HIDDEN_SIZE {
                weights[c * HIDDEN_SIZE + i] = (c as i16) * 100 + i as i16;
            }
        }

        let mut out = vec![0i16; HIDDEN_SIZE];
        refresh_perspective(&mut out, &biases, &weights, &[2, 5]);

        assert_eq!(out[0], 700);
        assert_eq!(out[1], 703);
        assert_eq!(out[10], 730);
        assert_eq!(out[HIDDEN_SIZE - 1], 700 + 3 * (HIDDEN_SIZE as i16 - 1));
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, 700 + 3 * i as i16, "lane {i}");
        }
    }

    #[test]
    fn refresh_perspective_with_no_active_features_is_the_bias_vector() {
        let biases: Vec<i16> = (0..HIDDEN_SIZE).map(|i| (i as i16) % 17 - 8).collect();
        let weights = vec![123i16; 4 * HIDDEN_SIZE];
        let mut out = vec![0i16; HIDDEN_SIZE];
        refresh_perspective(&mut out, &biases, &weights, &[]);
        assert_eq!(out, biases);
    }

    #[test]
    fn add_features_uses_wrapping_i16_arithmetic() {
        let mut out = vec![i16::MAX; HIDDEN_SIZE];
        let weights = vec![1i16; HIDDEN_SIZE];
        transformer_kernel::add_features(&mut out, &weights, &[0]);
        assert!(out.iter().all(|&x| x == i16::MIN));
    }

    /// A full-size network with patterned biases and a deterministic pattern in
    /// only the columns `pos` references, so that the untouched calloc pages of
    /// the ~215 MiB weight block are never faulted in.
    pub(super) fn synthetic_net_for(pos: &Position) -> NnueNetwork {
        synthetic_net_covering(std::slice::from_ref(pos))
    }

    /// [`synthetic_net_for`] over several positions. An incremental-update test
    /// must pass both the pre- and post-move ones, or the add side of its diff
    /// lands on zero pages and is a trivial no-op. The pattern depends only on
    /// `(idx, lane)`, so overlapping fills are idempotent.
    pub(super) fn synthetic_net_covering(positions: &[Position]) -> NnueNetwork {
        synthetic_net_covering_salted(positions, 0)
    }

    /// [`synthetic_net_covering`] with every bias and weight shifted by `salt`,
    /// so that two nets over the same positions hold different parameters.
    pub(super) fn synthetic_net_covering_salted(positions: &[Position], salt: i16) -> NnueNetwork {
        let header = NetHeader {
            version: 0,
            hash: 0,
            arch_id: "synthetic".to_string(),
        };
        // The FC arrays stay zero; only the FT ones are filled.
        let mut builder = NnueNetworkBuilder::new(header, [0u8; 32]);
        for (i, slot) in builder.ft_biases_mut().iter_mut().enumerate() {
            *slot = ((i as i16) % 17 - 8).wrapping_add(salt);
        }
        {
            let ft_weights = builder.ft_weights_mut();
            for pos in positions {
                for color in [Color::Black, Color::White] {
                    for idx in active_features(pos, color) {
                        let base = idx as usize * HIDDEN_SIZE;
                        for (i, slot) in ft_weights[base..base + HIDDEN_SIZE].iter_mut().enumerate()
                        {
                            *slot = (((idx as i32).wrapping_mul(31).wrapping_add(i as i32 * 7) % 23
                                - 11) as i16)
                                .wrapping_add(salt);
                        }
                    }
                }
            }
        }
        builder.build()
    }

    /// Biases plus every active column, wrapping — sharing no code with
    /// `refresh`.
    pub(super) fn expected_half(net: &NnueNetwork, pos: &Position, color: Color) -> Vec<i16> {
        let mut acc: Vec<i16> = net.ft_biases.to_vec();
        for idx in active_features(pos, color) {
            let base = idx as usize * HIDDEN_SIZE;
            let col = &net.ft_weights[base..base + HIDDEN_SIZE];
            for (a, &w) in acc.iter_mut().zip(col.iter()) {
                *a = a.wrapping_add(w);
            }
        }
        acc
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn refresh_matches_independent_recomputation() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut acc = Accumulator::new();
        acc.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(
                acc.perspective(color),
                expected_half(&net, &pos, color).as_slice(),
                "{color:?} perspective mismatch",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn refresh_is_deterministic() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut a = Accumulator::new();
        let mut b = Accumulator::new();
        a.refresh(&net, &pos);
        b.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(a.perspective(color), b.perspective(color));
        }
    }

    /// Apply `mv` incrementally and assert both halves are bit-identical to a
    /// from-scratch refresh of the post-move position, and that `pos` is
    /// unchanged by the call.
    pub(super) fn assert_incremental_matches_refresh(sfen: &str, usi: &str) {
        let mut pos = parse_sfen(sfen).unwrap();
        let mv: Move = parse_usi_move(usi, &pos).unwrap();

        let mut after_pos = pos.clone();
        after_pos.do_move(mv);
        let net = synthetic_net_covering(&[pos.clone(), after_pos]);

        let mut prev = Accumulator::new();
        prev.refresh(&net, &pos);

        let pos_snapshot = pos.clone();
        let next = prev.update_after_move(&net, &mut pos, mv);
        assert_eq!(pos, pos_snapshot, "update_after_move mutated the position");

        let undo = pos.do_move(mv);
        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);
        pos.undo_move(mv, undo);

        for color in [Color::Black, Color::White] {
            assert_eq!(
                next.perspective(color),
                expected.perspective(color),
                "{color:?}: incremental update != refresh for `{usi}` from `{sfen}`",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_quiet_move_matches_refresh() {
        assert_incremental_matches_refresh(STARTPOS, "7g7f");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_capture_matches_refresh() {
        assert_incremental_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_drop_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_promotion_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_black_king_move_matches_refresh() {
        // Black's own king moves, so Black refreshes and White stays
        // incremental.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_white_king_move_matches_refresh() {
        // The mirror, with White to move.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_move_sequence_stays_bit_exact() {
        const LINE: [&str; 5] = ["7g7f", "3c3d", "8h2b+", "3a2b", "5i5h"];

        // A first pass collects every position the line visits, so that the
        // synthetic net covers all the feature columns the deltas touch.
        let mut walk = parse_sfen(STARTPOS).unwrap();
        let mut visited = vec![walk.clone()];
        for usi in LINE {
            let mv = parse_usi_move(usi, &walk).unwrap();
            walk.do_move(mv);
            visited.push(walk.clone());
        }
        let net = synthetic_net_covering(&visited);

        let mut pos = parse_sfen(STARTPOS).unwrap();
        let mut base = Accumulator::new();
        base.refresh(&net, &pos);

        let mut stack: Vec<Accumulator> = vec![base];
        for usi in LINE {
            let mv = parse_usi_move(usi, &pos).unwrap();
            let next = stack.last().unwrap().update_after_move(&net, &mut pos, mv);
            stack.push(next);
            pos.do_move(mv);

            let mut expected = Accumulator::new();
            expected.refresh(&net, &pos);
            for color in [Color::Black, Color::White] {
                assert_eq!(
                    stack.last().unwrap().perspective(color),
                    expected.perspective(color),
                    "{color:?}: drift after `{usi}`",
                );
            }
        }
    }

    use crate::features::MoveDelta;

    /// Drive [`Accumulator::derive_into`] as the search does — snapshot the
    /// delta pre-move, apply the move, derive the child from the parent — and
    /// assert bit-identity with both a from-scratch refresh and the scan-based
    /// oracle.
    pub(super) fn assert_derive_matches_refresh(sfen: &str, usi: &str) {
        let mut pos = parse_sfen(sfen).unwrap();
        let mv: Move = parse_usi_move(usi, &pos).unwrap();

        let mut after_pos = pos.clone();
        after_pos.do_move(mv);
        let net = synthetic_net_covering(&[pos.clone(), after_pos]);

        let mut parent = Accumulator::new();
        parent.refresh(&net, &pos);

        let oracle = parent.update_after_move(&net, &mut pos, mv);

        let delta = MoveDelta::from_move(&pos, mv);
        let undo = pos.do_move(mv);
        let mut child = Accumulator::new();
        Accumulator::derive_into(&parent, &mut child, &net, &pos, &delta);

        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);
        pos.undo_move(mv, undo);

        // `derive_into` writes only `dst`, so a search "pop" that discards the
        // child trivially restores the parent.
        for color in [Color::Black, Color::White] {
            assert_eq!(
                child.perspective(color),
                expected.perspective(color),
                "{color:?}: derive_into != refresh for `{usi}` from `{sfen}`",
            );
            assert_eq!(
                child.perspective(color),
                oracle.perspective(color),
                "{color:?}: derive_into != update_after_move for `{usi}` from `{sfen}`",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_quiet_move_matches_refresh() {
        assert_derive_matches_refresh(STARTPOS, "7g7f");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_capture_matches_refresh() {
        assert_derive_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_drop_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_promotion_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_capture_promotion_matches_refresh() {
        // A capture-promotion: the two-add / two-sub shape, with a promoted
        // board plane.
        assert_derive_matches_refresh("4k4/2r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_capturing_a_promoted_piece_matches_refresh() {
        // A captured dragon must revert to a bare rook in the capturer's hand,
        // its base kind rather than the promoted plane.
        assert_derive_matches_refresh("4k4/2+r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_black_king_move_matches_refresh() {
        // Black's own king moves -> Black refreshes, White stays incremental.
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_white_king_move_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_after_king_capture_matches_refresh() {
        // For the incrementally updated side, the mover is a king — the shared
        // king plane — and a capture happens at once.
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/4r4/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn null_move_leaves_the_accumulator_unchanged() {
        // A null move changes no pieces and no king squares, so the search's
        // "reuse the parent accumulator" is exact.
        let mut pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut acc = Accumulator::new();
        acc.refresh(&net, &pos);

        pos.do_null_move();
        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(
                acc.perspective(color),
                expected.perspective(color),
                "{color:?}: null move changed the accumulator",
            );
        }
    }

    /// A pure function of the ply and position, so that both passes below agree.
    /// It rotates a preference for promotions and captures, so that the line is
    /// guaranteed to exercise them.
    pub(super) fn choose(ply: usize, pos: &Position, moves: &[Move]) -> Move {
        let idx = ((ply as u64).wrapping_mul(2_654_435_761) >> 13) as usize % moves.len();
        match ply % 4 {
            0 => moves.iter().copied().find(|m| m.is_promote()),
            1 => moves
                .iter()
                .copied()
                .find(|m| !m.is_drop() && pos.board().get(m.to_sq()).is_some()),
            _ => None,
        }
        .unwrap_or(moves[idx])
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn derive_into_stays_bit_exact_over_a_long_playout() {
        const PLIES: usize = 48;

        // A first pass replays the line to collect every visited position, so
        // that the synthetic net seeds all the feature columns the deltas touch.
        let mut walk = parse_sfen(STARTPOS).unwrap();
        let mut visited = vec![walk.clone()];
        let mut line: Vec<Move> = Vec::new();
        for ply in 0..PLIES {
            let mut moves: Vec<Move> = Vec::new();
            walk.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            let mv = choose(ply, &walk, &moves);
            line.push(mv);
            walk.do_move(mv);
            visited.push(walk.clone());
        }
        assert!(line.len() >= 30, "playout too short: {}", line.len());
        let net = synthetic_net_covering(&visited);

        let mut pos = parse_sfen(STARTPOS).unwrap();
        let mut base = Accumulator::new();
        base.refresh(&net, &pos);
        let mut stack: Vec<Accumulator> = vec![base];

        let mut saw_capture = false;
        let mut saw_promotion = false;
        let mut saw_drop = false;
        let mut saw_king_move = false;

        for (i, &mv) in line.iter().enumerate() {
            saw_capture |= !mv.is_drop() && pos.board().get(mv.to_sq()).is_some();
            saw_promotion |= mv.is_promote();
            saw_drop |= mv.is_drop();
            saw_king_move |= !mv.is_drop() && mv.moved_piece_after().kind == PieceKind::King;

            let delta = MoveDelta::from_move(&pos, mv);
            pos.do_move(mv);
            let mut child = Accumulator::new();
            Accumulator::derive_into(stack.last().unwrap(), &mut child, &net, &pos, &delta);

            let mut expected = Accumulator::new();
            expected.refresh(&net, &pos);
            for color in [Color::Black, Color::White] {
                assert_eq!(
                    child.perspective(color),
                    expected.perspective(color),
                    "{color:?}: drift at ply {i} after `{}`",
                    format_usi_move(mv),
                );
            }
            stack.push(child);
        }

        assert!(saw_capture, "playout exercised no capture");
        assert!(saw_promotion, "playout exercised no promotion");
        assert!(saw_drop, "playout exercised no drop");
        assert!(saw_king_move, "playout exercised no king move");
    }

    // Bit-identity against a from-scratch rebuild in every cache state: cold
    // entry, warm entry on the same position, warm entry carried over from a
    // *different* position sharing the king square, and across a network change.

    use crate::finny::FinnyCache;

    /// Rebuild `color`'s half through `cache`, assert it equals the independent
    /// recomputation, then re-check the cache's own invariant.
    pub(super) fn assert_cached_refresh_matches(
        cache: &mut FinnyCache,
        net: &NnueNetwork,
        pos: &Position,
        color: Color,
        what: &str,
    ) {
        let mut dst = vec![0i16; HIDDEN_SIZE];
        cache.refresh_into(net, pos, color, &mut dst);
        assert_eq!(
            dst,
            expected_half(net, pos, color),
            "{color:?}: cached rebuild != from-scratch refresh ({what})",
        );
        cache.assert_invariant(net);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn cached_refresh_matches_a_cold_entry_then_a_warm_one() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut cache = FinnyCache::new();

        for color in [Color::Black, Color::White] {
            let king = pos.king_square(color).unwrap();
            assert!(!cache.is_warm(color, king), "entry warm before any rebuild");
            assert_cached_refresh_matches(&mut cache, &net, &pos, color, "cold entry");
            assert!(cache.is_warm(color, king), "entry not warmed by a rebuild");
            // On a second pass the diff is empty, and the cached half must still
            // be exactly right.
            assert_cached_refresh_matches(
                &mut cache,
                &net,
                &pos,
                color,
                "warm entry, same position",
            );
        }
    }
}

#[cfg(test)]
#[path = "transformer_cache_tests.rs"]
mod transformer_cache_tests;
