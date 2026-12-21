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
#[cfg(feature = "sfnn")]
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
    /// Whether [`Self::threats`] are the lists of the position the accumulator was last
    /// built for: set by a refresh, an eager derive and [`Self::sync_threats`], cleared by
    /// [`Self::derive_incremental`], which leaves the source's lists in place. A sync of a
    /// current accumulator then has nothing to scan.
    #[cfg(feature = "sfnn_threat")]
    threats_current: bool,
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
            #[cfg(feature = "sfnn_threat")]
            threats_current: false,
        }
    }

    /// The threat rows `color`'s half was built from. After [`Self::derive_incremental`]
    /// these are still the source's rows, not the position's, until
    /// [`Self::sync_threats`] brings them up to date.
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
        #[cfg(feature = "sfnn_threat")]
        {
            self.threats_current = true;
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
        #[cfg(feature = "sfnn_threat")]
        {
            next.threats_current = true;
        }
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
        #[cfg(feature = "sfnn_threat")]
        {
            dst.threats_current = true;
        }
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
        #[cfg(feature = "sfnn_threat")]
        {
            dst.threats_current = true;
        }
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
            let i = color.index();
            let pd = delta
                .half(color)
                .expect("derive_incremental requires incremental halves");
            transformer_kernel::derive_features(
                &mut dst.perspectives[i],
                &src.perspectives[i],
                &net.ft_weights,
                pd.added(),
                pd.removed(),
            );
        }
    }

    /// The threat shape's lazy derive: the HalfKA part of both halves from `delta`, and the
    /// threat part carried over unchanged from `src`, list and all.
    ///
    /// `dst` is then not current for its position: its threat rows are still `src`'s. What
    /// holds is that each half is the HalfKA sum of the position plus the rows of the list it
    /// keeps, which is all [`Self::sync_threats`] and the derives need, since they diff
    /// against the kept list whichever position it came from. Wrapping `i16` addition makes
    /// the order in which rows come and go irrelevant, so the halves end up bit-identical to
    /// the eager update once synced.
    #[cfg(feature = "sfnn_threat")]
    #[inline]
    pub fn derive_incremental(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        delta: &MoveDelta,
    ) {
        for color in [Color::Black, Color::White] {
            let i = color.index();
            let pd = delta
                .half(color)
                .expect("derive_incremental requires incremental halves");
            transformer_kernel::derive_features(
                &mut dst.perspectives[i],
                &src.perspectives[i],
                &net.ft_weights,
                pd.added(),
                pd.removed(),
            );
            dst.threats[i].copy_live_from(&src.threats[i]);
        }
        dst.threats_current = false;
    }

    /// Bring the threat part of both halves to the rows of `pos`: diff the kept lists
    /// against `pos`'s and apply what changed. After it the accumulator is exactly
    /// [`Self::refresh`] on `pos`, provided `pos` is the position the accumulator was last
    /// built for, by a refresh, an eager derive or a [`Self::derive_incremental`] chain (or
    /// that position with the turn passed, which has the same lists).
    ///
    /// Free on an accumulator whose lists are already that position's: nothing is
    /// enumerated unless a [`Self::derive_incremental`] has left an older list in place.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    #[cfg(feature = "sfnn_threat")]
    pub fn sync_threats(&mut self, net: &NnueNetwork, pos: &Position) {
        if self.threats_current {
            debug_assert!(
                build_lists(pos) == self.threats,
                "the kept lists are not pos's"
            );
            return;
        }
        self.threats_current = true;
        let lists = build_lists(pos);
        let mut diff = ThreatDiff::new();
        for ((half, kept), list) in self
            .perspectives
            .iter_mut()
            .zip(&mut self.threats)
            .zip(&lists)
        {
            diff.between(kept, list);
            if diff.removed().is_empty() && diff.added().is_empty() {
                continue;
            }
            transformer_kernel::apply_threat_rows(
                half,
                &net.threat_weights,
                diff.removed(),
                diff.added(),
            );
            kept.copy_live_from(list);
        }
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
        let halves = [
            &self.perspectives[stm.index()],
            &self.perspectives[stm.flip().index()],
        ];
        let (chunks, _) = out.as_chunks_mut::<HIDDEN_SIZE>();
        for (half, chunk) in halves.iter().zip(chunks) {
            for (slot, &sum) in chunk.iter_mut().zip(half.iter()) {
                *slot = sum.clamp(0, 127) as u8;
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
            transformer_kernel::sub_features(out, weights, removed);
            transformer_kernel::add_features(out, weights, added);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{NetHeader, NnueNetworkBuilder};
    use attic_state::{Move, PieceKind, format_usi_move, parse_sfen, parse_usi_move};

    const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    #[cfg(feature = "sfnn")]
    const HALF: usize = HIDDEN_SIZE / 2;

    // Mirrored from the scalar kernel, so that these tests can transcribe the
    // reference formula independently.
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    const EWM_CLAMP: i32 = 127 * 2;
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    const EWM_SHIFT: i32 = 9;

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
    fn synthetic_net_for(pos: &Position) -> NnueNetwork {
        synthetic_net_covering(std::slice::from_ref(pos))
    }

    /// [`synthetic_net_for`] over several positions. An incremental-update test
    /// must pass both the pre- and post-move ones, or the add side of its diff
    /// lands on zero pages and is a trivial no-op. The pattern depends only on
    /// `(idx, lane)`, so overlapping fills are idempotent.
    fn synthetic_net_covering(positions: &[Position]) -> NnueNetwork {
        synthetic_net_covering_salted(positions, 0)
    }

    /// [`synthetic_net_covering`] with every bias and weight shifted by `salt`,
    /// so that two nets over the same positions hold different parameters.
    fn synthetic_net_covering_salted(positions: &[Position], salt: i16) -> NnueNetwork {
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
    fn expected_half(net: &NnueNetwork, pos: &Position, color: Color) -> Vec<i16> {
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
    fn refresh_matches_independent_recomputation() {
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
    fn refresh_is_deterministic() {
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
    fn assert_incremental_matches_refresh(sfen: &str, usi: &str) {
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
    fn update_after_quiet_move_matches_refresh() {
        assert_incremental_matches_refresh(STARTPOS, "7g7f");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_capture_matches_refresh() {
        assert_incremental_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_drop_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_promotion_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_black_king_move_matches_refresh() {
        // Black's own king moves, so Black refreshes and White stays
        // incremental.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_white_king_move_matches_refresh() {
        // The mirror, with White to move.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn update_after_move_sequence_stays_bit_exact() {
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
    fn assert_derive_matches_refresh(sfen: &str, usi: &str) {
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
    fn derive_after_quiet_move_matches_refresh() {
        assert_derive_matches_refresh(STARTPOS, "7g7f");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_capture_matches_refresh() {
        assert_derive_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_drop_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_promotion_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_capture_promotion_matches_refresh() {
        // A capture-promotion: the two-add / two-sub shape, with a promoted
        // board plane.
        assert_derive_matches_refresh("4k4/2r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_capturing_a_promoted_piece_matches_refresh() {
        // A captured dragon must revert to a bare rook in the capturer's hand,
        // its base kind rather than the promoted plane.
        assert_derive_matches_refresh("4k4/2+r6/9/9/9/9/9/1B7/4K4 b - 1", "8h7b+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_black_king_move_matches_refresh() {
        // Black's own king moves -> Black refreshes, White stays incremental.
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_white_king_move_matches_refresh() {
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_after_king_capture_matches_refresh() {
        // For the incrementally updated side, the mover is a king — the shared
        // king plane — and a capture happens at once.
        assert_derive_matches_refresh("4k4/9/9/9/9/9/9/4r4/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn null_move_leaves_the_accumulator_unchanged() {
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
    fn choose(ply: usize, pos: &Position, moves: &[Move]) -> Move {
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
    fn derive_into_stays_bit_exact_over_a_long_playout() {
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
    fn assert_cached_refresh_matches(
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
    fn cached_refresh_matches_a_cold_entry_then_a_warm_one() {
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

    #[test]
    #[cfg_attr(miri, ignore)]
    fn cached_refresh_absorbs_a_stale_entry_from_a_different_position() {
        // The same king square in both positions but wildly different piece
        // sets, so the second rebuild hits a warm entry belonging to the first.
        let a = parse_sfen(STARTPOS).unwrap();
        let b = parse_sfen("4k4/9/2+R6/9/9/1n2s4/9/9/4K4 b GPl2p 1").unwrap();
        assert_eq!(a.king_square(Color::Black), b.king_square(Color::Black));

        let net = synthetic_net_covering(&[a.clone(), b.clone()]);
        let mut cache = FinnyCache::new();

        assert_cached_refresh_matches(&mut cache, &net, &a, Color::Black, "cold entry");
        assert_cached_refresh_matches(
            &mut cache,
            &net,
            &b,
            Color::Black,
            "stale entry, same bucket",
        );
        assert_cached_refresh_matches(&mut cache, &net, &a, Color::Black, "stale entry, reversed");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn cached_refresh_invalidates_on_a_network_change() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net_a = synthetic_net_covering_salted(std::slice::from_ref(&pos), 0);
        let net_b = synthetic_net_covering_salted(std::slice::from_ref(&pos), 5);
        assert_ne!(
            net_a.ft_biases.to_vec(),
            net_b.ft_biases.to_vec(),
            "the two synthetic nets must actually differ",
        );

        let mut cache = FinnyCache::new();
        assert_cached_refresh_matches(&mut cache, &net_a, &pos, Color::Black, "net A, cold");

        // Rebuilding the same position against a different network must reset
        // the cache; reusing the entry would return the first net's half.
        assert_cached_refresh_matches(&mut cache, &net_b, &pos, Color::Black, "net B after net A");
        assert!(
            !cache.is_warm(Color::White, pos.king_square(Color::White).unwrap()),
            "the reset must clear every entry, not just the one rebuilt",
        );
        // And back again, which must reset a second time.
        assert_cached_refresh_matches(&mut cache, &net_a, &pos, Color::Black, "net A after net B");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_into_cached_matches_derive_into_on_a_king_move() {
        // On a move that rebuilds, the cached entry point must agree with both
        // the uncached one and a from-scratch refresh.
        let mut pos = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
        let mv = parse_usi_move("5i5h", &pos).unwrap();
        let mut after_pos = pos.clone();
        after_pos.do_move(mv);
        let net = synthetic_net_covering(&[pos.clone(), after_pos]);

        let mut parent = Accumulator::new();
        parent.refresh(&net, &pos);

        let delta = MoveDelta::from_move(&pos, mv);
        // Only where the index embeds the own king; a KP king move is a delta.
        assert_eq!(
            delta.half(Color::Black).is_none(),
            !cfg!(any(
                feature = "nnue_kp",
                feature = "sym_kp",
                feature = "sfnn_ka2"
            )),
            "this fixture must exercise the rebuild arm",
        );
        pos.do_move(mv);

        let mut uncached = Accumulator::new();
        Accumulator::derive_into(&parent, &mut uncached, &net, &pos, &delta);

        let mut cache = FinnyCache::new();
        let mut cached = Accumulator::new();
        Accumulator::derive_into_cached(&parent, &mut cached, &net, &pos, &delta, &mut cache);

        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);

        for color in [Color::Black, Color::White] {
            assert_eq!(
                cached.perspective(color),
                expected.perspective(color),
                "{color:?}: derive_into_cached != refresh",
            );
            assert_eq!(
                cached.perspective(color),
                uncached.perspective(color),
                "{color:?}: derive_into_cached != derive_into",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn derive_into_cached_stays_bit_exact_over_a_long_playout() {
        // The playout test re-run through one persistent cache, so that real
        // king moves and real warm-entry hits occur along the way.
        const PLIES: usize = 48;

        let mut walk = parse_sfen(STARTPOS).unwrap();
        let mut visited = vec![walk.clone()];
        let mut line: Vec<Move> = Vec::new();
        for ply in 0..PLIES {
            let mut moves: Vec<Move> = Vec::new();
            walk.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            // The derive loop below visits sibling king-move successors, so
            // their feature columns must be seeded too.
            for &m in moves
                .iter()
                .filter(|m| !m.is_drop() && m.moved_piece_after().kind == PieceKind::King)
            {
                let mut side = walk.clone();
                side.do_move(m);
                visited.push(side);
            }
            let mv = choose(ply, &walk, &moves);
            line.push(mv);
            walk.do_move(mv);
            visited.push(walk.clone());
        }
        assert!(line.len() >= 30, "playout too short: {}", line.len());
        let net = synthetic_net_covering(&visited);

        let mut cache = FinnyCache::new();
        let mut king_moves = 0usize;
        let mut warm_hits = 0usize;

        // A single linear playout rarely revisits a king square, but a real
        // search does constantly. The sibling loop below models trying several
        // king moves at one node, the repeated pass re-searching one from many.
        for pass in 0..2 {
            let mut pos = parse_sfen(STARTPOS).unwrap();
            let mut base = Accumulator::new();
            base.refresh(&net, &pos);
            let mut stack: Vec<Accumulator> = vec![base];

            for (i, &mv) in line.iter().enumerate() {
                let mut siblings: Vec<Move> = Vec::new();
                pos.generate_legal_all(&mut siblings);
                siblings.retain(|m| {
                    *m != mv && !m.is_drop() && m.moved_piece_after().kind == PieceKind::King
                });
                for &sib in siblings.iter().chain(std::iter::once(&mv)) {
                    let delta = MoveDelta::from_move(&pos, sib);
                    let undo = pos.do_move(sib);

                    // Classified before the rebuild: an arm whose entry is
                    // already initialised is exactly a warm hit.
                    for color in [Color::Black, Color::White] {
                        if delta.half(color).is_none() {
                            king_moves += 1;
                            if cache.is_warm(color, pos.king_square(color).unwrap()) {
                                warm_hits += 1;
                            }
                        }
                    }

                    let mut child = Accumulator::new();
                    Accumulator::derive_into_cached(
                        stack.last().unwrap(),
                        &mut child,
                        &net,
                        &pos,
                        &delta,
                        &mut cache,
                    );

                    let mut expected = Accumulator::new();
                    expected.refresh(&net, &pos);
                    for color in [Color::Black, Color::White] {
                        assert_eq!(
                            child.perspective(color),
                            expected.perspective(color),
                            "{color:?}: drift on pass {pass} at ply {i} after `{}`",
                            format_usi_move(sib),
                        );
                    }
                    cache.assert_invariant(&net);

                    pos.undo_move(sib, undo);
                    if sib == mv {
                        pos.do_move(mv);
                        stack.push(child);
                    }
                }
            }
        }

        if cfg!(any(
            feature = "nnue_kp",
            feature = "sym_kp",
            feature = "sfnn_ka2"
        )) {
            // A KP index embeds no king: its king moves are plain deltas (the
            // drift check above still covered them) and never reach the cache.
            assert_eq!(king_moves, 0, "a KP king move must be a delta");
        } else {
            assert!(king_moves > 0, "playout exercised no king move");
            assert!(warm_hits > 0, "playout never hit a warm cache entry");
        }
    }

    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    #[test]
    fn output_transform_lays_out_stm_then_other() {
        let mut acc = Accumulator::new();
        acc.perspectives[Color::Black.index()][0] = 200;
        acc.perspectives[Color::Black.index()][HALF] = 100;
        acc.perspectives[Color::White.index()][0] = 250;
        acc.perspectives[Color::White.index()][HALF] = 50;

        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::Black, &mut out);
        assert_eq!(out[0], 39);
        assert_eq!(out[HALF], 24);
        assert!(out[1..HALF].iter().all(|&x| x == 0));
        assert!(out[HALF + 1..].iter().all(|&x| x == 0));

        let mut out_w = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::White, &mut out_w);
        assert_eq!(out_w[0], 24);
        assert_eq!(out_w[HALF], 39);
    }

    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    #[test]
    fn output_transform_clamps_min_zero_and_max() {
        let mut acc = Accumulator::new();
        let black = &mut acc.perspectives[Color::Black.index()];
        black[0] = -1_000;
        black[HALF] = 200;
        black[1] = 254;
        black[HALF + 1] = 0;
        black[2] = 30_000;
        black[HALF + 2] = 30_000;
        black[3] = EWM_CLAMP as i16;
        black[HALF + 3] = EWM_CLAMP as i16;
        black[4] = 100;
        black[HALF + 4] = 50;

        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::Black, &mut out);
        assert_eq!(out[0], 0, "negative clamps to zero");
        assert_eq!(out[1], 0, "zero factor yields zero");
        assert_eq!(out[2], 126, "saturated pair");
        assert_eq!(out[3], 126, "exact ceiling pair");
        assert_eq!(out[4], 9, "mid-range pair");
    }

    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    #[test]
    fn output_transform_full_row_matches_scalar_formula() {
        // Cross-checked against a direct transcription of the reference formula.
        let mut acc = Accumulator::new();
        for color in [Color::Black, Color::White] {
            let half = &mut acc.perspectives[color.index()];
            for i in 0..HIDDEN_SIZE {
                half[i] = ((i as i32 * 5 + color.index() as i32 * 3) % 400 - 50) as i16;
            }
        }

        for stm in [Color::Black, Color::White] {
            let mut out = [0u8; FT_OUTPUT_DIMS];
            acc.output_transform(stm, &mut out);

            let order = [stm, stm.flip()];
            for (p, persp) in order.iter().enumerate() {
                let half = acc.perspective(*persp);
                for j in 0..HALF {
                    let s0 = (half[j] as i32).clamp(0, EWM_CLAMP);
                    let s1 = (half[j + HALF] as i32).clamp(0, EWM_CLAMP);
                    let expected = ((s0 * s1) >> EWM_SHIFT) as u8;
                    assert_eq!(out[p * HALF + j], expected, "stm {stm:?} half {p} lane {j}");
                }
            }
        }
    }

    /// The lazy path the search takes for the threat shape: a chain of
    /// [`Accumulator::derive_incremental`] steps (HalfKA only, the threat list carried over),
    /// eager derives taken from such a stale slot, and [`Accumulator::sync_threats`] at
    /// random plies, each synced slot held against a refresh, along random games on a
    /// full-size network with pseudo-random weights.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn lazy_threat_derives_synced_equal_a_refresh() {
        use crate::finny::FinnyCache;
        use crate::types::NetDims;

        let header = NetHeader {
            version: 0,
            hash: 0,
            arch_id: "synthetic".to_string(),
        };
        let mut b = NnueNetworkBuilder::with_dims(header, [0u8; 32], &NetDims::SIRIUS_THREAT1024);
        for (i, w) in b.ft_biases_mut().iter_mut().enumerate() {
            *w = (i as i16 % 97) - 48;
        }
        for (i, w) in b.ft_weights_mut().iter_mut().enumerate() {
            *w = ((i as u32).wrapping_mul(2_654_435_761) >> 21) as i16 - 1024;
        }
        for (i, w) in b.threat_weights_mut().iter_mut().enumerate() {
            *w = ((i as u32).wrapping_mul(2_246_822_519) >> 24) as u8 as i8;
        }
        let net = b.build();

        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut cache = FinnyCache::new();
        let (mut lazy, mut eager_from_stale, mut synced) = (0, 0, 0);
        for start in [
            STARTPOS,
            "l3k3l/9/p3p3p/9/9/9/P3P3P/9/L3K3L b R2B3G4S4N 1",
            "4k4/9/4r4/9/9/9/4B4/9/4K4 b RG2gs2n3p 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
        ] {
            for _ in 0..6 {
                let mut pos = parse_sfen(start).unwrap();
                let mut acc = Accumulator::new();
                acc.refresh(&net, &pos);
                let mut stale = false;
                for _ in 0..80 {
                    let mut moves = Vec::new();
                    pos.generate_legal_all(&mut moves);
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[(next() % moves.len() as u64) as usize];
                    let delta = MoveDelta::from_move(&pos, mv);
                    let _ = pos.do_move(mv);
                    let mut child = Accumulator::new();
                    if delta.is_both_incremental() && next() % 3 != 0 {
                        Accumulator::derive_incremental(&acc, &mut child, &net, &delta);
                        lazy += 1;
                        stale = true;
                    } else {
                        Accumulator::derive_into_cached(
                            &acc, &mut child, &net, &pos, &delta, &mut cache,
                        );
                        eager_from_stale += usize::from(stale);
                        stale = false;
                    }
                    if next() % 2 == 0 {
                        child.sync_threats(&net, &pos);
                        stale = false;
                        synced += 1;
                        let mut want = Accumulator::new();
                        want.refresh(&net, &pos);
                        for color in [Color::Black, Color::White] {
                            assert_eq!(child.perspective(color), want.perspective(color));
                            assert_eq!(child.threat_list(color), want.threat_list(color));
                        }
                    }
                    acc = child;
                }
            }
        }
        eprintln!(
            "lazy {lazy}, eager from a stale slot {eager_from_stale}, synced {synced}, threat rows {}",
            net.threat_weights.len() / HIDDEN_SIZE
        );
        assert!(
            lazy > 100 && eager_from_stale > 10 && synced > 100,
            "{lazy} {eager_from_stale} {synced}"
        );
    }

    /// The threat shape's transform, laid out like the others but at the file's scale:
    /// `(clamp(a, 0, 127) * clamp(b, 0, 127)) >> 7`.
    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn threat_output_transform_lays_out_stm_then_other() {
        let mut acc = Accumulator::new();
        acc.perspectives[Color::Black.index()][0] = 100;
        acc.perspectives[Color::Black.index()][HALF] = 50;
        acc.perspectives[Color::White.index()][0] = 125;
        acc.perspectives[Color::White.index()][HALF] = 25;

        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::Black, &mut out);
        assert_eq!(out[0], 39); // 100 * 50 >> 7
        assert_eq!(out[HALF], 24); // 125 * 25 >> 7
        assert!(out[1..HALF].iter().all(|&x| x == 0));
        assert!(out[HALF + 1..].iter().all(|&x| x == 0));

        let mut out_w = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::White, &mut out_w);
        assert_eq!(out_w[0], 24);
        assert_eq!(out_w[HALF], 39);
    }

    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn threat_output_transform_clamps_at_127_not_254() {
        let mut acc = Accumulator::new();
        let black = &mut acc.perspectives[Color::Black.index()];
        black[0] = -1_000;
        black[HALF] = 100;
        black[1] = 127;
        black[HALF + 1] = 0;
        black[2] = 30_000;
        black[HALF + 2] = 30_000;
        black[3] = 127;
        black[HALF + 3] = 127;
        black[4] = 200; // above 127: clamps to 127, unlike the doubled shapes' 254
        black[HALF + 4] = 64;

        let mut out = [0u8; FT_OUTPUT_DIMS];
        acc.output_transform(Color::Black, &mut out);
        assert_eq!(out[0], 0, "negative clamps to zero");
        assert_eq!(out[1], 0, "zero factor yields zero");
        assert_eq!(out[2], 126, "saturated pair");
        assert_eq!(out[3], 126, "exact ceiling pair");
        assert_eq!(out[4], 63, "127 * 64 >> 7");
    }

    #[cfg(feature = "sfnn_threat")]
    #[test]
    fn threat_output_transform_full_row_matches_the_formula() {
        let mut acc = Accumulator::new();
        for color in [Color::Black, Color::White] {
            let half = &mut acc.perspectives[color.index()];
            for i in 0..HIDDEN_SIZE {
                half[i] = ((i as i32 * 5 + color.index() as i32 * 3) % 400 - 50) as i16;
            }
        }
        for stm in [Color::Black, Color::White] {
            let mut out = [0u8; FT_OUTPUT_DIMS];
            acc.output_transform(stm, &mut out);
            let order = [stm, stm.flip()];
            for (p, persp) in order.iter().enumerate() {
                let half = acc.perspective(*persp);
                for j in 0..HALF {
                    let a = (half[j] as i32).clamp(0, 127);
                    let b = (half[j + HALF] as i32).clamp(0, 127);
                    assert_eq!(
                        out[p * HALF + j] as i32,
                        (a * b) >> 7,
                        "stm {stm:?} half {p} lane {j}"
                    );
                }
            }
        }
    }
}
