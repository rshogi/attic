//! The accumulator's writers in every shape but HalfKPE9 (see `halfkpe9`): a half follows a
//! move by the move's own delta, and is rebuilt when its own king moved.

use attic_state::{Color, Move, Position};

use super::{Accumulator, FORCE_REFRESH, refresh_perspective};
use crate::features::{
    FeatureIndex, MoveDelta, active_features, changed_indices, requires_full_refresh,
};
use crate::finny::FinnyCache;
use crate::simd::transformer_kernel;
#[cfg(feature = "sfnn_threat")]
use crate::threat::build_lists;
use crate::types::NnueNetwork;

impl Accumulator {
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
            self.add_threats(net, color, &lists[color.index()]);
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
                next.add_threats(net, color, &lists[i]);
            } else {
                let after = active_features(pos, color);
                let (removed, added) = changed_indices(&before[i], &after);
                next.perspectives[i].copy_from_slice(&self.perspectives[i]);
                apply_diff(&mut next.perspectives[i], &net.ft_weights, &added, &removed);
                #[cfg(feature = "sfnn_threat")]
                next.change_threats(self, net, color, &lists[i]);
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
                    dst.change_threats(src, net, color, &lists[i]);
                }
                _ => {
                    refresh_perspective(
                        &mut dst.perspectives[i],
                        &net.ft_biases,
                        &net.ft_weights,
                        &active_features(post_pos, color),
                    );
                    #[cfg(feature = "sfnn_threat")]
                    dst.add_threats(net, color, &lists[i]);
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
                    dst.change_threats(src, net, color, &lists[i]);
                }
                None => {
                    // The cached half is bias plus HalfKA rows; the threat rows go on top.
                    cache.refresh_into(net, post_pos, color, &mut dst.perspectives[i]);
                    #[cfg(feature = "sfnn_threat")]
                    dst.add_threats(net, color, &lists[i]);
                }
            }
        }
    }

    /// Incremental-only derive for lazy accumulator materialization when both
    /// halves have deltas (`delta.is_both_incremental()`).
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

    /// Incremental derive for a single perspective `color`. Under the threat shape only the
    /// HalfKA part is derived; the threat part is carried over from `src` unchanged, until
    /// `sync_threats`.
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
        #[cfg(feature = "sfnn_threat")]
        dst.carry_threats(src, color);
    }

    /// Refresh a single perspective `color` through the worker's [`FinnyCache`]
    /// (or from scratch when `FORCE_REFRESH` is enabled). Under the threat shape the half is
    /// left without any threat rows, until `sync_threats`.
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
        #[cfg(feature = "sfnn_threat")]
        self.drop_threats(color);
    }
}

/// Apply a feature delta to an already-copied perspective half: subtract every
/// removed column and add every added column. Under wrapping `i16` the two
/// passes commute.
///
/// Every backend does it in one accumulator round-trip per lane.
fn apply_diff(out: &mut [i16], weights: &[i16], added: &[FeatureIndex], removed: &[FeatureIndex]) {
    match removed {
        [a, b] if added.len() == 1 => {
            transformer_kernel::add_sub_sub_features(out, weights, added, &[*a], &[*b]);
        }
        _ => transformer_kernel::add_sub_features(out, weights, added, removed),
    }
}
