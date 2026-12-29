//! The accumulator's writers under HalfKPE9.
//!
//! A feature there carries the attack counts of its piece's square ([`crate::features`]), so a
//! move changes features of pieces it does not touch, and a half cannot be updated from the
//! move. Each half keeps the feature set it was built from instead. An update lists the new
//! position's set and applies the difference, from whichever ancestor is at hand, as long as
//! that costs fewer columns than a rebuild.
//!
//! ## The invariant
//!
//! For each half `c`, `king_sq[c]` is [`NO_KING`], or all of these hold for one position:
//!
//! * `king_sq[c]` is the square of `c`'s king,
//! * `active[c]` is the position's feature set seen by `c`,
//! * `perspectives[c]` is the biases plus the columns of `active[c]`.
//!
//! Only [`Accumulator::write_half`] writes any of the three, and it writes all of them. The
//! other shapes' `derive_incremental` and `derive_incremental_perspective` do not exist here:
//! they would write the lanes alone.

use attic_state::{Color, Move, Position};

use super::{Accumulator, FORCE_REFRESH, refresh_perspective};
use crate::features::{AttackCounts, FeatureDiff, MoveDelta};
use crate::finny::FinnyCache;
use crate::simd::transformer_kernel;
use crate::types::NnueNetwork;

/// `king_sq` of a half that holds no position.
pub(super) const NO_KING: u8 = u8::MAX;

/// How [`Accumulator::write_half`] made a half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    /// The source half plus a difference.
    Diff,
    /// The finny entry of the king's square plus a difference.
    Finny,
    /// The biases plus every active column.
    Rebuild,
}

impl Accumulator {
    /// Rebuild both perspectives from the biases and the active features of `pos`.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    pub fn refresh(&mut self, net: &NnueNetwork, pos: &Position) {
        let counts = AttackCounts::of(pos);
        for color in [Color::Black, Color::White] {
            self.write_half(None, net, pos, color, &counts, None);
        }
    }

    /// The accumulator after `mv`, from `self`, the one of the pre-move `pos`. `pos` comes back
    /// unchanged.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    pub fn update_after_move(
        &self,
        net: &NnueNetwork,
        pos: &mut Position,
        mv: Move,
    ) -> Accumulator {
        let undo = pos.do_move(mv);
        let mut next = Accumulator::new();
        Self::derive_into(self, &mut next, net, pos, &MoveDelta::EMPTY);
        pos.undo_move(mv, undo);
        next
    }

    /// Write the accumulator of `post_pos` into `dst`, from `src`, that of any other position.
    /// The nearer the two are, the cheaper. The delta says nothing here.
    ///
    /// # Panics
    /// Panics if `post_pos` is missing either king.
    pub fn derive_into(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        post_pos: &Position,
        _delta: &MoveDelta,
    ) {
        let counts = AttackCounts::of(post_pos);
        for color in [Color::Black, Color::White] {
            dst.write_half(Some(src), net, post_pos, color, &counts, None);
        }
    }

    /// [`derive_into`](Self::derive_into), with a half whose own king stands elsewhere than in
    /// `src` made from the finny table.
    ///
    /// # Panics
    /// Panics if `post_pos` is missing either king.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &NnueNetwork,
        post_pos: &Position,
        _delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        let counts = AttackCounts::of(post_pos);
        for color in [Color::Black, Color::White] {
            dst.write_half(Some(src), net, post_pos, color, &counts, Some(cache));
        }
    }

    /// Refresh one perspective through the worker's finny table.
    ///
    /// # Panics
    /// Panics if `pos` is missing `color`'s king.
    pub fn refresh_perspective_cached(
        &mut self,
        net: &NnueNetwork,
        pos: &Position,
        color: Color,
        cache: &mut FinnyCache,
    ) {
        self.write_half(None, net, pos, color, &AttackCounts::of(pos), Some(cache));
    }

    /// Whether both halves hold a position, so that another can be derived from them.
    #[inline]
    pub fn can_restore(&self, _pos: &Position, _net: &NnueNetwork) -> bool {
        !self.king_sq.contains(&NO_KING)
    }

    /// Make `color`'s half that of `pos`: the lanes, the feature set and the king's square.
    #[inline]
    fn write_half(
        &mut self,
        src: Option<&Accumulator>,
        net: &NnueNetwork,
        pos: &Position,
        color: Color,
        counts: &AttackCounts,
        cache: Option<&mut FinnyCache>,
    ) {
        let i = color.index();
        let king = pos
            .king_square(color)
            .expect("position must have the perspective's king")
            .index();
        self.active[i].fill_from_counts(pos, color, counts);
        self.king_sq[i] = king;
        let (lanes, active) = (&mut self.perspectives[i], &self.active[i]);

        let path = match (src.filter(|src| src.king_sq[i] == king), cache) {
            _ if FORCE_REFRESH => Path::Rebuild,
            (Some(src), _) => {
                let diff = FeatureDiff::between(&src.active[i], active);
                if diff.beats_rebuild() {
                    transformer_kernel::derive_features(
                        lanes,
                        &src.perspectives[i],
                        &net.ft_weights,
                        diff.added(),
                        diff.removed(),
                    );
                    Path::Diff
                } else {
                    Path::Rebuild
                }
            }
            (None, Some(cache)) => {
                if cache.refresh_into_with_set(net, pos, color, active, lanes) {
                    Path::Finny
                } else {
                    // The table has already made the half afresh.
                    tests_only::count(Path::Rebuild);
                    return;
                }
            }
            (None, None) => Path::Rebuild,
        };
        if path == Path::Rebuild {
            refresh_perspective(lanes, &net.ft_biases, &net.ft_weights, active.as_slice());
        }
        tests_only::count(path);
    }
}

/// Counts of the paths taken, so that the tests can tell that updates are not all rebuilds.
/// Nothing in any other build.
mod tests_only {
    use super::Path;

    #[cfg(test)]
    thread_local! {
        pub(super) static PATHS: std::cell::RefCell<Vec<Path>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    #[inline(always)]
    pub(super) fn count(_path: Path) {
        #[cfg(test)]
        PATHS.with_borrow_mut(|paths| paths.push(_path));
    }
}

#[cfg(test)]
#[path = "halfkpe9_tests.rs"]
mod tests;
