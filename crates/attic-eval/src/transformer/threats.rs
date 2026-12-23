//! The threat part of the accumulator halves, and how it is put off.
//!
//! A half is the HalfKA sum of its position plus the rows of the threat list it keeps, and
//! the two parts need not belong to the same position: the lazy derives bring the HalfKA
//! part along move by move and leave the threat part as it was, list and all. Every later
//! step compares against the kept list, whichever position it came from, and wrapping `i16`
//! addition does not care in which order rows come and go, so a synced half is bit-identical
//! to one updated at every move. What that saves is the enumeration of the attacks at every
//! node that never evaluates.

use attic_state::{Color, Position};

use super::Accumulator;
use crate::simd::transformer_kernel;
use crate::threat::{MAX_LIST, ThreatDiff, ThreatList, build_lists};
use crate::types::NnueNetwork;

/// What the threat part of a half holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Held {
    /// No threat rows at all: the half is the HalfKA sum alone, and its list means nothing.
    /// ([`ThreatList::EMPTY`] would not do for this, as every list names two king rows.)
    Nothing,
    /// The rows of the kept list, which is that of an earlier position.
    Earlier,
    /// The rows of the kept list, which is that of the half's own position.
    Current,
}

impl Accumulator {
    /// The threat rows `color`'s half was built from. After a lazy derive these are still an
    /// earlier position's, and after `refresh_perspective_cached` they mean nothing, until
    /// [`Self::sync_threats`] brings them up to date.
    pub fn threat_list(&self, color: Color) -> &ThreatList {
        &self.threats[color.index()]
    }

    /// Bring the threat part of both halves to the rows of `pos`. After it the accumulator is
    /// exactly [`Self::refresh`] on `pos`, provided `pos` is the position the HalfKA parts
    /// stand for (or that position with the turn passed, which has the same lists).
    ///
    /// Free on an accumulator whose lists are already that position's: nothing is enumerated
    /// unless a lazy derive or a single-half refresh has put the threat part off.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    pub fn sync_threats(&mut self, net: &NnueNetwork, pos: &Position) {
        if self.held == [Held::Current; Color::COUNT] {
            debug_assert!(
                build_lists(pos) == self.threats,
                "the kept lists are not pos's"
            );
            return;
        }
        let lists = build_lists(pos);
        for (i, list) in lists.iter().enumerate() {
            match self.held[i] {
                Held::Current => debug_assert!(self.threats[i] == *list),
                Held::Earlier => {
                    change_rows(&mut self.perspectives[i], net, &self.threats[i], list);
                }
                Held::Nothing => add_rows(&mut self.perspectives[i], net, list),
            }
            self.keep(i, list, Held::Current);
        }
    }

    /// Put the rows of `list`, the list of the half's position, on a half that has none.
    pub(super) fn add_threats(&mut self, net: &NnueNetwork, color: Color, list: &ThreatList) {
        let i = color.index();
        add_rows(&mut self.perspectives[i], net, list);
        self.keep(i, list, Held::Current);
    }

    /// Turn the threat part of a half just derived from `src`'s, and so holding what that one
    /// holds, into the rows of `list`, the list of the half's position.
    pub(super) fn change_threats(
        &mut self,
        src: &Accumulator,
        net: &NnueNetwork,
        color: Color,
        list: &ThreatList,
    ) {
        let i = color.index();
        if src.held[i] == Held::Nothing {
            add_rows(&mut self.perspectives[i], net, list);
        } else {
            change_rows(&mut self.perspectives[i], net, &src.threats[i], list);
        }
        self.keep(i, list, Held::Current);
    }

    /// Record that a half just derived from `src`'s still holds what that one holds.
    #[inline]
    pub(super) fn carry_threats(&mut self, src: &Accumulator, color: Color) {
        let i = color.index();
        if src.held[i] == Held::Nothing {
            self.held[i] = Held::Nothing;
        } else {
            self.keep(i, &src.threats[i], Held::Earlier);
        }
    }

    /// Record that a half was rebuilt without any threat rows.
    #[inline]
    pub(super) fn drop_threats(&mut self, color: Color) {
        self.held[color.index()] = Held::Nothing;
    }

    #[inline]
    fn keep(&mut self, i: usize, list: &ThreatList, held: Held) {
        self.threats[i].copy_live_from(list);
        self.held[i] = held;
    }
}

/// Put every row of `list` on `out`: the refresh of the threat part of a half.
fn add_rows(out: &mut [i16], net: &NnueNetwork, list: &ThreatList) {
    let mut rows = [0u32; MAX_LIST];
    let n = list.rows_into(&mut rows);
    transformer_kernel::apply_threat_rows(out, &net.threat_weights, &[], &rows[..n]);
}

/// Turn the threat part of `out`, built from `old`, into the one `new` calls for.
fn change_rows(out: &mut [i16], net: &NnueNetwork, old: &ThreatList, new: &ThreatList) {
    let mut diff = ThreatDiff::new();
    diff.between(old, new);
    if diff.removed().is_empty() && diff.added().is_empty() {
        return;
    }
    transformer_kernel::apply_threat_rows(out, &net.threat_weights, diff.removed(), diff.added());
}

#[cfg(test)]
#[path = "threats_tests.rs"]
mod tests;
