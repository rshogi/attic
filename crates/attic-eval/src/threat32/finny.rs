//! A cache of rebuilt perspectives, one per (perspective, own king square): what turns
//! a perspective whose own king moved from a rebuild into a difference.
//!
//! Every row of a perspective is keyed by its own king's square alone: the
//! `HalfKA_hm2` rows by the square (mirrored or not), the auxiliary rows by which half
//! of a relation the square selects. So a sum built for one position with the king on
//! a square can be moved to any other position with the king on that square by the
//! difference of the two positions, exactly as [`super::incremental`] moves a parent's
//! sum to its child ([`super::dirty`] lists it from the two snapshots). Within a search
//! the king revisits a handful of squares, so the difference is usually far shorter
//! than the up to 40 transformer rows and every auxiliary row a rebuild adds. When too
//! much differs, the entry is rebuilt instead.
//!
//! An entry holds `bias + Σ rows` of the position it remembers. That names no node,
//! only a position, so it holds across nodes and searches; only the weights changing
//! could break it, so the cache remembers the model it was filled from and empties
//! itself when that changes. The sums wrap, and wrapping addition is associative and
//! commutative, so a sum reached through the cache is bit for bit a rebuilt one.

use super::dirty::Dirty;
use attic_state::Board;

use super::incremental::State;
use super::model::{Model, SQ_NB, WIDTH};
use super::snapshot::Snapshot;

/// Changed squares past which an entry is rebuilt rather than moved by difference.
const MAX_CHANGED: u32 = 12;

/// One cached perspective: its sum and the position it was built for.
#[derive(Clone)]
#[repr(C, align(64))]
struct Entry {
    acc: [i16; WIDTH],
    snapshot: Snapshot,
    kings: [usize; 2],
    valid: bool,
}

/// The cache: `[perspective][own king square]`, allocated (about 350 KiB) on first use.
#[derive(Clone, Default)]
pub(super) struct Finny {
    entries: Vec<Entry>,
    /// The [`Model::id`] the entries were built from.
    model_id: u64,
    /// How many rebuilds went through an entry by difference.
    pub(super) hits: usize,
}

impl Finny {
    /// Perspective `p`'s sum of `state` (whose snapshot and kings are read; `board`
    /// is its position's) from the entry for `p`'s king square, moved by difference.
    /// `false`, leaving the sum alone, when the entry is empty or too much differs:
    /// the caller then rebuilds it and [`Self::store`]s it.
    pub(super) fn reach(
        &mut self,
        model: &Model,
        board: &Board,
        state: &mut State,
        p: usize,
    ) -> bool {
        if self.model_id != model.id || self.entries.is_empty() {
            let empty = Entry {
                acc: [0; WIDTH],
                snapshot: Snapshot::EMPTY,
                kings: [0; 2],
                valid: false,
            };
            self.entries = vec![empty; 2 * SQ_NB];
            self.model_id = model.id;
        }
        let entry = &self.entries[p * SQ_NB + state.kings[p]];
        if !entry.valid {
            return false;
        }
        debug_assert_eq!(entry.kings[p], state.kings[p]);
        let mut keep = [false; 2];
        keep[p] = true;
        let mut dirty = Dirty::new();
        let moved = dirty.between(
            model,
            board,
            &entry.snapshot,
            &state.snapshot,
            entry.kings,
            state.kings,
            keep,
            MAX_CHANGED,
        );
        if moved.is_err() {
            return false;
        }
        super::simd::update(&mut state.accs[p], &entry.acc, model, &dirty.delta(p));
        self.hits += 1;
        true
    }

    /// Leaves the entry for `p`'s king square holding `state`'s perspective `p`.
    pub(super) fn store(&mut self, state: &State, p: usize) {
        let entry = &mut self.entries[p * SQ_NB + state.kings[p]];
        entry.acc = state.accs[p];
        entry.snapshot = state.snapshot;
        entry.kings = state.kings;
        entry.valid = true;
    }
}
