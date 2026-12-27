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

use std::mem::MaybeUninit;

use attic_state::Board;

use super::dirty::Dirty;
use super::incremental::State;
use super::model::{Model, SQ_NB, WIDTH};
use super::snapshot::Snapshot;

/// Changed squares past which an entry is rebuilt rather than moved by difference.
const MAX_CHANGED: u32 = 12;

/// One cached perspective: its sum and the position it was built for.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Entry {
    acc: [i16; WIDTH],
    snapshot: Snapshot,
    kings: [usize; 2],
}

const _: () = assert!(!std::mem::needs_drop::<Entry>());

/// The cache: `[perspective][own king square]`, allocated uninitialized (about 350 KiB)
/// on first use, guarded by `valid`.
pub(super) struct Finny {
    entries: Option<Box<[MaybeUninit<Entry>]>>,
    valid: [u8; 2 * SQ_NB],
    /// The [`Model::id`] the entries were built from.
    model_id: u64,
    /// How many rebuilds went through an entry by difference.
    pub(super) hits: usize,
}

impl Default for Finny {
    fn default() -> Self {
        Self {
            entries: None,
            valid: [0; 2 * SQ_NB],
            model_id: 0,
            hits: 0,
        }
    }
}

impl Clone for Finny {
    fn clone(&self) -> Self {
        let entries = self.entries.as_ref().map(|src| {
            let mut dst = Box::<[Entry]>::new_uninit_slice(2 * SQ_NB);
            for (i, &v) in self.valid.iter().enumerate() {
                if v != 0 {
                    // SAFETY: `self.valid[i] != 0` guarantees `src[i]` was initialized.
                    dst[i].write(unsafe { src[i].assume_init() });
                }
            }
            dst
        });
        Self {
            entries,
            valid: self.valid,
            model_id: self.model_id,
            hits: self.hits,
        }
    }
}

impl Finny {
    #[cold]
    fn ensure_model(&mut self, model_id: u64) {
        if self.entries.is_none() {
            self.entries = Some(Box::<[Entry]>::new_uninit_slice(2 * SQ_NB));
        }
        self.valid.fill(0);
        self.model_id = model_id;
    }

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
        if self.model_id != model.id || self.entries.is_none() {
            self.ensure_model(model.id);
        }
        let idx = p * SQ_NB + state.kings[p];
        if self.valid[idx] == 0 {
            return false;
        }
        // SAFETY: `ensure_model` populated `self.entries` and `self.valid[idx] != 0`
        // guarantees `entries[idx]` was written by `store`.
        let entry = unsafe { self.entries.as_deref().unwrap_unchecked()[idx].assume_init_ref() };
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
        // SAFETY: `Dirty::between` produces valid in-bounds row indices.
        unsafe {
            super::simd::update_unchecked(&mut state.accs[p], &entry.acc, model, &dirty.delta(p))
        };
        self.hits += 1;
        true
    }

    /// Leaves the entry for `p`'s king square holding `state`'s perspective `p`.
    pub(super) fn store(&mut self, state: &State, p: usize) {
        let idx = p * SQ_NB + state.kings[p];
        // SAFETY: `store` is only called after `reach` (which ran `ensure_model`).
        let entries = unsafe { self.entries.as_deref_mut().unwrap_unchecked() };
        entries[idx].write(Entry {
            acc: state.accs[p],
            snapshot: state.snapshot,
            kings: state.kings,
        });
        self.valid[idx] = 1;
    }
}
