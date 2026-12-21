//! A cache of rebuilt perspectives, one per (perspective, own king square): what turns
//! a perspective whose own king moved from a rebuild into a difference.
//!
//! Every row of a perspective is keyed by its own king's square alone: the
//! `HalfKA_hm2` rows by the square (mirrored or not), the auxiliary rows by which half
//! of a relation the square selects. So a sum built for one position with the king on
//! a square can be moved to any other position with the king on that square by the
//! difference of the two row lists, exactly as [`super::incremental`] moves a parent's
//! sum to its child. Within a search the king revisits a handful of squares, so the
//! difference is usually far shorter than the up to 40 transformer rows and every
//! auxiliary row a rebuild adds. When it is not, the entry is rebuilt instead.
//!
//! An entry holds `bias + Σ rows` of its lists. That names no position, only a
//! multiset of rows, so it holds across nodes and searches; only the weights changing
//! could break it, so the cache remembers the model it was filled from and empties
//! itself when that changes. The sums wrap, and wrapping addition is associative and
//! commutative, so a sum reached through the cache is bit for bit a rebuilt one.

use super::incremental::{MAX_ATTACKS, MAX_PRIMARY, Rows, State, difference};
use super::model::{Model, SQ_NB, WIDTH};
use super::simd::{self, Delta};

/// One cached perspective: its sum and the lists it was built from.
#[derive(Clone)]
struct Entry {
    acc: [i16; WIDTH],
    primary: Rows<MAX_PRIMARY>,
    attacks: Rows<MAX_ATTACKS>,
    valid: bool,
}

/// The cache: `[perspective][own king square]`, allocated (about 550 KiB) on first use.
#[derive(Clone, Default)]
pub(super) struct Finny {
    entries: Vec<Entry>,
    /// The [`Model::id`] the entries were built from.
    model_id: u64,
    /// How many rebuilds went through an entry by difference.
    pub(super) hits: usize,
}

impl Finny {
    /// Perspective `p`'s sum of `state` (whose lists and kings are built), through the
    /// cache: the entry for `p`'s king square moved to `state`'s lists by difference,
    /// or a rebuild when the entry is empty or the difference is no shorter than the
    /// lists. The entry is then left holding `state`'s perspective.
    pub(super) fn rebuild(&mut self, model: &Model, state: &mut State, p: usize) {
        if self.model_id != model.id || self.entries.is_empty() {
            let empty = Entry {
                acc: [0; WIDTH],
                primary: Rows::EMPTY,
                attacks: Rows::EMPTY,
                valid: false,
            };
            self.entries = vec![empty; 2 * SQ_NB];
            self.model_id = model.id;
        }
        let entry = &mut self.entries[p * SQ_NB + state.kings[p]];
        let lists = (&state.primary[p], &state.attacks[p]);
        let full = lists.0.len() + lists.1.len();
        let diff = entry
            .valid
            .then(|| Diff::between((&entry.primary, &entry.attacks), lists))
            .filter(|diff| diff.primary.len() + diff.attacks.len() < full);
        let hit = diff.is_some();
        match diff {
            Some(diff) => simd::update(&mut state.accs[p], &entry.acc, model, &diff.delta()),
            None => state.rebuild(model, p),
        }
        self.hits += usize::from(hit);
        entry.acc = state.accs[p];
        entry.primary.copy_from(&state.primary[p]);
        entry.attacks.copy_from(&state.attacks[p]);
        entry.valid = true;
    }
}

/// A perspective's two row lists: transformer rows, then auxiliary rows.
pub(super) type Lists<'a> = (&'a Rows<MAX_PRIMARY>, &'a Rows<MAX_ATTACKS>);

/// The difference of two perspectives' row lists, split by sign.
pub(super) struct Diff {
    pub(super) primary: Split<{ 2 * MAX_PRIMARY }>,
    pub(super) attacks: Split<{ 2 * MAX_ATTACKS }>,
}

impl Diff {
    /// What moves a sum built from `old`'s lists to one built from `new`'s.
    #[inline]
    pub(super) fn between(old: Lists, new: Lists) -> Diff {
        let mut diff = Diff {
            primary: Split::new(),
            attacks: Split::new(),
        };
        difference(old.0.as_slice(), new.0.as_slice(), |row, add| {
            diff.primary.push(row, add)
        });
        difference(old.1.as_slice(), new.1.as_slice(), |row, add| {
            diff.attacks.push(row, add)
        });
        diff
    }

    /// The rows to add and subtract.
    #[inline]
    pub(super) fn delta(&self) -> Delta<'_> {
        Delta {
            add_primary: self.primary.added(),
            sub_primary: self.primary.removed(),
            add_aux: self.attacks.added(),
            sub_aux: self.attacks.removed(),
        }
    }
}

/// The rows a difference reports, split by sign: the added ones from the front, the
/// removed ones from the back. Each side of a difference is at most one of its lists,
/// so `N`, twice a list's capacity, holds both.
pub(super) struct Split<const N: usize> {
    rows: [u32; N],
    added: usize,
    removed: usize,
}

impl<const N: usize> Split<N> {
    #[inline(always)]
    fn new() -> Self {
        Split {
            rows: [0; N],
            added: 0,
            removed: N,
        }
    }

    #[inline(always)]
    fn push(&mut self, row: u32, add: bool) {
        if add {
            self.rows[self.added] = row;
            self.added += 1;
        } else {
            self.removed -= 1;
            self.rows[self.removed] = row;
        }
    }

    /// How many rows the difference reported.
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.added + (N - self.removed)
    }

    fn added(&self) -> &[u32] {
        &self.rows[..self.added]
    }

    fn removed(&self) -> &[u32] {
        &self.rows[self.removed..]
    }
}
