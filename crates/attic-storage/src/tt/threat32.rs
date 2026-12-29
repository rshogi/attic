//! The threat32 table layout (`feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"`), a port of the
//! reference's `tt_nagisa.h` (`USE_NAGISA_SHOGI_TT`).
//!
//! - A cluster is 64 bytes, 64-byte aligned, and holds four 16-byte entries.
//! - An entry stores a full 64-bit signature beside the usual
//!   `depth8 / genBound8 / move16 / value16 / eval16` payload, so there is no
//!   cluster-wide tag word.
//! - The search keys the table with a 128-bit position key: its low 64 bits
//!   choose the cluster (exactly as the default layout's 64-bit key does), its
//!   high 64 bits are the signature stored in and compared with the entry.
//! - Two raw `value16` encodings are "proven" sentinels: `0x7fff` stands for the
//!   TT value [`PROVEN_WIN_VALUE`] and `-0x8000` for [`PROVEN_LOSS_VALUE`]. An
//!   ordinary store of the same numbers is the plain `0x7cff` / `0x8300` and is
//!   not proven. A proven same-key entry is never modified by a later write,
//!   and the replacement choice protects an occupied proven entry with a +32
//!   bonus.
//!
//! Every field is a relaxed atomic, so the threading contract is the default
//! layout's: field accesses are indivisible, entries may be torn across fields,
//! and the Search layer validates whatever it reads.

use std::mem::{align_of, size_of};
use std::sync::atomic::{AtomicI16, AtomicU8, AtomicU16, AtomicU64};

use super::{
    BOUND_MASK, BOUND_SHIFT, Bound, DEPTH_NONE, Depth, GENERATION_MASK, PV_SHIFT, REL, TTData,
    TTWriter, TranspositionTable, TtSlot, VALUE_NONE, Value, is_decisive, relative_age,
};

/// TT-relative "mate in one ply from this node" (`VALUE_MATE − 1`), the value a
/// proven-win sentinel decodes to.
pub const PROVEN_WIN_VALUE: Value = 31999;

/// TT-relative "mated at this node" (`−VALUE_MATE`), the value a proven-loss
/// sentinel decodes to.
pub const PROVEN_LOSS_VALUE: Value = -32000;

/// The raw `value16` of a proven win.
const RAW_PROVEN_WIN: i16 = 0x7fff;

/// The raw `value16` of a proven loss.
const RAW_PROVEN_LOSS: i16 = i16::MIN;

/// Number of entries per cluster.
pub(super) const CLUSTER_SIZE: usize = 4;

/// The half of a 128-bit TT key that selects the cluster (its low 64 bits; bit
/// 0 is the side to move).
#[inline]
pub(super) fn index_half(key: u128) -> u64 {
    key as u64
}

/// The half of a 128-bit TT key stored in and compared with an entry (its high
/// 64 bits).
#[inline]
pub(super) fn signature_half(key: u128) -> u64 {
    (key >> 64) as u64
}

/// Whether a raw `value16` is one of the two proven sentinels.
#[inline]
fn is_proven_raw(raw: i16) -> bool {
    raw == RAW_PROVEN_WIN || raw == RAW_PROVEN_LOSS
}

/// Encode a TT-relative value. Only the two exact sentinel values become
/// proven, and only when `proven` is requested; anything else is stored
/// verbatim (`encode_value`).
#[inline]
fn encode_value(v: Value, proven: bool) -> i16 {
    if proven && v == PROVEN_WIN_VALUE {
        RAW_PROVEN_WIN
    } else if proven && v == PROVEN_LOSS_VALUE {
        RAW_PROVEN_LOSS
    } else {
        v as i16
    }
}

/// Decode a raw `value16` (`decode_value`).
#[inline]
fn decode_value(raw: i16) -> Value {
    match raw {
        RAW_PROVEN_WIN => PROVEN_WIN_VALUE,
        RAW_PROVEN_LOSS => PROVEN_LOSS_VALUE,
        _ => raw as Value,
    }
}

/// `is_decisive_tt`: a decisive value that is not `VALUE_NONE`.
#[inline]
fn is_decisive_tt(v: Value) -> bool {
    v != VALUE_NONE && is_decisive(v)
}

/// A 16-byte entry, laid out field-for-field like the reference's
/// `NagisaTT::Entry`.
#[repr(C)]
#[derive(Default)]
pub(super) struct TTEntry {
    /// The high 64 bits of the 128-bit TT key.
    pub(super) key: AtomicU64,
    /// `depth − DEPTH_NONE`; `0` means unoccupied.
    pub(super) depth8: AtomicU8,
    /// Packed `generation | bound << 5 | pv << 7`.
    pub(super) gen_bound8: AtomicU8,
    /// Best move fragment (`Move16`).
    pub(super) move16: AtomicU16,
    /// Search value, or a proven sentinel.
    pub(super) value16: AtomicI16,
    /// Static / qsearch eval.
    pub(super) eval16: AtomicI16,
}

impl TTEntry {
    /// Decode the entry (`NagisaTT::read`). The loads are independent, so a
    /// concurrent write can tear the result.
    #[inline]
    pub(super) fn read(&self) -> TTData {
        let raw = self.value16.load(REL);
        let gen_bound8 = self.gen_bound8.load(REL);
        TTData {
            move16: self.move16.load(REL),
            value: decode_value(raw),
            eval: self.eval16.load(REL) as Value,
            depth: DEPTH_NONE + self.depth8.load(REL) as Depth,
            bound: Bound::from_u8((gen_bound8 & BOUND_MASK) >> BOUND_SHIFT),
            is_pv: (gen_bound8 & super::PV_MASK) != 0,
            proven: is_proven_raw(raw),
        }
    }

    /// `Entry::occupied`: the stored depth is not `DEPTH_NONE`.
    #[inline]
    pub(super) fn is_occupied(&self) -> bool {
        self.depth8.load(REL) != 0
    }

    /// Replacement priority, lower being more replaceable:
    /// `depth8 − 8·relative_age + 32·(occupied ∧ proven)`.
    #[inline]
    fn replace_priority(&self, curr_generation: u8) -> i32 {
        let depth8 = self.depth8.load(REL);
        let gen_bound8 = self.gen_bound8.load(REL);
        let proven = depth8 != 0 && is_proven_raw(self.value16.load(REL));
        depth8 as i32 - 8 * relative_age(gen_bound8, curr_generation) as i32 + 32 * proven as i32
    }

    /// `NagisaTT::penalize`: `depth8 = max(depth8 − penalty, 0)`.
    #[inline]
    pub(super) fn penalize(&self, penalty: u8) {
        let depth8 = self.depth8.load(REL);
        self.depth8.store(depth8.saturating_sub(penalty), REL);
    }
}

/// A cluster of [`CLUSTER_SIZE`] full-signature entries sharing a hash slot.
#[repr(C, align(64))]
#[derive(Default)]
pub(super) struct Cluster {
    pub(super) entry: [TTEntry; CLUSTER_SIZE],
}

// The `clusterCount` arithmetic and the cache-line placement both assume this
// shape, so a layout regression must be a compile error.
const _: () = assert!(size_of::<TTEntry>() == 16);
const _: () = assert!(size_of::<Cluster>() == 64);
const _: () = assert!(align_of::<Cluster>() == 64);

impl Cluster {
    /// The in-cluster half of a probe (`NagisaTT::probe`): the first occupied
    /// entry carrying `signature` whose move is absent or rebuilds, else the
    /// replacement victim. Returns `(found, data, entry index)`.
    #[inline]
    pub(super) fn probe(
        &self,
        signature: u64,
        curr_generation: u8,
        rebuilds: impl Fn(u16) -> bool,
    ) -> (bool, TTData, usize) {
        for (i, e) in self.entry.iter().enumerate() {
            if e.key.load(REL) != signature || !e.is_occupied() {
                continue;
            }
            let data = e.read();
            if data.move16 != 0 && !rebuilds(data.move16) {
                continue;
            }
            return (true, data, i);
        }

        // Ties keep the lowest index.
        let mut replace = 0;
        let mut replace_value = self.entry[0].replace_priority(curr_generation);
        for i in 1..CLUSTER_SIZE {
            let value = self.entry[i].replace_priority(curr_generation);
            if value < replace_value {
                replace = i;
                replace_value = value;
            }
        }
        (false, TTData::none(), replace)
    }

    /// Store into entry `index` under the threat32 write rule
    /// (`NagisaTT::write`).
    ///
    /// The entry's fields are each read once before any store, so the decision
    /// sees the pre-write state, as a single-threaded reference would.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn save(
        &self,
        index: usize,
        signature: u64,
        v: Value,
        pv: bool,
        b: Bound,
        d: Depth,
        m: u16,
        ev: Value,
        curr_generation: u8,
        proven: bool,
    ) {
        let entry = &self.entry[index];
        let old_key = entry.key.load(REL);
        let old_depth8 = entry.depth8.load(REL);
        let old_gen_bound8 = entry.gen_bound8.load(REL);
        let old_raw = entry.value16.load(REL);

        let same_key = old_depth8 != 0 && old_key == signature;
        let raw = encode_value(v, proven);
        let new_proven = is_proven_raw(raw);

        // An existing proven same-key entry is never modified.
        if same_key && is_proven_raw(old_raw) {
            return;
        }

        if new_proven || m != 0 || !same_key {
            entry.move16.store(m, REL);
        }

        // In `i32` to match the reference's `int` promotion: `depth8 - 4` may be
        // negative.
        if new_proven
            || b == Bound::Exact
            || !same_key
            || d - DEPTH_NONE + 2 * pv as Depth > old_depth8 as Depth - 4
            || relative_age(old_gen_bound8, curr_generation) != 0
        {
            debug_assert!(d > DEPTH_NONE);
            debug_assert!(d - DEPTH_NONE < 256);
            debug_assert!(curr_generation <= GENERATION_MASK);

            entry.key.store(signature, REL);
            entry.depth8.store((d - DEPTH_NONE) as u8, REL);
            entry.gen_bound8.store(
                curr_generation | (b as u8) << BOUND_SHIFT | (pv as u8) << PV_SHIFT,
                REL,
            );
            entry.value16.store(raw, REL);
            entry.eval16.store(ev as i16, REL);
        } else if old_depth8 as Depth + DEPTH_NONE >= 5
            && Bound::from_u8((old_gen_bound8 & BOUND_MASK) >> BOUND_SHIFT) != Bound::Exact
            && is_decisive_tt(decode_value(old_raw))
        {
            // A kept, deep, non-exact decisive entry loses one ply of depth.
            entry.depth8.store(old_depth8.saturating_sub(1), REL);
        }
    }

    /// Feed every stored word to `mix`, for [`super::TranspositionTable::checksum`].
    pub(super) fn checksum(&self, mix: &mut impl FnMut(u64)) {
        for e in &self.entry {
            mix(e.key.load(REL));
            mix(e.depth8.load(REL) as u64);
            mix(e.gen_bound8.load(REL) as u64);
            mix(e.move16.load(REL) as u64);
            mix(e.value16.load(REL) as u16 as u64);
            mix(e.eval16.load(REL) as u16 as u64);
        }
    }
}

/// The 128-bit-key half of the table's API. `key` is the native TT key after
/// the shuffle-salt XOR: its low 64 bits choose the cluster (their bit 0 must
/// equal `side_to_move`, which is what is folded into the index, exactly as the
/// reference folds the key's own bit 0) and its high 64 bits are the stored
/// signature. Every other parameter means what it does on the `u64` method of
/// the same name.
impl TranspositionTable {
    /// [`TranspositionTable::probe`] for a 128-bit key.
    ///
    /// Panics if the table has not been sized (`clusterCount == 0`).
    pub fn probe_threat32(
        &self,
        key: u128,
        side_to_move: u8,
        rebuilds: impl Fn(u16) -> bool,
    ) -> (bool, TTData, TTWriter<'_>) {
        let (found, data, slot) = self.locate_threat32(key, side_to_move, rebuilds);
        (found, data, self.writer(slot))
    }

    /// [`TranspositionTable::locate`] for a 128-bit key.
    ///
    /// Panics if the table has not been sized (`clusterCount == 0`).
    pub fn locate_threat32(
        &self,
        key: u128,
        side_to_move: u8,
        rebuilds: impl Fn(u16) -> bool,
    ) -> (bool, TTData, TtSlot) {
        self.locate_in(index_half(key), side_to_move, signature_half(key), rebuilds)
    }

    /// [`TranspositionTable::write_at`] for a 128-bit key. `proven` stores
    /// `value` as a proven sentinel when it is exactly [`PROVEN_WIN_VALUE`] or
    /// [`PROVEN_LOSS_VALUE`]; any other value is stored plainly.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_at_threat32(
        &self,
        slot: TtSlot,
        key: u128,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: u16,
        eval: Value,
        generation: u8,
        proven: bool,
    ) {
        self.writer(slot)
            .write_threat32(key, value, pv, bound, depth, mv, eval, generation, proven);
    }

    /// [`TranspositionTable::prefetch`] for a 128-bit key.
    #[inline]
    pub fn prefetch_threat32(&self, key: u128, side_to_move: u8) {
        self.prefetch(index_half(key), side_to_move);
    }
}

impl TTWriter<'_> {
    /// [`TTWriter::write`] for a 128-bit key: only its high 64 bits are stored,
    /// the cluster having been chosen by the low 64 at probe time. `proven` is
    /// as in [`TranspositionTable::write_at_threat32`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn write_threat32(
        self,
        key: u128,
        value: Value,
        pv: bool,
        bound: Bound,
        depth: Depth,
        mv: u16,
        eval: Value,
        generation: u8,
        proven: bool,
    ) {
        self.mark_written();
        self.cluster.save(
            self.index,
            signature_half(key),
            value,
            pv,
            bound,
            depth,
            mv,
            eval,
            generation,
            proven,
        );
    }
}

#[cfg(test)]
mod tests;
