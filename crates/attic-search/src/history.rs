//! History tables the [`MovePicker`] consults for move ordering, mirroring the
//! reference's own.
//!
//! Each is either zero-filled or filled once with the reference's `clear()`
//! init constant. **Those constants matter for parity**: before any update
//! lands, a uniformly filled table contributes a constant to every score, so
//! first-search move ordering is a pure function of them and the static terms —
//! which is what makes the depth-1 node counts reproducible.
//!
//! `pawnHistory`, `correctionHistory` and `continuationHistory` are shared
//! between the worker threads of one NUMA node, so they sit in
//! [`SharedHistories`] with atomic entries. At a thread count of 1 that type is
//! byte-identical to a per-worker copy, so single-thread node counts are
//! unaffected by the sharing.
//!
//! Every table allocates through the shared huge-page allocator, as the
//! reference allocates its dynamically sized ones with `make_unique_large_page`
//! and carries the fixed-shape ones inside its large-page `Worker`. That
//! affects placement only; element type, index maths, init values and clear
//! semantics are the reference's.

use std::sync::atomic::{AtomicI16, Ordering};

use attic_state::{Color, Move, Piece, Square};
use attic_storage::{LargePageArray, LargePageBox};

/// Number of low-ply planes the reference keeps (`LOW_PLY_HISTORY_SIZE`):
/// `lowPlyHistory` is indexed by `ply` for `ply < 5`.
pub const LOW_PLY_HISTORY_SIZE: usize = 5;

/// Per-table gravity limits `D` (the `StatsEntry<T, D>` template parameter).
/// See [`apply_gravity`].
pub const MAIN_HISTORY_D: i32 = 7183;
/// `lowPlyHistory` gravity limit (`ButterflyHistory` shares `D = 7183`).
pub const LOW_PLY_HISTORY_D: i32 = 7183;
/// `captureHistory` gravity limit.
pub const CAPTURE_HISTORY_D: i32 = 10692;
/// `continuationHistory` plane gravity limit (`PieceToHistory`).
pub const CONTINUATION_HISTORY_D: i32 = 30000;
/// `pawnHistory` gravity limit.
pub const PAWN_HISTORY_D: i32 = 8192;
/// Correction-history gravity limit `CORRECTION_HISTORY_LIMIT`.
pub const CORRECTION_HISTORY_D: i32 = 1024;
/// `ttMoveHistory` gravity limit.
pub const TT_MOVE_HISTORY_D: i32 = 8192;

/// Number of pawn-structure planes in one [`PawnHistory`] plane block
/// (`PAWN_HISTORY_BASE_SIZE`).
pub const PAWN_HISTORY_BASE_SIZE: usize = 8192;

/// Number of correction-history slots per thread. One slot holds both side-to-move
/// rows, so this is the reference `CORRHIST_BASE_SIZE` (which counts the key's
/// side-to-move bit) divided by two: `2 * 65536 / 2` upstream; threat32 uses 18
/// index bits (`4 * 65536`), i.e. `2^17` slots.
#[cfg(not(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"))]
pub const CORRHIST_BASE_SIZE: usize = 65536;
/// threat32 correction history: `CORRHIST_BASE_SIZE = 4 * UINT_16_HISTORY_SIZE`
/// (2^18 entries including the side-to-move bit), i.e. 2^17 slots here.
#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
pub const CORRHIST_BASE_SIZE: usize = 131072;

/// The reference `StatsEntry::operator<<` gravity update: clamp `bonus` to
/// `[-d, d]`, then `entry += clamped − entry·|clamped|/d` in integer
/// arithmetic, whose division truncates toward zero as Rust's does.
///
/// The result satisfies `|entry| <= d`, so it always fits back into `i16`.
pub fn apply_gravity(entry: i16, bonus: i32, d: i32) -> i16 {
    debug_assert!(d > 0);
    let clamped = bonus.clamp(-d, d);
    let val = entry as i32;
    // `val * clamped.abs()` peaks at `d²`, well within `i32` for every table.
    let updated = val + clamped - val * clamped.abs() / d;
    debug_assert!(updated.abs() <= d, "gravity result {updated} exceeds D={d}");
    updated as i16
}

/// Number of distinct colored piece codes: `(kind, promoted, color)`.
const PIECE_NB: usize = 32;
/// Number of board squares.
const SQ_NB: usize = Square::COUNT;
/// Distinct captured-piece type codes: `(kind, promoted)`.
const CAPTURED_NB: usize = 16;

/// Dense index for a colored, possibly-promoted piece — the `pc` index.
fn piece_code(p: Piece) -> usize {
    p.kind.index() + if p.promoted { 8 } else { 0 } + if p.color == Color::White { 16 } else { 0 }
}

/// Entries in one `[pc][to]` plane: a continuation-history plane, or one
/// pawn-history slot.
pub const PIECE_TO_LEN: usize = PIECE_NB * SQ_NB;

/// Entries in one `mainHistory[us]` or `lowPlyHistory[ply]` row: one per value
/// of the move's low 16 bits (`move.raw()`).
pub const MOVE16_NB: usize = 1 << 16;

/// `piece_code(moved_piece_after) * SQ_NB` for every value of a move's 5-bit
/// piece field (bits 16..20), or [`PIECE_TO_LEN`] for a field no move
/// constructor produces — the reference `PieceType` codes `0` and `15`, which
/// [`Move::moved_piece_after`] rejects. The sentinel puts the index
/// [`piece_to_index`] forms out of range, so that a malformed move still
/// panics there rather than reading a wrong entry.
static PIECE_BASE_OF_FIELD: [u16; 32] = {
    // Reference `PieceType` code (the field's low 4 bits) to this port's
    // `(PieceKind::index, promoted)`; the move encoding documents the codes.
    const REF_KIND: [Option<(usize, bool)>; 16] = [
        None,             // 0  NO_PIECE_TYPE
        Some((0, false)), // 1  PAWN
        Some((1, false)), // 2  LANCE
        Some((2, false)), // 3  KNIGHT
        Some((3, false)), // 4  SILVER
        Some((5, false)), // 5  BISHOP
        Some((6, false)), // 6  ROOK
        Some((4, false)), // 7  GOLD
        Some((7, false)), // 8  KING
        Some((0, true)),  // 9  PRO_PAWN
        Some((1, true)),  // 10 PRO_LANCE
        Some((2, true)),  // 11 PRO_KNIGHT
        Some((3, true)),  // 12 PRO_SILVER
        Some((5, true)),  // 13 HORSE
        Some((6, true)),  // 14 DRAGON
        None,             // 15 never on a move
    ];
    let mut t = [PIECE_TO_LEN as u16; 32];
    let mut field = 0;
    while field < 32 {
        if let Some((kind, promoted)) = REF_KIND[field & 0x0F] {
            let white = field & 0x10 != 0;
            // `piece_code`, spelled out for a `const` context.
            let code = kind + if promoted { 8 } else { 0 } + if white { 16 } else { 0 };
            t[field] = (code * SQ_NB) as u16;
        }
        field += 1;
    }
    t
};

/// The `[pc][to]` index of `m` within a [`PIECE_TO_LEN`]-entry plane, `pc`
/// being [`Move::moved_piece_after`] — the one index that every continuation
/// plane and the pawn-history slot a quiet's score reads share, so that it is
/// computed once per move rather than once per table.
///
/// The result is `< PIECE_TO_LEN` on every path that returns: the assert below
/// is what lets the plane reads that follow drop their own bounds checks, and
/// it fires on a malformed piece field just as `moved_piece_after` would.
#[inline(always)]
pub fn piece_to_index(m: Move) -> usize {
    let to = m.to_sq().index() as usize;
    let base = PIECE_BASE_OF_FIELD[((m.to_bits() >> 16) & 0x1F) as usize] as usize;
    let i = base + to;
    assert!(i < PIECE_TO_LEN, "piece_to_index: malformed move data");
    i
}

/// The `move.raw()` index of `m` within a [`MOVE16_NB`]-entry row: always in
/// range, being a 16-bit value.
#[inline(always)]
pub fn move16_index(m: Move) -> usize {
    m.move16() as usize
}

/// Dense index for a captured piece's *type*, collapsing colour but keeping the
/// promoted distinction. Index `0` is reserved for an empty target, as the
/// reference's `type_of(NO_PIECE) == 0` is: the main search reads that slot for
/// a non-capturing check.
fn captured_code(p: Piece) -> usize {
    1 + p.kind.index() + if p.promoted { 8 } else { 0 }
}

/// `captureHistory[pc][to][type_of(captured)]` — the capture-ordering bonus for
/// "moved piece `pc` captures a `captured`-type piece on square `to`".
///
/// Rijin's build (`ENG_YP2`, YaneuraOu 10 / Stockfish) splits each `[pc][to]` entry in two by
/// whether the other side attacks `to`: `[pc][to][attacked][type_of(captured)]`. Every other
/// build has one slot there and ignores the flag.
pub struct CapturePieceToHistory {
    table: LargePageArray<i16>,
}

/// Slots of the `attacked` dimension: two in Rijin's build, one in every other.
const ATTACKED_NB: usize = if crate::tune::RIJIN_OR_V10 { 2 } else { 1 };

impl Default for CapturePieceToHistory {
    fn default() -> Self {
        Self {
            table: LargePageArray::zeroed(PIECE_NB * SQ_NB * ATTACKED_NB * CAPTURED_NB),
        }
    }
}

impl CapturePieceToHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-742`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    /// The whole table, for tests comparing a reset table against a fresh one.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> &[i16] {
        &self.table
    }

    #[inline(always)]
    fn base(moved: Piece, to: Square, attacked: bool) -> usize {
        ((piece_code(moved) * SQ_NB + to.index() as usize) * ATTACKED_NB
            + (attacked as usize & (ATTACKED_NB - 1)))
            * CAPTURED_NB
    }

    fn index(moved: Piece, to: Square, attacked: bool, captured: Piece) -> usize {
        Self::base(moved, to, attacked) + captured_code(captured)
    }

    /// The bonus for `moved` capturing `captured` on `to`.
    pub fn get(&self, moved: Piece, to: Square, captured: Piece) -> i32 {
        self.get_at(moved, to, false, captured)
    }

    /// [`Self::get`] in the slot for whether `to` is attacked (Rijin's build; ignored in the
    /// others).
    pub fn get_at(&self, moved: Piece, to: Square, attacked: bool, captured: Piece) -> i32 {
        self.table[Self::index(moved, to, attacked, captured)] as i32
    }

    /// The entry for `moved` moving to an **empty** `to` — the index-`0` victim
    /// slot the main search reads for a non-capturing check.
    pub fn get_empty(&self, moved: Piece, to: Square) -> i32 {
        self.get_empty_at(moved, to, false)
    }

    /// [`Self::get_empty`] in the slot for whether `to` is attacked.
    pub fn get_empty_at(&self, moved: Piece, to: Square, attacked: bool) -> i32 {
        self.table[Self::base(moved, to, attacked)] as i32
    }

    /// Gravity-update the entry for `moved` capturing `captured` on `to`.
    pub fn update(&mut self, moved: Piece, to: Square, captured: Piece, bonus: i32) {
        self.update_at(moved, to, false, captured, bonus);
    }

    /// [`Self::update`] in the slot for whether `to` is attacked.
    pub fn update_at(
        &mut self,
        moved: Piece,
        to: Square,
        attacked: bool,
        captured: Piece,
        bonus: i32,
    ) {
        let i = Self::index(moved, to, attacked, captured);
        self.table[i] = apply_gravity(self.table[i], bonus, CAPTURE_HISTORY_D);
    }
}

/// `mainHistory[us][move]` — the butterfly quiet-move history for the side to
/// move, indexed by the low 16 bits of the packed move, which encode exactly
/// the pair the reference's `move.raw()` uses.
pub struct ButterflyHistory {
    table: LargePageArray<i16>,
}

impl Default for ButterflyHistory {
    fn default() -> Self {
        Self {
            table: LargePageArray::zeroed(Color::COUNT * (1 << 16)),
        }
    }
}

impl ButterflyHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `0`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    /// The whole table, for tests comparing a reset table against a fresh one.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> &[i16] {
        &self.table
    }

    /// Scale every entry by `num / den`, truncating toward zero.
    pub fn scale(&mut self, num: i32, den: i32) {
        self.table
            .iter_mut()
            .for_each(|e| *e = (*e as i32 * num / den) as i16);
    }

    fn index(us: Color, m: Move) -> usize {
        us.index() * (1 << 16) + (m.to_bits() & 0xFFFF) as usize
    }

    /// The quiet-move history for `m` played by `us`.
    pub fn get(&self, us: Color, m: Move) -> i32 {
        self.table[Self::index(us, m)] as i32
    }

    /// The whole `mainHistory[us]` row, indexed by [`move16_index`]. Bounds are
    /// settled here once, so that a caller scoring many moves for the same side
    /// reads each entry without a further check.
    pub fn row(&self, us: Color) -> &[i16; MOVE16_NB] {
        let base = us.index() * MOVE16_NB;
        self.table[base..base + MOVE16_NB]
            .try_into()
            .expect("a range of MOVE16_NB entries")
    }

    /// Gravity-update `mainHistory[us][move.raw16]`.
    pub fn update(&mut self, us: Color, m: Move, bonus: i32) {
        let i = Self::index(us, m);
        self.table[i] = apply_gravity(self.table[i], bonus, MAIN_HISTORY_D);
    }
}

/// `PieceToHistory[pc][to]` — one continuation-history plane.
pub struct PieceToHistory {
    table: Box<[i16]>,
}

impl Default for PieceToHistory {
    fn default() -> Self {
        Self {
            table: vec![0i16; PIECE_NB * SQ_NB].into_boxed_slice(),
        }
    }
}

impl PieceToHistory {
    /// A fresh, zero-filled plane.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-586`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    fn index(pc: Piece, to: Square) -> usize {
        piece_code(pc) * SQ_NB + to.index() as usize
    }

    /// The continuation bonus for piece `pc` moving to `to`.
    pub fn get(&self, pc: Piece, to: Square) -> i32 {
        self.table[Self::index(pc, to)] as i32
    }

    /// Gravity-update the `[pc][to]` continuation entry.
    pub fn update(&mut self, pc: Piece, to: Square, bonus: i32) {
        let i = Self::index(pc, to);
        self.table[i] = apply_gravity(self.table[i], bonus, CONTINUATION_HISTORY_D);
    }
}

/// `lowPlyHistory[ply][move]` — the near-root quiet bonus, re-filled per `go`
/// as the reference does. Indexed like [`ButterflyHistory`] but with a ply axis
/// instead of a colour one.
pub struct LowPlyHistory {
    table: LargePageArray<i16>,
}

impl Default for LowPlyHistory {
    fn default() -> Self {
        Self {
            table: LargePageArray::zeroed(LOW_PLY_HISTORY_SIZE * (1 << 16)),
        }
    }
}

impl LowPlyHistory {
    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `102`.
    pub fn fill(&mut self, v: i16) {
        self.table.iter_mut().for_each(|e| *e = v);
    }

    /// The whole table, for tests comparing a reset table against a fresh one.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> &[i16] {
        &self.table
    }

    fn index(ply: usize, m: Move) -> usize {
        ply * (1 << 16) + (m.to_bits() & 0xFFFF) as usize
    }

    /// The near-root bonus for `m` at `ply`. The caller guarantees
    /// `ply < LOW_PLY_HISTORY_SIZE`.
    pub fn get(&self, ply: usize, m: Move) -> i32 {
        self.table[Self::index(ply, m)] as i32
    }

    /// The whole `lowPlyHistory[ply]` row, indexed by [`move16_index`]. Panics
    /// unless `ply < LOW_PLY_HISTORY_SIZE`.
    pub fn row(&self, ply: usize) -> &[i16; MOVE16_NB] {
        let base = ply * MOVE16_NB;
        self.table[base..base + MOVE16_NB]
            .try_into()
            .expect("a range of MOVE16_NB entries")
    }

    /// Gravity-update `lowPlyHistory[ply][move.raw16]`. The caller guarantees
    /// `ply < LOW_PLY_HISTORY_SIZE`.
    pub fn update(&mut self, ply: usize, m: Move, bonus: i32) {
        let i = Self::index(ply, m);
        self.table[i] = apply_gravity(self.table[i], bonus, LOW_PLY_HISTORY_D);
    }
}

/// The four correction channels of a `CorrectionBundle`. Each
/// unified-correction slot holds one `i16` per channel, per side to move.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CorrChannel {
    /// By color and pawn structure (`pawn_key`-keyed slot).
    Pawn = 0,
    /// By color and minor-piece positions (`minor_piece_key`-keyed slot).
    Minor = 1,
    /// By White non-pawn positions (`non_pawn_key(WHITE)`-keyed slot).
    NonPawnWhite = 2,
    /// By Black non-pawn positions (`non_pawn_key(BLACK)`-keyed slot).
    NonPawnBlack = 3,
}

impl CorrChannel {
    const COUNT: usize = 4;
    fn index(self) -> usize {
        self as usize
    }
}

/// Reference `clear()` init values of the shared tables: correction entries
/// `-5`, pawn entries `-1338`, continuation entries `-586`.
const CORRECTION_INIT: i16 = crate::tune::T.init_corr;
const PAWN_INIT: i16 = crate::tune::T.init_pawn;
const CONTINUATION_INIT: i16 = crate::tune::T.init_cont;

/// [`apply_gravity`] on an atomic entry: a plain relaxed load-modify-store
/// rather than a CAS loop, because the reference leaves its read-modify-write
/// unguarded too. **Two threads updating the same entry can lose one update**,
/// which is accepted by design — the histories are a heuristic — so this port
/// matches it rather than tightening it.
fn apply_gravity_atomic(cell: &AtomicI16, bonus: i32, d: i32) {
    debug_assert!(d > 0);
    let clamped = bonus.clamp(-d, d);
    let val = cell.load(Ordering::Relaxed) as i32;
    let updated = val + clamped - val * clamped.abs() / d;
    debug_assert!(updated.abs() <= d, "gravity result {updated} exceeds D={d}");
    cell.store(updated as i16, Ordering::Relaxed);
}

/// Number of `i16` channels a correction slot holds: one [`CorrChannel`] per
/// side to move.
const CORR_SLOT_LEN: usize = Color::COUNT * CorrChannel::COUNT;
/// Number of `i16` entries a pawn-history slot holds (`[pc][to]`).
const PAWN_SLOT_LEN: usize = PIECE_NB * SQ_NB;

/// The reference `SharedHistories`: the unified correction history, the pawn
/// history and the continuation history, **shared between the worker threads
/// of one NUMA node**. The correction and pawn tables are sized by that node's
/// thread count, so that a larger node gets a proportionally larger,
/// less-contended table; the continuation table has a fixed shape.
///
/// `thread_count` must be a non-zero power of two, which is what makes slot
/// selection a single mask over the full 64-bit key.
pub struct SharedHistories {
    /// The node's thread count, the slot multiplier of both tables.
    thread_count: usize,
    /// Correction table, flat over `[slot][color][channel]`.
    correction: LargePageArray<AtomicI16>,
    /// `correctionHistory.get_size() - 1` — the correction slot mask.
    corr_mask: usize,
    /// Pawn table, flat over `[plane][pc][to]`.
    pawn: LargePageArray<AtomicI16>,
    /// `pawnHistory.get_size() - 1` — the pawn slot mask.
    pawn_mask: usize,
    /// `continuationHistory[in_check][capture][pc][to]` planes.
    continuation: ContinuationHistory,
}

// 10.00beta reserves key bit zero for the side to move. History tables
// index the remaining bits and handle colour separately.
fn history_index(key: u64) -> usize {
    (key >> crate::tune::YO10 as u32) as usize
}

impl SharedHistories {
    /// Build the shared tables for a node of `thread_count` workers, applying
    /// the reference `clear()` init. `thread_count` must be a non-zero power of
    /// two, as the reference asserts.
    ///
    /// The allocation **and** the initial fill run here, so that calling this
    /// inside a node-bound thread first-touches every page on that node.
    pub fn new(thread_count: usize) -> Self {
        assert!(
            thread_count.is_power_of_two() && thread_count != 0,
            "SharedHistories thread_count must be a non-zero power of two, got {thread_count}"
        );
        let corr_slots = thread_count * CORRHIST_BASE_SIZE;
        let pawn_slots = thread_count * PAWN_HISTORY_BASE_SIZE;
        let out = Self {
            thread_count,
            correction: LargePageArray::zeroed(corr_slots * CORR_SLOT_LEN),
            corr_mask: corr_slots - 1,
            pawn: LargePageArray::zeroed(pawn_slots * PAWN_SLOT_LEN),
            pawn_mask: pawn_slots - 1,
            continuation: ContinuationHistory::new(),
        };
        // Every fill runs here, so that every page is first-touched on the node.
        out.clear();
        out
    }

    /// Reset every table in place to the reference `clear()` init — correction
    /// `-5`, pawn `-1338`, continuation `-586` — the state [`Self::new`] builds.
    /// A new game reuses the node's tables this way, their pages staying where
    /// they were first touched.
    pub fn clear(&self) {
        self.fill_correction(CORRECTION_INIT);
        self.fill_pawn(PAWN_INIT);
        self.continuation.fill(CONTINUATION_INIT);
    }

    /// The node's thread count (the slot multiplier).
    pub fn thread_count(&self) -> usize {
        self.thread_count
    }

    /// Number of correction slots.
    pub fn correction_slots(&self) -> usize {
        self.corr_mask + 1
    }

    /// Number of pawn slots.
    pub fn pawn_slots(&self) -> usize {
        self.pawn_mask + 1
    }

    /// The node's continuation history.
    pub fn continuation(&self) -> &ContinuationHistory {
        &self.continuation
    }

    /// Overwrite every correction entry with `v`.
    pub fn fill_correction(&self, v: i16) {
        for e in self.correction.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// Overwrite every pawn entry with `v`.
    pub fn fill_pawn(&self, v: i16) {
        for e in self.pawn.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// Snapshots of the tables, for tests comparing a reset set against a fresh
    /// one.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> (Vec<i16>, Vec<i16>, Vec<i16>) {
        let load = |t: &[AtomicI16]| t.iter().map(|e| e.load(Ordering::Relaxed)).collect();
        (
            load(&self.correction),
            load(&self.pawn),
            load(&self.continuation.table),
        )
    }

    /// Flat index of the `channel` entry for side-to-move `color` in the slot
    /// keyed by `key`: `slot = key & corr_mask`, then `[color][channel]`.
    fn corr_index(&self, key: u64, color: Color, channel: CorrChannel) -> usize {
        let slot = history_index(key) & self.corr_mask;
        (slot * Color::COUNT + color.index()) * CorrChannel::COUNT + channel.index()
    }

    /// The `channel` correction value for side-to-move `color` in the slot keyed
    /// by `key`.
    pub fn correction_get(&self, key: u64, color: Color, channel: CorrChannel) -> i32 {
        self.correction[self.corr_index(key, color, channel)].load(Ordering::Relaxed) as i32
    }

    /// Software-prefetch the correction slot keyed by `key` for side-to-move
    /// `color`. The four channels of one `[color]` row are adjacent `i16`s, so
    /// one hint covers whichever channel is read. A pure hardware hint with no
    /// architectural effect, so it cannot change any search result.
    #[inline]
    pub fn correction_prefetch(&self, key: u64, color: Color) {
        #[cfg(target_arch = "x86_64")]
        {
            // The checked index keeps the hinted address inside the table.
            let entry = &self.correction[self.corr_index(key, color, CorrChannel::Pawn)];
            // SAFETY: `_mm_prefetch` is a hint that neither reads nor writes
            // the pointed-to memory in any observable way and cannot fault, and
            // `entry` is a live, in-bounds element of the table.
            unsafe {
                use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                _mm_prefetch::<_MM_HINT_T0>(entry as *const AtomicI16 as *const i8);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (key, color);
        }
    }

    /// Gravity-update the `channel` entry for side-to-move `color` in the slot
    /// keyed by `key`.
    pub fn correction_update(&self, key: u64, color: Color, channel: CorrChannel, bonus: i32) {
        apply_gravity_atomic(
            &self.correction[self.corr_index(key, color, channel)],
            bonus,
            CORRECTION_HISTORY_D,
        );
    }

    /// Flat index of the `[pc][to]` entry in the plane keyed by `pawn_key`:
    /// `plane = pawn_key & pawn_mask`, then `[pc][to]`.
    fn pawn_index(&self, pawn_key: u64, pc: Piece, to: Square) -> usize {
        let plane = history_index(pawn_key) & self.pawn_mask;
        (plane * PIECE_NB + piece_code(pc)) * SQ_NB + to.index() as usize
    }

    /// The pawn-structure bonus for piece `pc` moving to `to` in the plane keyed
    /// by `pawn_key`.
    pub fn pawn_get(&self, pawn_key: u64, pc: Piece, to: Square) -> i32 {
        self.pawn[self.pawn_index(pawn_key, pc, to)].load(Ordering::Relaxed) as i32
    }

    /// The whole `[pc][to]` slot keyed by `pawn_key`, indexed by
    /// [`piece_to_index`] — `pawn_get` for every move of one position, with the
    /// slot selected and bounds-checked once.
    pub fn pawn_plane(&self, pawn_key: u64) -> &[AtomicI16; PIECE_TO_LEN] {
        let base = (history_index(pawn_key) & self.pawn_mask) * PAWN_SLOT_LEN;
        self.pawn[base..base + PIECE_TO_LEN]
            .try_into()
            .expect("a range of PIECE_TO_LEN entries")
    }

    /// Gravity-update the `[pc][to]` entry in the plane keyed by `pawn_key`.
    pub fn pawn_update(&self, pawn_key: u64, pc: Piece, to: Square, bonus: i32) {
        apply_gravity_atomic(
            &self.pawn[self.pawn_index(pawn_key, pc, to)],
            bonus,
            PAWN_HISTORY_D,
        );
    }
}

/// `CorrectionHistory<Continuation>`: a `[pc][to]` table whose every cell is
/// itself a `[pc][to]` table. The outer pair selects a *plane*, the inner
/// indexes within it, and [`Self::SENTINEL_PLANE`] is the reference's default
/// for pre-root search-stack cells.
pub struct ContinuationCorrectionHistory {
    /// Flat over `[plane][inner_pc][inner_to]`, with the inner dimensions fixed
    /// so that each access carries a compile-time length.
    table: LargePageBox<[[[i16; SQ_NB]; PIECE_NB]; ContinuationCorrectionHistory::NUM_PLANES]>,
}

impl Default for ContinuationCorrectionHistory {
    fn default() -> Self {
        Self {
            table: LargePageBox::zeroed(),
        }
    }
}

impl ContinuationCorrectionHistory {
    /// Number of outer planes.
    const NUM_PLANES: usize = PIECE_NB * SQ_NB;
    /// The `[NO_PIECE][0]` sentinel plane, which this port's dense piece
    /// encoding places at index `0`.
    pub const SENTINEL_PLANE: usize = 0;

    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `6`.
    pub fn fill(&mut self, v: i16) {
        self.table
            .iter_mut()
            .flatten()
            .flatten()
            .for_each(|e| *e = v);
    }

    /// The whole table flattened, for tests comparing a reset table against a
    /// fresh one.
    #[cfg(test)]
    pub(crate) fn raw(&self) -> &[i16] {
        self.table[..].as_flattened().as_flattened()
    }

    /// The plane index selected by the outer `[pc][to]`.
    pub fn plane_index(pc: Piece, to: Square) -> usize {
        piece_code(pc) * SQ_NB + to.index() as usize
    }

    /// The inner `[pc][to]` value in `plane`.
    pub fn get_at(&self, plane: usize, pc: Piece, to: Square) -> i32 {
        self.table[plane][piece_code(pc)][to.index() as usize] as i32
    }

    /// Issue an L1 prefetch hint for `table[plane][pc][to]` (`ENG_HISTPF`).
    #[inline]
    pub fn prefetch_at(&self, plane: usize, pc: Piece, to: Square) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let ptr = &self.table[plane][piece_code(pc)][to.index() as usize] as *const i16;
            // SAFETY: non-faulting hint to a valid table element.
            unsafe { _mm_prefetch(ptr.cast::<i8>(), _MM_HINT_T0) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (plane, pc, to);
    }

    /// Gravity-update the inner `[pc][to]` entry in `plane`.
    pub fn update_at(&mut self, plane: usize, pc: Piece, to: Square, bonus: i32) {
        let cell = &mut self.table[plane][piece_code(pc)][to.index() as usize];
        *cell = apply_gravity(*cell, bonus, CORRECTION_HISTORY_D);
    }
}

/// The `continuationHistory`: planes keyed by `(in_check, capture,
/// moved_piece, to)`, each a `[pc][to]` plane. A search stack cell points at
/// one such plane, and the update primitives write the current move's
/// `[pc][to]` within it.
///
/// It lives in [`SharedHistories`], so its entries are atomic and its methods
/// take `&self`; updates race exactly as `apply_gravity_atomic` describes.
pub struct ContinuationHistory {
    /// Flat over `[plane][inner_pc][inner_to]`.
    table: LargePageArray<AtomicI16>,
}

impl Default for ContinuationHistory {
    fn default() -> Self {
        Self {
            table: LargePageArray::zeroed(Self::NUM_PLANES * Self::PLANE_LEN),
        }
    }
}

impl ContinuationHistory {
    /// Entries per plane.
    const PLANE_LEN: usize = PIECE_NB * SQ_NB;
    /// Plane count, over `[in_check][capture][pc][to]`.
    const NUM_PLANES: usize = 2 * 2 * PIECE_NB * SQ_NB;

    /// A fresh, zero-filled table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Overwrite every entry with `v`; the reference's init is `-586`.
    pub fn fill(&self, v: i16) {
        for e in self.table.iter() {
            e.store(v, Ordering::Relaxed);
        }
    }

    /// The plane index selected by `(in_check, capture, pc, to)`.
    pub fn plane_index(in_check: bool, capture: bool, pc: Piece, to: Square) -> usize {
        let ic = in_check as usize;
        let cap = capture as usize;
        ((ic * 2 + cap) * PIECE_NB + piece_code(pc)) * SQ_NB + to.index() as usize
    }

    fn cell(plane: usize, pc: Piece, to: Square) -> usize {
        plane * Self::PLANE_LEN + piece_code(pc) * SQ_NB + to.index() as usize
    }

    /// The inner `[pc][to]` value in `plane`.
    pub fn get_at(&self, plane: usize, pc: Piece, to: Square) -> i32 {
        self.table[Self::cell(plane, pc, to)].load(Ordering::Relaxed) as i32
    }

    /// The whole of `plane`, indexed by [`piece_to_index`]: `get_at` for every
    /// move of one node, with the plane bounds-checked once.
    pub fn plane(&self, plane: usize) -> &[AtomicI16; PIECE_TO_LEN] {
        let base = plane * Self::PLANE_LEN;
        self.table[base..base + Self::PLANE_LEN]
            .try_into()
            .expect("a range of PLANE_LEN entries")
    }

    /// Gravity-update the inner `[pc][to]` entry in `plane`.
    pub fn update_at(&self, plane: usize, pc: Piece, to: Square, bonus: i32) {
        apply_gravity_atomic(
            &self.table[Self::cell(plane, pc, to)],
            bonus,
            CONTINUATION_HISTORY_D,
        );
    }
}

/// `TTMoveHistory`: a single gravity entry.
#[derive(Default)]
pub struct TtMoveHistory {
    entry: i16,
}

impl TtMoveHistory {
    /// A fresh, zero entry.
    pub fn new() -> Self {
        Self {
            entry: if crate::tune::YO10 { -40 } else { 0 },
        }
    }

    /// The current value.
    pub fn get(&self) -> i32 {
        self.entry as i32
    }

    /// Gravity-update the entry.
    pub fn update(&mut self, bonus: i32) {
        self.entry = apply_gravity(self.entry, bonus, TT_MOVE_HISTORY_D);
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;

    /// [`piece_to_index`] is the `[piece_code(moved_piece_after)][to]` index
    /// for every move a constructor produces, and panics wherever
    /// `moved_piece_after` does.
    #[test]
    fn piece_to_index_matches_moved_piece_after_for_every_field() {
        for field in 0u32..32 {
            let probe = Move::from_bits(field << 16);
            let Ok(pc) = std::panic::catch_unwind(|| probe.moved_piece_after()) else {
                // A field `moved_piece_after` rejects must be rejected here too.
                assert!(
                    std::panic::catch_unwind(|| piece_to_index(probe)).is_err(),
                    "field {field} must panic"
                );
                continue;
            };
            for to in 0..Square::COUNT as u32 {
                let m = Move::from_bits((field << 16) | to);
                assert_eq!(
                    piece_to_index(m),
                    piece_code(pc) * SQ_NB + to as usize,
                    "field {field} to {to}"
                );
            }
        }
    }

    /// The plane and row accessors read the same entries as the per-entry
    /// getters.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn plane_accessors_agree_with_getters() {
        use attic_state::PieceKind;
        let pc = Piece::promoted(PieceKind::Rook, Color::White).unwrap();
        let to = Square::new(2, 7).unwrap();
        let m = Move::make_promote(
            Square::new(2, 2).unwrap(),
            to,
            Piece::new(PieceKind::Rook, Color::White),
        );
        assert_eq!(m.moved_piece_after(), pc);
        let i = piece_to_index(m);

        let cont = ContinuationHistory::new();
        let plane = ContinuationHistory::plane_index(true, false, pc, to);
        cont.update_at(plane, pc, to, 1234);
        assert_eq!(
            cont.plane(plane)[i].load(Ordering::Relaxed) as i32,
            cont.get_at(plane, pc, to)
        );
        assert_ne!(cont.get_at(plane, pc, to), 0);

        let mut main = ButterflyHistory::new();
        main.update(Color::White, m, -777);
        assert_eq!(
            main.row(Color::White)[move16_index(m)] as i32,
            main.get(Color::White, m)
        );
        assert_ne!(main.get(Color::White, m), 0);

        let mut low = LowPlyHistory::new();
        low.update(LOW_PLY_HISTORY_SIZE - 1, m, 555);
        let row = low.row(LOW_PLY_HISTORY_SIZE - 1);
        assert_eq!(
            row[move16_index(m)] as i32,
            low.get(LOW_PLY_HISTORY_SIZE - 1, m)
        );

        let sh = SharedHistories::new(2);
        let key = 0xDEAD_BEEF_u64;
        sh.pawn_update(key, pc, to, 999);
        assert_eq!(
            sh.pawn_plane(key)[i].load(Ordering::Relaxed) as i32,
            sh.pawn_get(key, pc, to)
        );
        assert_ne!(sh.pawn_get(key, pc, to), PAWN_INIT as i32);
    }
}

#[cfg(test)]
mod shared_tests {
    use super::*;
    use attic_state::PieceKind;
    use std::sync::Arc;

    fn bp() -> Piece {
        Piece::new(PieceKind::Pawn, Color::Black)
    }
    fn to() -> Square {
        Square::new(4, 3).unwrap()
    }
    #[cfg_attr(feature = "p2nnue", allow(dead_code))]
    const CHANNELS: [CorrChannel; 4] = [
        CorrChannel::Pawn,
        CorrChannel::Minor,
        CorrChannel::NonPawnWhite,
        CorrChannel::NonPawnBlack,
    ];

    /// Table sizing scales the slot count by `thread_count` for both tables.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn sizing_scales_with_thread_count() {
        for &tc in &[1usize, 2, 4, 8] {
            let sh = SharedHistories::new(tc);
            assert_eq!(sh.thread_count(), tc);
            assert_eq!(sh.correction_slots(), tc * CORRHIST_BASE_SIZE);
            assert_eq!(sh.pawn_slots(), tc * PAWN_HISTORY_BASE_SIZE);
        }
    }

    /// threat32 correction history has 18 index bits: 2^17 slots x 2 side-to-move
    /// rows per thread (`CORRHIST_BASE_SIZE = 4 * UINT_16_HISTORY_SIZE`).
    #[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
    #[test]
    #[cfg_attr(miri, ignore)]
    fn threat32_correction_has_18_index_bits() {
        let sh = SharedHistories::new(1);
        assert_eq!(sh.correction_slots() * Color::COUNT, 1 << 18);
        let c = SharedHistories::new(2);
        assert_eq!(c.correction_slots() * Color::COUNT, 2 << 18);
    }

    /// The `thread_count` power-of-two assert.
    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_non_power_of_two() {
        let _ = SharedHistories::new(3);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn rejects_zero_thread_count() {
        let _ = SharedHistories::new(0);
    }

    /// Init values: pawn `-1338`, correction `-5`, continuation `-586`, across
    /// distinct slots.
    #[cfg_attr(
        any(feature = "rijin", feature = "yo10"),
        ignore = "pins the 9.96 tuning table; other versions have separate parity tests"
    )]
    #[test]
    #[cfg_attr(miri, ignore)]
    #[cfg(not(feature = "p2nnue"))]
    fn init_values() {
        let sh = SharedHistories::new(1);
        assert_eq!(sh.pawn_get(0, bp(), to()), -1338);
        assert_eq!(sh.pawn_get(0xFFFF, bp(), to()), -1338);
        let last_plane = ContinuationHistory::plane_index(true, true, bp(), to());
        assert_eq!(sh.continuation().get_at(0, bp(), to()), -586);
        assert_eq!(sh.continuation().get_at(last_plane, bp(), to()), -586);
        for &color in &[Color::Black, Color::White] {
            for &ch in &CHANNELS {
                assert_eq!(sh.correction_get(0, color, ch), -5);
                assert_eq!(sh.correction_get(0xFFFF, color, ch), -5);
            }
        }
    }

    /// Two pawn keys equal mod the base size but differing above it must alias
    /// at one thread and separate at two.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn pawn_mask_widens_with_thread_count() {
        let key_a = 0u64;
        let key_b = (PAWN_HISTORY_BASE_SIZE as u64) << crate::tune::YO10 as u32; // 8192: equal mod 8192, differ mod 16384

        let one = SharedHistories::new(1);
        let b_before = one.pawn_get(key_b, bp(), to());
        one.pawn_update(key_a, bp(), to(), 1_000_000);
        assert_ne!(
            one.pawn_get(key_b, bp(), to()),
            b_before,
            "thread_count 1: keys 0 and 8192 must share one plane"
        );

        let two = SharedHistories::new(2);
        let b_before = two.pawn_get(key_b, bp(), to());
        two.pawn_update(key_a, bp(), to(), 1_000_000);
        assert_ne!(
            two.pawn_get(key_a, bp(), to()),
            b_before,
            "thread_count 2: the updated plane still moved"
        );
        assert_eq!(
            two.pawn_get(key_b, bp(), to()),
            b_before,
            "thread_count 2: keys 0 and 8192 must be in distinct planes"
        );
    }

    /// The same widening for the correction table.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn correction_mask_widens_with_thread_count() {
        let key_a = 0u64;
        let key_b = (CORRHIST_BASE_SIZE as u64) << crate::tune::YO10 as u32; // one base size of slots

        let one = SharedHistories::new(1);
        let b_before = one.correction_get(key_b, Color::Black, CorrChannel::Pawn);
        one.correction_update(key_a, Color::Black, CorrChannel::Pawn, 1_000_000);
        assert_ne!(
            one.correction_get(key_b, Color::Black, CorrChannel::Pawn),
            b_before,
            "thread_count 1: correction keys 0 and one base size apart share a slot"
        );

        let two = SharedHistories::new(2);
        let b_before = two.correction_get(key_b, Color::Black, CorrChannel::Pawn);
        two.correction_update(key_a, Color::Black, CorrChannel::Pawn, 1_000_000);
        assert_ne!(
            two.correction_get(key_a, Color::Black, CorrChannel::Pawn),
            b_before
        );
        assert_eq!(
            two.correction_get(key_b, Color::Black, CorrChannel::Pawn),
            b_before,
            "thread_count 2: correction keys 0 and one base size apart are in distinct slots"
        );
    }

    /// Two threads racing the unguarded load-modify-store on one entry are free
    /// of undefined behaviour (miri's race detector checks this; the full
    /// tables are too large for it), and the entry stays within `[-D, D]`.
    #[test]
    fn racing_gravity_updates_are_data_race_free() {
        let cell = Arc::new(AtomicI16::new(-523));
        let handles: Vec<_> = (0..2)
            .map(|t| {
                let cell = Arc::clone(&cell);
                std::thread::spawn(move || {
                    for i in 0..50i32 {
                        let bonus = if (i + t) % 2 == 0 { 9000 } else { -7000 };
                        apply_gravity_atomic(&cell, bonus, CONTINUATION_HISTORY_D);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("update thread must not panic");
        }
        let v = cell.load(Ordering::Relaxed) as i32;
        assert!(v.abs() <= CONTINUATION_HISTORY_D, "value {v} exceeds D");
    }

    /// Atomicity smoke: two threads hammering the same entry with `<<` terminates
    /// and leaves a value within `[-D, D]` (the reference accepts lost updates but
    /// the gravity bound always holds —).
    #[test]
    #[cfg_attr(miri, ignore)]
    fn concurrent_updates_terminate_within_limit() {
        let sh = Arc::new(SharedHistories::new(2));
        let key = 12_345u64;
        let handles: Vec<_> = (0..2)
            .map(|t| {
                let sh = Arc::clone(&sh);
                std::thread::spawn(move || {
                    for i in 0..20_000i32 {
                        let bonus = if (i + t) % 2 == 0 { 5000 } else { -5000 };
                        sh.pawn_update(key, bp(), to(), bonus);
                        sh.correction_update(key, Color::White, CorrChannel::Minor, bonus);
                        sh.continuation().update_at(7, bp(), to(), bonus);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("update thread must not panic");
        }
        let pv = sh.pawn_get(key, bp(), to());
        assert!(pv.abs() <= PAWN_HISTORY_D, "pawn value {pv} exceeds D");
        let cv = sh.correction_get(key, Color::White, CorrChannel::Minor);
        assert!(
            cv.abs() <= CORRECTION_HISTORY_D,
            "correction value {cv} exceeds D"
        );
        let nv = sh.continuation().get_at(7, bp(), to());
        assert!(
            nv.abs() <= CONTINUATION_HISTORY_D,
            "continuation value {nv} exceeds D"
        );
    }
}
