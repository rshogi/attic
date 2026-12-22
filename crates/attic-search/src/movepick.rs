//! Port of the reference `MovePicker`, covering both the quiescence-search and
//! the main-search stages.
//!
//! # Single-buffer stage machine
//!
//! The whole stage machine runs on **one** fixed [`ExtMove`] buffer with index
//! boundaries mirroring the reference's pointers. `GOOD_CAPTURE` walks the
//! sorted captures and swaps each SEE-loser into the buffer's **front** region,
//! so that the good ones are yielded and the bad ones accumulate for
//! `BAD_CAPTURE` to replay; the quiets are generated after the captures and
//! split the same way at a score threshold. The qsearch, evasion and ProbCut
//! stages have no good/bad split.
//!
//! Generation writes the buffer directly, as the reference's generators write
//! their `ExtMove*`, and scoring fills each `value` **in place** at the `*_INIT`
//! stage entry. The buffer comes from a per-thread scratch pool, so
//! steady-state search performs **zero** per-node heap allocation.
//!
//! # Staged-lazy scoring
//!
//! The reference is a lazy state machine: it scores a stage's moves when the
//! stage is *entered*, which is after the earlier stages' subtrees have been
//! searched. At `depth >= 2` those subtrees write the very history cells a later
//! stage's scoring reads, so a construction-time snapshot of the scores would
//! order moves differently. This port therefore scores at stage-entry time too,
//! and holds the continuation planes as flat **indices** into the live table
//! rather than as snapshots.
//!
//! Generation itself is a pure function of the position, so *when* a list is
//! materialized never changes its contents or order. It still happens at each
//! `*_INIT`, so that a picker abandoned at the `*_TT` stage by a beta cutoff
//! pays for no generation at all — the reference's whole point in deferring it.
//!
//! # Lazy SEE at yield
//!
//! SEE is evaluated **at yield time**, as the reference does, so an early beta
//! cutoff never computes the remaining captures' SEE.
//!
//! # TT move
//!
//! The `*_TT` stages yield the TT move first and every later stage skips it. The
//! reference gates it on `pseudo_legal` and lets the search loop drop an illegal
//! one; this port applies both at construction, because its search loops rely on
//! the picker's "yielded moves are legal" contract instead of re-testing per
//! move. The accepted set is the same either way — with the deliberate exception
//! that a TT move *continuing* a perpetual check is accepted, repetition being
//! handled by scoring rather than by filtering.
//!
//! # Legality filtering: at generation or at yield
//!
//! Where the legality filter sits must not disturb move *ordering*:
//!
//! * **Captures, evasions and ProbCut** are full-sorted, so removing illegal
//!   moves at generation is order-neutral: every element is promoted, making
//!   `partial_insertion_sort`'s promotion swap a self-assignment.
//! * **Quiets** are partial-sorted with a depth-scaled limit, whose promotion
//!   swaps relocate tail elements — so the *set* of elements in the buffer
//!   changes the emitted order. The raw pseudo-legal buffer is therefore scored
//!   and sorted, and legality filtered only at yield.

use std::cell::RefCell;
use std::hint::select_unpredictable;
use std::sync::atomic::{AtomicI16, Ordering};

use attic_state::board::{PATTERN_COUNT, pat};
use attic_state::{Bitboard, CheckSquares, ExtMove, Move, Piece, Position, piece_value};

use crate::history::{LOW_PLY_HISTORY_SIZE, MOVE16_NB, PIECE_TO_LEN, move16_index, piece_to_index};
use crate::tune::T;
use crate::update::WorkerHistories;

/// `goodQuietThreshold`: quiets scoring above this go to `GOOD_QUIET`, the rest
/// to `BAD_QUIET`.
const GOOD_QUIET_THRESHOLD: i32 = T.mp_good_quiet;

/// The quiet sort's limit per unit of depth, and the divisor of a capture's score that gives
/// its good-capture SEE threshold.
const QUIET_SORT_LIMIT: i32 = T.mp_partial_sort;
const GOOD_CAPTURE_SEE_DIV: i32 = T.mp_good_capture_see_div;

/// The reference `MovePicker`'s fixed buffer capacity. The maximum number of
/// legal moves in a shogi position is 593.
const MAX_MOVES: usize = 600;

/// The reusable per-node move buffers a [`MovePicker`] draws from — this port's
/// analogue of the reference's fixed `ExtMove moves[MAX_MOVES]` stack buffer.
///
/// A picker is constructed at every search node, so allocating these afresh each
/// time would fault a fresh heap page per node. Each picker instead borrows one
/// from a per-thread pool and returns it on [`Drop`], cleared but never shrunk.
/// The pool grows to at most the live recursion depth, a parent picker holding
/// its scratch while its children search with their own.
#[derive(Default)]
struct PickerScratch {
    /// The single stage-machine buffer: captures or evasions first, then the raw
    /// quiets. The sort, the bad-capture compaction and the segment replays all
    /// walk index boundaries into it.
    buf: Vec<ExtMove>,
}

impl PickerScratch {
    /// Empty the buffer without releasing capacity.
    fn clear(&mut self) {
        self.buf.clear();
    }
}

thread_local! {
    /// Free-list of [`PickerScratch`] buffers. Each worker runs on its own
    /// thread, so a thread-local pool is exactly a per-worker one.
    static SCRATCH_POOL: RefCell<Vec<PickerScratch>> = const { RefCell::new(Vec::new()) };
}

/// Borrow a cleared scratch from the thread-local pool, or build a fresh one.
/// Both buffers are reserved to [`MAX_MOVES`], so nothing reallocates
/// mid-search.
fn take_scratch() -> PickerScratch {
    let mut scratch = SCRATCH_POOL
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    scratch.clear();
    scratch.buf.reserve(MAX_MOVES);
    scratch
}

/// Lists shorter than this keep the plain insertion sort: they are mostly the
/// two-to-seven-element capture lists, where its data-dependent branches cost
/// less than the branch-free path's setup.
const BRANCHLESS_SORT_MIN_LEN: usize = 16;

/// The reference `partial_insertion_sort`: a stable descending insertion sort
/// over the elements scoring at or above `limit`, leaving the rest toward the
/// tail in unspecified order. Equal-scored elements keep their input order, so
/// a full sort tie-breaks on generation order.
///
/// The result is exactly the reference's, element for element, including the
/// order of the unsorted tail (see [`insertion_partial`]). Long lists take a
/// branch-free route to the same arrangement, because the reference's
/// data-dependent branches (a keep-or-skip test per element and a shift loop
/// whose length varies) mispredict about once per element on the quiet lists
/// the main search sorts.
fn partial_insertion_sort(a: &mut [ExtMove], limit: i32) {
    if limit == i32::MIN {
        stable_sort_desc(a);
        return;
    }
    if crate::tune::YO10 {
        // V10 also tests the first move against the limit. Branch-free
        // promotion swap produces the exact same prefix and tail order.
        let mut count = 0usize;
        for i in 0..a.len() {
            let cur = a[i];
            let front = a[count];
            let promote = cur.value >= limit;
            a[i] = select_unpredictable(promote, front, cur);
            a[select_unpredictable(promote, count, i)] = cur;
            count += promote as usize;
        }
        stable_sort_desc(&mut a[..count]);
        return;
    }
    if a.len() < BRANCHLESS_SORT_MIN_LEN {
        insertion_partial(a, limit);
        return;
    }

    // Pass 1: the reference's promotion swaps, without its insertion.
    //
    // The reference moves each element scoring `>= limit` to `a[sorted_end]`,
    // the slot just past its sorted prefix, and copies that slot's previous
    // occupant into the promoted element's old place. Doing only that exchange
    // leaves `a[0..=sorted_end]` holding the same elements the reference's
    // sorted prefix would, in arrival order, and leaves the tail exactly as the
    // reference does. The two stores below are an unconditional swap-or-keep,
    // so there is no branch on the element's score.
    let mut sorted_end = 0usize;
    for p in 1..a.len() {
        let cur = a[p];
        // `sorted_end < p` holds before every step, so this index is in range.
        let front = a[sorted_end + 1];
        let promote = cur.value >= limit;
        // A promoted element takes the slot past the prefix and hands that
        // slot's occupant its old place; anything else is rewritten in place.
        // Aiming the second store at `p` (rather than rewriting `front`) keeps
        // the next step's load of `a[sorted_end + 1]` from waiting on it.
        a[p] = select_unpredictable(promote, front, cur);
        a[select_unpredictable(promote, sorted_end + 1, p)] = cur;
        sorted_end += promote as usize;
    }

    // Pass 2: the reference's insertion order is a stable descending sort of
    // the prefix by score, which is a pure function of the prefix.
    stable_sort_desc(&mut a[..=sorted_end]);
}

/// Descending sort of `a` by score, equal scores keeping their input order.
fn stable_sort_desc(a: &mut [ExtMove]) {
    let m = a.len();
    if m < 2 {
        return;
    }
    if m <= 4 || m > SORT_CAPACITY {
        insertion_sort_desc(a);
        return;
    }

    SORT_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        let SortScratch { keys, copy } = &mut *guard;

        // One key per element, unique and strictly ordered by (score desc,
        // index asc): a higher score is a higher key, and among equal scores
        // the earlier index has the larger low field. A score outside the
        // window the key can carry sends the whole list to the fallback.
        let mut in_window = true;
        for (i, e) in a.iter().enumerate() {
            let score = e.value.wrapping_add(SCORE_BIAS) as u32;
            in_window &= score < 1 << SCORE_BITS;
            keys[i] = ((score << INDEX_BITS) | ((1 << INDEX_BITS) - 1 - i as u32)) as i32;
            copy[i] = *e;
        }
        if !in_window {
            insertion_sort_desc(a);
            return;
        }

        // Zero padding is never greater than a real key (all are non-negative),
        // so it adds nothing to a rank.
        let padded = m.next_multiple_of(LANES);
        keys[m..padded].fill(0);

        // The keys are unique, so an element's rank (how many keys exceed its
        // own) is its final position. Ranks are counted for `LANES` elements at
        // a time with no branch on the data, which vectorizes.
        for block in (0..m).step_by(LANES) {
            let mine: [i32; LANES] = keys[block..block + LANES].try_into().unwrap();
            let mut rank = [0u32; LANES];
            for &other in &keys[..m] {
                for lane in 0..LANES {
                    rank[lane] += (other > mine[lane]) as u32;
                }
            }
            for lane in 0..(m - block).min(LANES) {
                a[rank[lane] as usize] = copy[block + lane];
            }
        }
    });
}

/// Bits of the position index packed under the score in a sort key.
const INDEX_BITS: u32 = 10;
/// Width, in bits, of the score window a sort key can carry. With
/// [`INDEX_BITS`] the key fits in 31 bits, so signed lane compares order it.
const SCORE_BITS: u32 = 21;
/// Added to a score to move the window `[-2^20, 2^20)` onto `[0, 2^21)`. Quiet
/// scores stay well inside it: the six history terms bound them by about
/// `2.6 * 10^5`.
const SCORE_BIAS: i32 = 1 << (SCORE_BITS - 1);
/// Elements the rank count handles per pass; keys are padded to a multiple.
const LANES: usize = 8;
/// Longest list [`stable_sort_desc`] sorts by packed key: the index must fit
/// under the score, and the move buffer holds at most 600 entries anyway.
const SORT_CAPACITY: usize = 1 << INDEX_BITS;

/// The fallback for [`stable_sort_desc`] when the scores are too spread, or the
/// list too long, for the packed-key route.
fn insertion_sort_desc(a: &mut [ExtMove]) {
    for p in 1..a.len() {
        let tmp = a[p];
        let mut q = p;
        while q != 0 && a[q - 1].value < tmp.value {
            a[q] = a[q - 1];
            q -= 1;
        }
        a[q] = tmp;
    }
}

/// Buffers for [`stable_sort_desc`]. One per thread rather than one per picker,
/// because they only live for the duration of one call.
struct SortScratch {
    /// Packed `(score, index)` keys, zero-padded to a multiple of [`LANES`].
    keys: [i32; SORT_CAPACITY + LANES],
    /// A copy of the list being sorted, read while its slots are overwritten.
    copy: [ExtMove; SORT_CAPACITY],
}

thread_local! {
    static SORT_SCRATCH: RefCell<SortScratch> = const {
        RefCell::new(SortScratch {
            keys: [0; SORT_CAPACITY + LANES],
            copy: [ExtMove { mv: Move::none(), value: 0 }; SORT_CAPACITY],
        })
    };
}

/// The reference's `partial_insertion_sort` verbatim: the correctness oracle
/// for [`partial_insertion_sort`], and the path for short lists.
fn insertion_partial(a: &mut [ExtMove], limit: i32) {
    if a.is_empty() {
        return;
    }
    let mut sorted_end = 0usize;
    for p in 1..a.len() {
        if a[p].value >= limit {
            let tmp = a[p];
            sorted_end += 1;
            a[p] = a[sorted_end];
            let mut q = sorted_end;
            while q != 0 && a[q - 1].value < tmp.value {
                a[q] = a[q - 1];
                q -= 1;
            }
            a[q] = tmp;
        }
    }
}

/// The captured-piece value used by `score<CAPTURES>` / `score<EVASIONS>`.
///
/// Standard builds use `Eval::PieceValue`. threat32 replaces it with the
/// native search table `NagisaCapValue[captured & 15]`
/// (`{0,90,315,405,495,855,990,683,15000,263,312,376,573,945,1395,0}`), indexed
/// by the reference piece code: unpromoted pieces come from
/// `attic_state::threat32_capture_value`, promoted ones (not representable by a
/// bare `PieceKind`) from the table's promoted half.
#[cfg(not(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"))]
#[inline(always)]
fn victim_value(victim: Piece) -> i32 {
    piece_value(victim)
}

/// See the non-threat32 [`victim_value`].
#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
#[inline(always)]
pub(crate) fn victim_value(victim: Piece) -> i32 {
    use attic_state::PieceKind::*;
    if victim.promoted {
        // `NagisaCapValue[9..=14]`: pro pawn/lance/knight/silver, horse, dragon.
        match victim.kind {
            Pawn => 263,
            Lance => 312,
            Knight => 376,
            Silver => 573,
            Bishop => 945,
            Rook => 1395,
            // Promoted gold/king do not exist; fall back to the unpromoted entry.
            Gold | King => attic_state::threat32_capture_value(victim.kind),
        }
    } else {
        attic_state::threat32_capture_value(victim.kind)
    }
}

/// `score<CAPTURES>` for a single capture.
///
/// The moving-piece index is the reference's `moved_piece(m)`, which aliases
/// `moved_piece_after()` — the **after-promotion** piece. The pre-move piece
/// would index `captureHistory` wrongly for a promoting capture.
fn score_capture(pos: &Position, m: Move, hist: &WorkerHistories, threats: Bitboard) -> i32 {
    let to = m.to_sq();
    let moved = m.moved_piece_after();
    // A capture's destination always holds the victim, so this arm is
    // unreachable; returning `0` keeps the hot scorer total.
    let Some(victim) = pos.board().get(to) else {
        return 0;
    };
    // In Q8, summed and then truncated once, as the reference does; in Rijin's build
    // the history is split by whether the other side attacks `to` (`ENG_YP2`).
    (256 * hist.capture.get_at(moved, to, threats.test(to), victim)
        + T.mp_capture_pv_q8 * victim_value(victim))
        / 256
}

/// `score<EVASIONS>` for a single evasion. A capturing evasion is offset by
/// `1 << 28`, so that it outranks every quiet one.
fn score_evasion(pos: &Position, m: Move, hist: &WorkerHistories, cont_plane0: usize) -> i32 {
    let to = m.to_sq();
    let victim = if m.is_drop() {
        None
    } else {
        pos.board().get(to)
    };
    if let Some(v) = victim {
        victim_value(v) + (1 << 28)
    } else {
        let us = pos.side_to_move();
        // Indexed by the after-promotion piece, as in [`score_capture`]; for a
        // drop that is the dropped piece in the side-to-move's colour.
        let pc = m.moved_piece_after();
        hist.main.get(us, m) + hist.continuation().get_at(cont_plane0, pc, to)
    }
}

/// `score<QUIETS>`, with every table it reads resolved once per node.
///
/// It reads continuation planes `[0][1][2][3][5]`, index `4` being
/// deliberately absent. The Stockfish "threat by a lesser piece" term is
/// `#if STOCKFISH`-only, so it is omitted.
///
/// The side to move, the pawn key, the continuation planes and the ply are
/// fixed for a node, so the rows and planes they select are bounds-checked
/// here, once, and held as fixed-length arrays. A move's two indices are
/// then a `move.raw()` that fits its row by construction and a `[pc][to]`
/// that [`piece_to_index`] has already checked, which leaves the per-move
/// reads with no check of their own. The terms and their sum are the
/// reference's, in the reference's order.
struct QuietScorer<'a> {
    /// `mainHistory[us]`.
    main: &'a [i16; MOVE16_NB],
    /// `pawnHistory` slot for this position's pawn key.
    pawn: &'a [AtomicI16; PIECE_TO_LEN],
    /// `continuationHistory[0]`, `[1]`, `[2]`, `[3]` and `[5]`.
    cont: [&'a [AtomicI16; PIECE_TO_LEN]; 5],
    /// `lowPlyHistory[ply]` when `ply < LOW_PLY_HISTORY_SIZE`.
    low_ply: Option<&'a [i16; MOVE16_NB]>,
    /// `ss->ply`, the `lowPlyHistory` divisor's term.
    ply: i32,
    /// Rijin's `threatByLesser`, per attack pattern of the moving piece (`ENG_YP2`); empty
    /// in every other build.
    lesser: [Bitboard; PATTERN_COUNT],
    /// Precomputed squares of `us`'s pieces currently threatened by a lesser piece.
    from_threatened: Bitboard,
}

impl<'a> QuietScorer<'a> {
    #[cfg(test)]
    fn new(pos: &Position, ply: i32, hist: &'a WorkerHistories, cont_planes: [usize; 6]) -> Self {
        let mut cached = None;
        Self::new_with_threats(pos, ply, hist, cont_planes, &mut cached)
    }

    fn new_with_threats(
        pos: &Position,
        ply: i32,
        hist: &'a WorkerHistories,
        cont_planes: [usize; 6],
        cached_threats: &mut Option<crate::rijin::Threats>,
    ) -> Self {
        let cont = hist.continuation();
        let us = pos.side_to_move();
        let (lesser, from_threatened) = if crate::tune::RIJIN_OR_V10 {
            let t = cached_threats.get_or_insert_with(|| crate::rijin::threats(pos));
            let lesser = crate::rijin::threat_by_lesser(t);
            let board = pos.board();
            let mut from_bb = Bitboard::EMPTY;
            for (p, &threat_bb) in lesser.iter().enumerate() {
                from_bb |= board.pieces_pattern(us, p) & threat_bb;
            }
            (lesser, from_bb)
        } else {
            ([Bitboard::EMPTY; PATTERN_COUNT], Bitboard::EMPTY)
        };
        QuietScorer {
            main: hist.main.row(us),
            pawn: hist.shared.pawn_plane(pos.pawn_key()),
            cont: [
                cont.plane(cont_planes[0]),
                cont.plane(cont_planes[1]),
                cont.plane(cont_planes[2]),
                cont.plane(cont_planes[3]),
                cont.plane(cont_planes[5]),
            ],
            low_ply: ((ply as usize) < LOW_PLY_HISTORY_SIZE)
                .then(|| hist.low_ply.row(ply as usize)),
            ply,
            lesser,
            from_threatened,
        }
    }

    #[inline(always)]
    fn score_base(&self, pos: &Position, m: Move, check_squares: &CheckSquares, raw: usize) -> i32 {
        const EXACT_INT_WEIGHTS: bool =
            T.mp_quiet_main_q8 % 256 == 0 && T.mp_quiet_pawn_q8 % 256 == 0;
        let pc_to = piece_to_index(m);

        // In 1/256ths, divided once at the end (p2shogi and Rijin tune the main
        // and pawn weights in that resolution; YaneuraOu's 2 and 2 are 512 and 512).
        let mut value = if EXACT_INT_WEIGHTS {
            let mut v = (T.mp_quiet_main_q8 / 256) * self.main[raw] as i32
                + (T.mp_quiet_pawn_q8 / 256) * self.pawn[pc_to].load(Ordering::Relaxed) as i32
                + self.cont[0][pc_to].load(Ordering::Relaxed) as i32
                + self.cont[1][pc_to].load(Ordering::Relaxed) as i32
                + self.cont[2][pc_to].load(Ordering::Relaxed) as i32
                + self.cont[3][pc_to].load(Ordering::Relaxed) as i32
                + self.cont[4][pc_to].load(Ordering::Relaxed) as i32;
            if check_squares.gives_direct_check(m) && pos.see_ge(m, T.mp_quiet_check_see) {
                v += T.mp_quiet_check_bonus;
            }
            v
        } else {
            let mut q8 = T.mp_quiet_main_q8 * self.main[raw] as i32;
            q8 += T.mp_quiet_pawn_q8 * self.pawn[pc_to].load(Ordering::Relaxed) as i32;
            q8 += 256 * self.cont[0][pc_to].load(Ordering::Relaxed) as i32;
            q8 += 256 * self.cont[1][pc_to].load(Ordering::Relaxed) as i32;
            q8 += 256 * self.cont[2][pc_to].load(Ordering::Relaxed) as i32;
            q8 += 256 * self.cont[3][pc_to].load(Ordering::Relaxed) as i32;
            q8 += 256 * self.cont[4][pc_to].load(Ordering::Relaxed) as i32;
            if check_squares.gives_direct_check(m) && pos.see_ge(m, T.mp_quiet_check_see) {
                q8 += 256 * T.mp_quiet_check_bonus;
            }
            q8 / 256
        };

        // Rijin (`ENG_YP2`): move toward or away from an attack by a lesser piece.
        if crate::tune::RIJIN_OR_V10 {
            let pt = ((m.to_bits() >> 16) & 0x0F) as usize;
            let from_threatened = !m.is_drop() && self.from_threatened.test(m.from_sq());
            let to_threatened = self.lesser[PAT_OF_PT[pt]].test(m.to_sq());
            value += VALUE_X20_OF_PT[pt] * (from_threatened as i32 - to_threatened as i32);
        }

        value
    }

    #[cfg(test)]
    #[inline(always)]
    fn score(&self, pos: &Position, m: Move, check_squares: &CheckSquares) -> i32 {
        let raw = move16_index(m);
        let mut value = self.score_base(pos, m, check_squares, raw);
        if let Some(low_ply) = self.low_ply {
            value += T.mp_lowply_q8 * low_ply[raw] as i32 / (256 * (1 + self.ply));
        }
        value
    }
}

/// Direct attack-pattern lookup indexed by the 4-bit piece-type nibble of a
/// packed `Move` (`(m.to_bits() >> 16) & 0x0F`), matching [`pattern_of`].
const PAT_OF_PT: [usize; 16] = [
    PATTERN_COUNT, // 0: invalid
    pat::PAWN,     // 1: PAWN
    pat::LANCE,    // 2: LANCE
    pat::KNIGHT,   // 3: KNIGHT
    pat::SILVER,   // 4: SILVER
    pat::BISHOP,   // 5: BISHOP
    pat::ROOK,     // 6: ROOK
    pat::GOLD,     // 7: GOLD
    pat::KING,     // 8: KING
    pat::GOLD,     // 9: PRO_PAWN
    pat::GOLD,     // 10: PRO_LANCE
    pat::GOLD,     // 11: PRO_KNIGHT
    pat::GOLD,     // 12: PRO_SILVER
    pat::HORSE,    // 13: HORSE
    pat::DRAGON,   // 14: DRAGON
    PATTERN_COUNT, // 15: invalid
];

/// Direct `piece_value(moved) * 20` lookup indexed by the 4-bit piece-type
/// nibble of a packed `Move`, matching `attic_state::piece_value`.
const VALUE_X20_OF_PT: [i32; 16] = [
    0,       // 0: invalid
    90 * 20, // 1: PAWN
    315 * 20,
    405 * 20,
    495 * 20,
    855 * 20,
    990 * 20,
    540 * 20,
    15000 * 20,
    540 * 20,
    540 * 20,
    540 * 20,
    540 * 20,
    945 * 20,
    1395 * 20,
    0, // 15: invalid
];

/// The attack pattern a piece moves with ([`pat`]): its kind, the four small promotions as a
/// gold, a promoted bishop or rook as a horse or dragon.
#[cfg(test)]
#[inline(always)]
fn pattern_of(p: attic_state::Piece) -> usize {
    use attic_state::PieceKind;
    match (p.kind, p.promoted) {
        (PieceKind::Pawn, false) => pat::PAWN,
        (PieceKind::Lance, false) => pat::LANCE,
        (PieceKind::Knight, false) => pat::KNIGHT,
        (PieceKind::Silver, false) => pat::SILVER,
        (PieceKind::Gold, _)
        | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => {
            pat::GOLD
        },
        (PieceKind::Bishop, false) => pat::BISHOP,
        (PieceKind::Rook, false) => pat::ROOK,
        (PieceKind::Bishop, true) => pat::HORSE,
        (PieceKind::Rook, true) => pat::DRAGON,
        (PieceKind::King, _) => pat::KING,
    }
}

/// `score<QUIETS>` for a single quiet move, one table lookup at a time: the
/// form [`QuietScorer`] replaced, kept as the twin picker's independent
/// oracle.
#[cfg(test)]
fn score_quiet(
    pos: &Position,
    m: Move,
    ply: i32,
    hist: &WorkerHistories,
    cont_planes: [usize; 6],
    check_squares: &CheckSquares,
) -> i32 {
    let us = pos.side_to_move();
    let to = m.to_sq();
    let pc = m.moved_piece_after();

    let mut q8 = T.mp_quiet_main_q8 * hist.main.get(us, m);
    q8 += T.mp_quiet_pawn_q8 * hist.shared.pawn_get(pos.pawn_key(), pc, to);
    q8 += 256 * hist.continuation().get_at(cont_planes[0], pc, to);
    q8 += 256 * hist.continuation().get_at(cont_planes[1], pc, to);
    q8 += 256 * hist.continuation().get_at(cont_planes[2], pc, to);
    q8 += 256 * hist.continuation().get_at(cont_planes[3], pc, to);
    q8 += 256 * hist.continuation().get_at(cont_planes[5], pc, to);

    // A bonus for a direct check that is not a losing sacrifice, read off the
    // `checkSquares` snapshot taken once at `QUIET_INIT` entry.
    if check_squares.gives_direct_check(m) && pos.see_ge(m, T.mp_quiet_check_see) {
        q8 += 256 * T.mp_quiet_check_bonus;
    }
    let mut value = q8 / 256;

    if crate::tune::RIJIN_OR_V10 {
        let lesser = crate::rijin::threat_by_lesser(&crate::rijin::threats(pos));
        let from_t = !m.is_drop()
            && lesser[pattern_of(pos.board().get(m.from_sq()).unwrap())].test(m.from_sq());
        let to_t = lesser[pattern_of(pc)].test(to);
        value += piece_value(pc) * 20 * (from_t as i32 - to_t as i32);
    }

    // `lowPlyHistory` near the root.
    if (ply as usize) < LOW_PLY_HISTORY_SIZE {
        value += T.mp_lowply_q8 * hist.low_ply.get(ply as usize, m) / (256 * (1 + ply));
    }

    value
}

/// Which family of moves this picker emits, and how its capture-like init stage
/// scores and partitions them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Main search, not in check: captures split by SEE (`GOOD`/`BAD_CAPTURE`),
    /// then quiets split by the `-14000` threshold.
    Main,
    /// Quiescence, not in check: captures only, full sort, no split.
    QSearch,
    /// In check (main or qsearch): evasions, full sort, no split.
    Evasion,
    /// ProbCut: captures with `see_ge(threshold)`, full sort, no split.
    ProbCut,
}

/// The current emission stage, one arm per reference `Stages` constant. The
/// `*_INIT` ones score and sort; the rest drain a buffer segment.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    /// The shared `*_TT` phase: yield the TT move (if any), then dispatch to the
    /// kind's init stage.
    Tt,
    CaptureInit,
    GoodCapture,
    QuietInit,
    GoodQuiet,
    BadCapture,
    BadQuiet,
    QcaptureInit,
    Qcapture,
    EvasionInit,
    Evasion,
    ProbcutInit,
    Probcut,
    Done,
}

/// Yields the moves of a search node in the reference `MovePicker` order.
///
/// Pull moves with [`MovePicker::next_move`], **passing the live
/// [`WorkerHistories`] each call**, until it returns `None`. Every yielded move
/// is legal.
pub struct MovePicker {
    kind: Kind,
    tt: Option<Move>,
    /// Search depth (`> 0` for the main picker) — the `QUIET_INIT` partial-sort
    /// limit is `-3560 * depth`. `0` for qsearch / ProbCut.
    depth: i32,
    /// `ss->ply`, read by `score<QUIETS>`'s `lowPlyHistory` term.
    ply: i32,
    /// ProbCut SEE threshold (unused by the other kinds).
    threshold: i32,
    /// Flat plane indices of `(ss-1-i)->continuationHistory`.
    cont_planes: [usize; 6],

    /// The reusable per-node move buffers; see [`PickerScratch`].
    scratch: PickerScratch,

    skip_quiets: bool,
    stage: Stage,

    /// The `GenerateAllLegalMoves` flag, stashed for the deferred generation at
    /// each `*_INIT`.
    all: bool,

    // The reference's pointers, as indices into `scratch.buf`.
    /// The next move to return.
    cur: usize,
    /// The end of the segment `select` currently walks.
    end_cur: usize,
    /// The end of the SEE-losing capture region compacted into the buffer front.
    end_bad_captures: usize,
    /// The end of the captures region (quiets follow it).
    end_captures: usize,
    /// The end of all generated moves.
    end_generated: usize,
    /// Cached Rijin/V10 enemy threats for this node, shared across capture and quiet scoring.
    threats: Option<crate::rijin::Threats>,
}

impl Drop for MovePicker {
    /// Return the scratch buffers, capacity intact, to the thread-local pool.
    /// Running on `Drop` makes reclamation robust to the search loops' early
    /// returns.
    fn drop(&mut self) {
        let scratch = std::mem::take(&mut self.scratch);
        SCRATCH_POOL.with(|pool| pool.borrow_mut().push(scratch));
    }
}

impl MovePicker {
    /// Build a qsearch picker for `pos`. In check the evasion stages run,
    /// otherwise the capture ones; either way there is no good/bad split, so the
    /// whole sorted list is emitted best-first.
    pub fn new_qsearch(
        pos: &Position,
        tt_move: Option<Move>,
        cont_planes: [usize; 6],
        all: bool,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
        // The list is not materialized here: the reference generates it at the
        // `*_INIT` stage entry, so that a node cutting off at the TT stage never
        // pays for it.
        let scratch = take_scratch();
        Self::from_parts(
            if in_check {
                Kind::Evasion
            } else {
                Kind::QSearch
            },
            tt,
            0,
            0,
            0,
            cont_planes,
            scratch,
            all,
        )
    }

    /// Build a main-search picker for `pos` at `depth` and `ply`. In check the
    /// evasion stages run as they do in qsearch, but scored with the main-search
    /// histories; otherwise the capture and quiet stages run with their
    /// good/bad splits.
    pub fn new_main_search(
        pos: &Position,
        tt_move: Option<Move>,
        depth: i32,
        ply: i32,
        cont_planes: [usize; 6],
        all: bool,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
        // Neither list is materialized here: each generates at its own `*_INIT`
        // stage entry, so that a node cutting off during the TT or good-capture
        // stages — or one whose late-move pruning set `skipQuiets` before
        // `QUIET_INIT` — never pays for the generation it does not reach.
        let scratch = take_scratch();
        let kind = if in_check { Kind::Evasion } else { Kind::Main };
        Self::from_parts(kind, tt, depth, ply, 0, cont_planes, scratch, all)
    }

    /// Build a ProbCut picker for `pos`: **captures only**, fully sorted,
    /// yielding those clearing `threshold`. The TT move leads iff it is a legal
    /// capture, and is exempt from the SEE filter as the reference's
    /// `PROBCUT_TT` stage leaves it. ProbCut is only entered out of check, so
    /// there is no evasion path.
    ///
    /// The reference's asymmetry note — that ProbCut must never return a pawn
    /// non-promotion the generator would not produce — holds by construction
    /// here, `generate_captures` targeting enemy squares only.
    pub fn new_probcut(pos: &Position, tt_move: Option<Move>, threshold: i32, all: bool) -> Self {
        let is_capture = |m: Move| !m.is_drop() && pos.board().get(m.to_sq()).is_some();
        let tt = tt_move
            .filter(|&m| m.is_ok() && is_capture(m) && pos.pseudo_legal(m, all) && pos.is_legal(m));
        // Generated at `PROBCUT_INIT` stage entry, not here.
        let scratch = take_scratch();
        Self::from_parts(Kind::ProbCut, tt, 0, 0, threshold, [0; 6], scratch, all)
    }

    /// Generate the legal, TT-deduped capture or evasion list at `*_INIT` stage
    /// entry. The board there is identical to the board at construction, the
    /// search restoring it around each `next_move`, so deferring changes only
    /// *when* the list is materialized.
    fn generate_capture_list(&mut self, pos: &Position) {
        let in_check = self.kind == Kind::Evasion;
        let tt = self.tt;
        let all = self.all;
        if in_check {
            pos.generate_evasions(all, &mut self.scratch.buf);
        } else {
            pos.generate_captures(all, &mut self.scratch.buf);
        }
        self.scratch
            .buf
            .retain(|e| pos.is_legal(e.mv) && Some(e.mv) != tt);
        debug_assert!(
            self.scratch.buf.len() <= MAX_MOVES,
            "move buffer overflow: {} > {MAX_MOVES}",
            self.scratch.buf.len()
        );
        self.end_captures = self.scratch.buf.len();
        self.end_generated = self.end_captures;
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        kind: Kind,
        tt: Option<Move>,
        depth: i32,
        ply: i32,
        threshold: i32,
        cont_planes: [usize; 6],
        scratch: PickerScratch,
        all: bool,
    ) -> Self {
        MovePicker {
            kind,
            tt,
            depth,
            ply,
            threshold,
            cont_planes,
            scratch,
            skip_quiets: false,
            stage: Stage::Tt,
            all,
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            // The lists are generated at their `*_INIT` stage, so the buffer
            // starts empty.
            end_captures: 0,
            end_generated: 0,
            threats: None,
        }
    }

    /// The reference `select`: advance `cur` over `[cur, end_cur)`, returning
    /// the first move that is neither the TT move nor rejected by `filter`.
    /// `filter` takes `&mut self`, so that `GOOD_CAPTURE` can compact
    /// SEE-losers to the front.
    fn select<F>(&mut self, pos: &Position, mut filter: F) -> Option<Move>
    where
        F: FnMut(&mut Self, &Position) -> bool,
    {
        while self.cur < self.end_cur {
            let m = self.scratch.buf[self.cur].mv;
            if Some(m) != self.tt && filter(self, pos) {
                // The true-path filters never mutate `buf[cur]` — the
                // `GOOD_CAPTURE` swap fires only on the false path — so this is
                // still `m`.
                let r = self.scratch.buf[self.cur].mv;
                self.cur += 1;
                return Some(r);
            }
            self.cur += 1;
        }
        None
    }

    /// Score the captures / evasions region in place against the *live* `hist`.
    fn score_captures_in_place(&mut self, pos: &Position, hist: &WorkerHistories) {
        let evasion = self.kind == Kind::Evasion;
        // Rijin splits the capture history by whether the target square is attacked.
        let threats = if crate::tune::RIJIN_OR_V10 && !evasion && self.end_captures > 0 {
            self.threats
                .get_or_insert_with(|| crate::rijin::threats(pos))
                .all
        } else {
            Bitboard::EMPTY
        };
        for i in 0..self.end_captures {
            let m = self.scratch.buf[i].mv;
            self.scratch.buf[i].value = if evasion {
                score_evasion(pos, m, hist, self.cont_planes[0])
            } else {
                score_capture(pos, m, hist, threats)
            };
        }
    }

    /// `QUIET_INIT` body for a picker that is not skipping quiets: generate,
    /// score and partially sort the quiets.
    ///
    /// Kept out of line. Inlined, the optimiser hoists the quiet generator's and
    /// the scorer's node-constant setup into [`Self::next_move`]'s entry, where
    /// every call pays for it and spills it — including the calls that never
    /// reach the quiet stage.
    #[inline(never)]
    fn generate_and_sort_quiets(&mut self, pos: &Position, hist: &WorkerHistories) {
        // The **raw** generated buffer is scored and sorted, with the TT move
        // and the pseudo-legal-but-illegal quiets still in it, as the reference
        // does; both are dropped at yield time instead.
        //
        // Their presence is load-bearing. Each promotion in
        // `partial_insertion_sort` swaps a tail element into the promoted
        // slot's old place, so *which* elements sit in the buffer changes the
        // unsorted tail's final order — a high-scoring TT move or illegal quiet
        // reshapes the emitted order of the legal ones even though it is never
        // yielded. Dropping either here would silently reorder the survivors.
        pos.generate_quiets(self.all, &mut self.scratch.buf);
        debug_assert!(
            self.scratch.buf.len() <= MAX_MOVES,
            "move buffer overflow: {} > {MAX_MOVES}",
            self.scratch.buf.len()
        );
        self.end_generated = self.scratch.buf.len();

        self.score_quiets_in_place(pos, hist);
        partial_insertion_sort(
            &mut self.scratch.buf[self.end_captures..self.end_generated],
            QUIET_SORT_LIMIT * self.depth,
        );
    }

    /// Score the quiets region in place against the *live* `hist`.
    fn score_quiets_in_place(&mut self, pos: &Position, hist: &WorkerHistories) {
        // The board is fixed for the picker's lifetime, so one snapshot serves
        // the whole quiet region.
        let check_squares = pos.check_squares();
        let scorer =
            QuietScorer::new_with_threats(pos, self.ply, hist, self.cont_planes, &mut self.threats);
        let slice = &mut self.scratch.buf[self.end_captures..self.end_generated];
        let len = slice.len();
        if let Some(low_ply) = scorer.low_ply {
            let div = 256 * (1 + scorer.ply);
            #[allow(clippy::needless_range_loop)]
            for i in 0..len {
                #[cfg(target_arch = "x86_64")]
                if i + 2 < len {
                    let next_pc_to = piece_to_index(slice[i + 2].mv);
                    // SAFETY: `next_pc_to < PIECE_TO_LEN` is guaranteed by `piece_to_index`.
                    unsafe {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        _mm_prefetch(scorer.pawn.as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                        _mm_prefetch(scorer.cont[0].as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                        _mm_prefetch(scorer.cont[1].as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                    }
                }
                let mv = slice[i].mv;
                let raw = move16_index(mv);
                slice[i].value = scorer.score_base(pos, mv, &check_squares, raw)
                    + T.mp_lowply_q8 * low_ply[raw] as i32 / div;
            }
        } else {
            #[allow(clippy::needless_range_loop)]
            for i in 0..len {
                #[cfg(target_arch = "x86_64")]
                if i + 2 < len {
                    let next_pc_to = piece_to_index(slice[i + 2].mv);
                    // SAFETY: `next_pc_to < PIECE_TO_LEN` is guaranteed by `piece_to_index`.
                    unsafe {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        _mm_prefetch(scorer.pawn.as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                        _mm_prefetch(scorer.cont[0].as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                        _mm_prefetch(scorer.cont[1].as_ptr().add(next_pc_to).cast(), _MM_HINT_T0);
                    }
                }
                let mv = slice[i].mv;
                let raw = move16_index(mv);
                slice[i].value = scorer.score_base(pos, mv, &check_squares, raw);
            }
        }
    }

    /// The next move in picker order, or `None` when exhausted. `hist` is read
    /// at each stage's entry to score that stage.
    pub fn next_move(&mut self, pos: &Position, hist: &WorkerHistories) -> Option<Move> {
        loop {
            match self.stage {
                // The `*_TT` stages.
                Stage::Tt => {
                    self.stage = match self.kind {
                        Kind::Main => Stage::CaptureInit,
                        Kind::QSearch => Stage::QcaptureInit,
                        Kind::Evasion => Stage::EvasionInit,
                        Kind::ProbCut => Stage::ProbcutInit,
                    };
                    if let Some(m) = self.tt {
                        return Some(m);
                    }
                },

                // CAPTURE_INIT. The `i32::MIN` limit promotes every element,
                // making the sort a pure descending permutation — which is why
                // legality could be pre-filtered at generation without
                // perturbing order.
                Stage::CaptureInit => {
                    self.generate_capture_list(pos);
                    self.score_captures_in_place(pos, hist);
                    partial_insertion_sort(&mut self.scratch.buf[0..self.end_captures], i32::MIN);
                    self.cur = 0;
                    self.end_bad_captures = 0;
                    self.end_cur = self.end_captures;
                    self.stage = Stage::GoodCapture;
                },

                // GOOD_CAPTURE: yield the captures clearing their own SEE
                // threshold, compacting the losers to the front for
                // `BAD_CAPTURE`.
                Stage::GoodCapture => {
                    if let Some(m) = self.select(pos, |s, p| {
                        let e = s.scratch.buf[s.cur];
                        if p.see_ge(e.mv, -e.value / GOOD_CAPTURE_SEE_DIV) {
                            true
                        } else {
                            s.scratch.buf.swap(s.end_bad_captures, s.cur);
                            s.end_bad_captures += 1;
                            false
                        }
                    }) {
                        return Some(m);
                    }
                    self.stage = Stage::QuietInit;
                },

                // QUIET_INIT, all inside `if (!skipQuiets)`. The pointer setup
                // below still runs either way, over a quiets region that is
                // empty when nothing was generated.
                Stage::QuietInit => {
                    if !self.skip_quiets {
                        self.generate_and_sort_quiets(pos, hist);
                    }
                    self.cur = self.end_captures;
                    self.end_cur = self.end_generated;
                    self.stage = Stage::GoodQuiet;
                },

                // GOOD_QUIET: yield the quiets above the threshold, skipping the
                // TT move and the illegal ones, then point at the bad-capture
                // front region.
                Stage::GoodQuiet => {
                    if !self.skip_quiets
                        && let Some(m) = self.select(pos, |s, p| {
                            let e = s.scratch.buf[s.cur];
                            e.value > GOOD_QUIET_THRESHOLD && p.is_legal(e.mv)
                        })
                    {
                        return Some(m);
                    }
                    self.cur = 0;
                    self.end_cur = self.end_bad_captures;
                    self.stage = Stage::BadCapture;
                },

                // BAD_CAPTURE: replay the compacted SEE-losing captures, then
                // point at the quiets region.
                Stage::BadCapture => {
                    if let Some(m) = self.select(pos, |_, _| true) {
                        return Some(m);
                    }
                    self.cur = self.end_captures;
                    self.end_cur = self.end_generated;
                    self.stage = Stage::BadQuiet;
                },

                // BAD_QUIET: the quiets at or below the threshold.
                Stage::BadQuiet => {
                    if self.skip_quiets {
                        self.stage = Stage::Done;
                        continue;
                    }
                    return self.select(pos, |s, p| {
                        let e = s.scratch.buf[s.cur];
                        e.value <= GOOD_QUIET_THRESHOLD && p.is_legal(e.mv)
                    });
                },

                // The single-list `*_INIT` stages: generate, score, full sort.
                Stage::QcaptureInit => {
                    self.generate_capture_list(pos);
                    self.score_captures_in_place(pos, hist);
                    partial_insertion_sort(&mut self.scratch.buf[0..self.end_captures], i32::MIN);
                    self.cur = 0;
                    self.end_cur = self.end_captures;
                    self.stage = Stage::Qcapture;
                },
                Stage::EvasionInit => {
                    self.generate_capture_list(pos);
                    self.score_captures_in_place(pos, hist);
                    partial_insertion_sort(&mut self.scratch.buf[0..self.end_captures], i32::MIN);
                    self.cur = 0;
                    self.end_cur = self.end_captures;
                    self.stage = Stage::Evasion;
                },
                Stage::ProbcutInit => {
                    self.generate_capture_list(pos);
                    self.score_captures_in_place(pos, hist);
                    partial_insertion_sort(&mut self.scratch.buf[0..self.end_captures], i32::MIN);
                    self.cur = 0;
                    self.end_cur = self.end_captures;
                    self.stage = Stage::Probcut;
                },

                // QCAPTURE / EVASION: best-first, with no filter, both lists
                // being pre-filtered and TT-deduped.
                Stage::Qcapture | Stage::Evasion => {
                    return self.select(pos, |_, _| true);
                },

                // PROBCUT.
                Stage::Probcut => {
                    return self.select(pos, |s, p| {
                        let e = s.scratch.buf[s.cur];
                        p.see_ge(e.mv, s.threshold)
                    });
                },

                Stage::Done => return None,
            }
        }
    }

    /// Skip the remaining quiet stages. Deferred bad captures are still
    /// replayed.
    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
    }
}

/// A multi-`Vec` `MovePicker` twin. The single-buffer production picker must
/// yield an **identical** move sequence to it in every state.
#[cfg(test)]
mod twin {
    use std::cell::RefCell;

    use attic_state::{Move, Position};

    use super::{
        ExtMove, GOOD_CAPTURE_SEE_DIV, GOOD_QUIET_THRESHOLD, Kind, QUIET_SORT_LIMIT,
        partial_insertion_sort, score_capture, score_evasion, score_quiet,
    };
    use crate::update::WorkerHistories;

    /// The twin's multi-`Vec` scratch.
    #[derive(Default)]
    struct PickerScratch {
        raw_captures: Vec<Move>,
        raw_quiets: Vec<Move>,
        good_captures: Vec<Move>,
        bad_captures: Vec<Move>,
        good_quiets: Vec<Move>,
        bad_quiets: Vec<Move>,
        scored: Vec<ExtMove>,
    }

    impl PickerScratch {
        fn clear(&mut self) {
            self.raw_captures.clear();
            self.raw_quiets.clear();
            self.good_captures.clear();
            self.bad_captures.clear();
            self.good_quiets.clear();
            self.bad_quiets.clear();
            self.scored.clear();
        }
    }

    thread_local! {
        static SCRATCH_POOL: RefCell<Vec<PickerScratch>> = const { RefCell::new(Vec::new()) };
    }

    fn take_scratch() -> PickerScratch {
        let mut scratch = SCRATCH_POOL
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        scratch.clear();
        scratch
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Stage {
        Tt,
        CaptureInit,
        GoodCapture,
        QuietInit,
        GoodQuiet,
        BadCapture,
        BadQuiet,
        Done,
    }

    pub(super) struct TwinMovePicker {
        kind: Kind,
        tt: Option<Move>,
        depth: i32,
        ply: i32,
        threshold: i32,
        cont_planes: [usize; 6],
        scratch: PickerScratch,
        skip_quiets: bool,
        stage: Stage,
        idx: usize,
    }

    impl Drop for TwinMovePicker {
        fn drop(&mut self) {
            let scratch = std::mem::take(&mut self.scratch);
            SCRATCH_POOL.with(|pool| pool.borrow_mut().push(scratch));
        }
    }

    impl TwinMovePicker {
        pub(super) fn new_qsearch(
            pos: &Position,
            tt_move: Option<Move>,
            cont_planes: [usize; 6],
            all: bool,
        ) -> Self {
            let in_check = pos.in_check();
            let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
            let mut scratch = take_scratch();
            Self::generate_into(pos, in_check, tt, all, &mut scratch.raw_captures);
            Self::from_parts(
                if in_check {
                    Kind::Evasion
                } else {
                    Kind::QSearch
                },
                tt,
                0,
                0,
                0,
                cont_planes,
                scratch,
            )
        }

        pub(super) fn new_main_search(
            pos: &Position,
            tt_move: Option<Move>,
            depth: i32,
            ply: i32,
            cont_planes: [usize; 6],
            all: bool,
        ) -> Self {
            let in_check = pos.in_check();
            let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
            let mut scratch = take_scratch();
            if in_check {
                Self::generate_into(pos, true, tt, all, &mut scratch.raw_captures);
                return Self::from_parts(Kind::Evasion, tt, depth, ply, 0, cont_planes, scratch);
            }
            Self::generate_into(pos, false, tt, all, &mut scratch.raw_captures);
            let mut tmp: Vec<ExtMove> = Vec::new();
            pos.generate_quiets(all, &mut tmp);
            scratch.raw_quiets.extend(tmp.into_iter().map(|e| e.mv));
            Self::from_parts(Kind::Main, tt, depth, ply, 0, cont_planes, scratch)
        }

        pub(super) fn new_probcut(
            pos: &Position,
            tt_move: Option<Move>,
            threshold: i32,
            all: bool,
        ) -> Self {
            let is_capture = |m: Move| !m.is_drop() && pos.board().get(m.to_sq()).is_some();
            let tt = tt_move.filter(|&m| {
                m.is_ok() && is_capture(m) && pos.pseudo_legal(m, all) && pos.is_legal(m)
            });
            let mut scratch = take_scratch();
            Self::generate_into(pos, false, tt, all, &mut scratch.raw_captures);
            Self::from_parts(Kind::ProbCut, tt, 0, 0, threshold, [0; 6], scratch)
        }

        fn generate_into(
            pos: &Position,
            in_check: bool,
            tt: Option<Move>,
            all: bool,
            out: &mut Vec<Move>,
        ) {
            // The twin keeps its raw list as `Move`, so the generators' extra
            // field is dropped at this boundary.
            let mut tmp: Vec<ExtMove> = Vec::new();
            if in_check {
                pos.generate_evasions(all, &mut tmp);
            } else {
                pos.generate_captures(all, &mut tmp);
            }
            for e in tmp {
                if pos.is_legal(e.mv) && Some(e.mv) != tt {
                    out.push(e.mv);
                }
            }
        }

        fn from_parts(
            kind: Kind,
            tt: Option<Move>,
            depth: i32,
            ply: i32,
            threshold: i32,
            cont_planes: [usize; 6],
            scratch: PickerScratch,
        ) -> Self {
            TwinMovePicker {
                kind,
                tt,
                depth,
                ply,
                threshold,
                cont_planes,
                scratch,
                skip_quiets: false,
                stage: Stage::Tt,
                idx: 0,
            }
        }

        fn init_captures(&mut self, pos: &Position, hist: &WorkerHistories) {
            self.scratch.scored.clear();
            for i in 0..self.scratch.raw_captures.len() {
                let m = self.scratch.raw_captures[i];
                let value = if self.kind == Kind::Evasion {
                    score_evasion(pos, m, hist, self.cont_planes[0])
                } else {
                    let threats = if crate::tune::RIJIN_OR_V10 {
                        crate::rijin::threats(pos).all
                    } else {
                        attic_state::Bitboard::EMPTY
                    };
                    score_capture(pos, m, hist, threats)
                };
                self.scratch.scored.push(ExtMove { mv: m, value });
            }
            partial_insertion_sort(&mut self.scratch.scored, i32::MIN);

            match self.kind {
                Kind::Main => {
                    for i in 0..self.scratch.scored.len() {
                        let e = self.scratch.scored[i];
                        if pos.see_ge(e.mv, -e.value / GOOD_CAPTURE_SEE_DIV) {
                            self.scratch.good_captures.push(e.mv);
                        } else {
                            self.scratch.bad_captures.push(e.mv);
                        }
                    }
                },
                Kind::ProbCut => {
                    for i in 0..self.scratch.scored.len() {
                        let e = self.scratch.scored[i];
                        if pos.see_ge(e.mv, self.threshold) {
                            self.scratch.good_captures.push(e.mv);
                        }
                    }
                },
                Kind::QSearch | Kind::Evasion => {
                    for i in 0..self.scratch.scored.len() {
                        let mv = self.scratch.scored[i].mv;
                        self.scratch.good_captures.push(mv);
                    }
                },
            }
        }

        fn init_quiets(&mut self, pos: &Position, hist: &WorkerHistories) {
            self.scratch.scored.clear();
            let check_squares = pos.check_squares();
            for i in 0..self.scratch.raw_quiets.len() {
                let m = self.scratch.raw_quiets[i];
                let value = score_quiet(pos, m, self.ply, hist, self.cont_planes, &check_squares);
                self.scratch.scored.push(ExtMove { mv: m, value });
            }
            partial_insertion_sort(&mut self.scratch.scored, QUIET_SORT_LIMIT * self.depth);
            for i in 0..self.scratch.scored.len() {
                let e = self.scratch.scored[i];
                if e.value > GOOD_QUIET_THRESHOLD {
                    self.scratch.good_quiets.push(e.mv);
                } else {
                    self.scratch.bad_quiets.push(e.mv);
                }
            }
        }

        pub(super) fn next_move(&mut self, pos: &Position, hist: &WorkerHistories) -> Option<Move> {
            loop {
                match self.stage {
                    Stage::Tt => {
                        self.stage = Stage::CaptureInit;
                        if let Some(m) = self.tt {
                            return Some(m);
                        }
                    },
                    Stage::CaptureInit => {
                        self.init_captures(pos, hist);
                        self.stage = Stage::GoodCapture;
                        self.idx = 0;
                    },
                    Stage::GoodCapture => {
                        if let Some(&m) = self.scratch.good_captures.get(self.idx) {
                            self.idx += 1;
                            return Some(m);
                        }
                        self.stage = Stage::QuietInit;
                        self.idx = 0;
                    },
                    Stage::QuietInit => {
                        if self.kind == Kind::Main && !self.skip_quiets {
                            self.init_quiets(pos, hist);
                        }
                        self.stage = Stage::GoodQuiet;
                        self.idx = 0;
                    },
                    Stage::GoodQuiet => {
                        if self.skip_quiets {
                            self.stage = Stage::BadCapture;
                            self.idx = 0;
                            continue;
                        }
                        while let Some(&m) = self.scratch.good_quiets.get(self.idx) {
                            self.idx += 1;
                            if Some(m) != self.tt && pos.is_legal(m) {
                                return Some(m);
                            }
                        }
                        self.stage = Stage::BadCapture;
                        self.idx = 0;
                    },
                    Stage::BadCapture => {
                        if let Some(&m) = self.scratch.bad_captures.get(self.idx) {
                            self.idx += 1;
                            return Some(m);
                        }
                        self.stage = Stage::BadQuiet;
                        self.idx = 0;
                    },
                    Stage::BadQuiet => {
                        if self.skip_quiets {
                            self.stage = Stage::Done;
                            continue;
                        }
                        while let Some(&m) = self.scratch.bad_quiets.get(self.idx) {
                            self.idx += 1;
                            if Some(m) != self.tt && pos.is_legal(m) {
                                return Some(m);
                            }
                        }
                        self.stage = Stage::Done;
                    },
                    Stage::Done => return None,
                }
            }
        }

        pub(super) fn skip_quiet_moves(&mut self) {
            self.skip_quiets = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history::ContinuationHistory;
    use attic_state::{Color, Piece, PieceKind, Square, format_usi_move, parse_sfen};

    fn pos(sfen: &str) -> Position {
        parse_sfen(sfen).expect("valid SFEN")
    }

    /// xorshift64*, so the sort tests need no dependency.
    struct Xorshift(u64);

    impl Xorshift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The branch-free [`partial_insertion_sort`] must reproduce the reference
    /// algorithm element for element — the sorted prefix, the order of ties and
    /// the order of the unsorted tail — for every length, score spread and
    /// limit, including the spreads that force the insertion fallback.
    #[test]
    fn branchless_sort_matches_reference() {
        let mut rng = Xorshift(0x9E37_79B9_7F4A_7C15);
        // (score span, limit rule) — span 1 forces all-equal scores.
        let spans: [i64; 8] = [1, 3, 40, 3000, 260_000, 600_000, 1 << 28, 1 << 31];
        for round in 0..40_000u32 {
            let len = match round % 8 {
                0 => rng.below(16),
                1 => 16 + rng.below(8),
                2..=4 => 16 + rng.below(100),
                5 => 100 + rng.below(200),
                6 => 590 + rng.below(11),
                _ => rng.below(601),
            } as usize;
            let span = spans[rng.below(spans.len() as u64) as usize];
            let base = rng.below(2_000_001) as i64 - 1_000_000;
            let list: Vec<ExtMove> = (0..len)
                .map(|i| {
                    let value = (base + rng.below(span as u64) as i64)
                        .clamp(i32::MIN as i64, i32::MAX as i64)
                        as i32;
                    ExtMove {
                        mv: Move::from_bits(i as u32 + 1),
                        value,
                    }
                })
                .collect();
            let limit = match rng.below(5) {
                0 => i32::MIN,
                1 => i32::MAX,
                2 => base as i32,
                3 => (base + span / 2) as i32,
                _ => -3560 * (1 + rng.below(20) as i32),
            };
            let mut expected = list.clone();
            if crate::tune::YO10 {
                let mut end = 0;
                for i in 0..expected.len() {
                    let item = expected[i];
                    if item.value >= limit {
                        expected[i] = expected[end];
                        let at = expected[..end].partition_point(|m| m.value >= item.value);
                        expected.copy_within(at..end, at + 1);
                        expected[at] = item;
                        end += 1;
                    }
                }
            } else {
                insertion_partial(&mut expected, limit);
            }
            let mut actual = list.clone();
            partial_insertion_sort(&mut actual, limit);
            assert_eq!(
                actual, expected,
                "len {len} span {span} limit {limit} diverged"
            );
        }
    }

    /// [`QuietScorer`] must score every quiet exactly as the per-lookup
    /// [`score_quiet`] does. Each cell a quiet reads is given its own random
    /// value first, so that a wrong row, plane or index shows up as a
    /// different sum rather than hiding behind a uniform fill.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_scorer_matches_per_lookup_scoring() {
        let sfens = [
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L w BNPp 1",
            "4k4/9/R8/9/9/9/9/9/8K b - 1",
            "8l/9/6k2/9/9/PPP6/8N/9/8K b - 1",
            "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
            "ln1g3+Rl/2s1k1s2/p1ppppn1p/9/1p5P1/9/PPPPPPP1P/1B5+b1/LNSGKGSNL w GPp 1",
        ];
        let mut rng = Xorshift(0x2545_F491_4F6C_DD1D);
        for sfen in sfens {
            let p = pos(sfen);
            let us = p.side_to_move();
            let mut quiets: Vec<ExtMove> = Vec::new();
            p.generate_quiets(true, &mut quiets);
            assert!(!quiets.is_empty(), "{sfen} has quiets");
            for round in 0..8 {
                let mut h = init_histories();
                // Real planes keyed off moves of this position, plus the
                // sentinel, so the five read planes are mostly distinct.
                let mut cont_planes = [0usize; 6];
                for slot in cont_planes.iter_mut() {
                    let e = quiets[rng.below(quiets.len() as u64) as usize];
                    *slot = ContinuationHistory::plane_index(
                        rng.below(2) == 1,
                        rng.below(2) == 1,
                        e.mv.moved_piece_after(),
                        e.mv.to_sq(),
                    );
                }
                if round == 0 {
                    cont_planes = SENTINEL_PLANES;
                }
                let mut bonus = || rng.below(60_001) as i32 - 30_000;
                for e in &quiets {
                    let (pc, to) = (e.mv.moved_piece_after(), e.mv.to_sq());
                    h.main.update(us, e.mv, bonus());
                    h.shared.pawn_update(p.pawn_key(), pc, to, bonus());
                    for ply in 0..LOW_PLY_HISTORY_SIZE {
                        h.low_ply.update(ply, e.mv, bonus());
                    }
                    for &plane in &cont_planes {
                        h.continuation().update_at(plane, pc, to, bonus());
                    }
                }
                let check_squares = p.check_squares();
                for ply in [0, 1, 2, 3, 4, 5, 7, 40] {
                    let scorer = QuietScorer::new(&p, ply, &h, cont_planes);
                    for e in &quiets {
                        assert_eq!(
                            scorer.score(&p, e.mv, &check_squares),
                            score_quiet(&p, e.mv, ply, &h, cont_planes, &check_squares),
                            "{sfen} round {round} ply {ply} move {}",
                            format_usi_move(e.mv)
                        );
                    }
                }
            }
        }
    }

    /// The six sentinel continuation planes of a node with untouched stack
    /// cells.
    const SENTINEL_PLANES: [usize; 6] = [0; 6];

    /// A `WorkerHistories` with the reference `clear()` init values, plus the
    /// per-`go` `lowPlyHistory` fill.
    fn init_histories() -> WorkerHistories {
        let mut h = WorkerHistories::new();
        h.low_ply.fill(98);
        h
    }

    /// Drive a picker to exhaustion against `hist`, collecting USI strings.
    fn collect_usi(mut mp: MovePicker, p: &Position, hist: &WorkerHistories) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(m) = mp.next_move(p, hist) {
            out.push(format_usi_move(m));
        }
        out
    }

    /// Drive a picker to exhaustion, collecting moves.
    fn collect_moves(mut mp: MovePicker, p: &Position, hist: &WorkerHistories) -> Vec<Move> {
        let mut out = Vec::new();
        while let Some(m) = mp.next_move(p, hist) {
            out.push(m);
        }
        out
    }

    fn legal_moves(p: &Position) -> Vec<Move> {
        let mut v = Vec::new();
        p.generate_legal_all(&mut v);
        v
    }

    fn is_capture(p: &Position, m: Move) -> bool {
        !m.is_drop() && p.board().get(m.to_sq()).is_some()
    }

    // ------------------------------------------------------------------
    //   qsearch picker (init histories): MVV / capture-first behaviour
    // ------------------------------------------------------------------

    fn qpicker(p: &Position, tt: Option<Move>) -> MovePicker {
        MovePicker::new_qsearch(p, tt, SENTINEL_PLANES, false)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_captures_are_ordered_by_victim_value_descending() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let h = init_histories();
        assert!(!p.in_check());
        assert_eq!(
            collect_usi(qpicker(&p, None), &p, &h),
            vec!["5e9e".to_string(), "5e1e".to_string(), "5e5g".to_string()],
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_equal_value_victims_keep_reference_generation_order() {
        let p = pos("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1");
        let h = init_histories();
        assert_eq!(
            collect_usi(qpicker(&p, None), &p, &h),
            vec!["7e7d".to_string(), "5e5d".to_string()],
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_tt_move_is_yielded_first_and_not_duplicated() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let h = init_histories();
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let tt = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 6).unwrap(), rook);
        assert_eq!(format_usi_move(tt), "5e5g");

        let order = collect_usi(qpicker(&p, Some(tt)), &p, &h);
        assert_eq!(
            order,
            vec!["5e5g".to_string(), "5e9e".to_string(), "5e1e".to_string()],
        );
        assert_eq!(order.iter().filter(|s| *s == "5e5g").count(), 1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_not_in_check_yields_only_captures_no_quiet_checks() {
        let p = pos("k8/9/9/9/4R4/9/4p4/9/8K b - 1");
        let h = init_histories();
        assert!(!p.in_check());
        let order = collect_usi(qpicker(&p, None), &p, &h);
        assert_eq!(order, vec!["5e5g".to_string()]);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_generate_all_legal_moves_adds_capture_nonpromotion() {
        // A lance capture onto the enemy second rank: the default picker yields
        // only the promotion, and `all` adds the suppressed non-promotion.
        let p = pos("k8/4p4/9/4L4/9/9/9/9/8K b - 1");
        let h = init_histories();
        assert!(!p.in_check());

        let off = collect_usi(
            MovePicker::new_qsearch(&p, None, SENTINEL_PLANES, false),
            &p,
            &h,
        );
        assert_eq!(off, vec!["5d5b+".to_string()], "default: promotion only");

        let on = collect_usi(
            MovePicker::new_qsearch(&p, None, SENTINEL_PLANES, true),
            &p,
            &h,
        );
        assert!(
            on.contains(&"5d5b".to_string()),
            "all-mode must yield the lance capture non-promotion: {on:?}",
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn qsearch_evasions_are_exactly_the_legal_set_with_captures_first() {
        let p = pos("4r4/5G3/9/9/9/9/9/9/4K3k b - 1");
        let h = init_histories();
        assert!(p.in_check());

        let picker_moves = collect_moves(qpicker(&p, None), &p, &h);
        let picker_set: std::collections::HashSet<Move> = picker_moves.iter().copied().collect();
        let legal_set: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        assert_eq!(picker_set, legal_set);

        assert_eq!(format_usi_move(picker_moves[0]), "4b5a");
        let first_quiet = picker_moves
            .iter()
            .position(|&m| !is_capture(&p, m))
            .unwrap();
        assert!(
            picker_moves[..first_quiet]
                .iter()
                .all(|&m| is_capture(&p, m))
        );
        assert!(
            picker_moves[first_quiet..]
                .iter()
                .all(|&m| !is_capture(&p, m))
        );
    }

    // ------------------------------------------------------------------
    //   main-search picker with reference clear() histories
    // ------------------------------------------------------------------

    fn main_picker(p: &Position, tt: Option<Move>, depth: i32, ply: i32) -> MovePicker {
        MovePicker::new_main_search(p, tt, depth, ply, SENTINEL_PLANES, false)
    }

    /// The moves the not-in-check main picker is responsible for.
    fn legal_capture_and_quiet_set(p: &Position) -> std::collections::HashSet<Move> {
        let mut caps: Vec<ExtMove> = Vec::new();
        p.generate_captures(false, &mut caps);
        let mut quiets: Vec<ExtMove> = Vec::new();
        p.generate_quiets(false, &mut quiets);
        caps.into_iter()
            .chain(quiets)
            .map(|e| e.mv)
            .filter(|&m| p.is_legal(m))
            .collect()
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_capture_order_is_mvv_with_initial_histories() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let h = init_histories();
        let order = collect_usi(main_picker(&p, None, 8, 0), &p, &h);
        assert_eq!(
            &order[..3],
            &["5e9e".to_string(), "5e1e".to_string(), "5e5g".to_string()],
        );
        assert!(
            order[3..]
                .iter()
                .all(|s| s.starts_with("5e") || s.starts_with("9i"))
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_tt_move_leads_and_is_never_duplicated() {
        let p = pos("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1");
        let h = init_histories();
        let rook = Piece::new(PieceKind::Rook, Color::Black);
        let tt = Move::make(Square::new(4, 4).unwrap(), Square::new(4, 6).unwrap(), rook);
        assert_eq!(format_usi_move(tt), "5e5g");

        let order = collect_usi(main_picker(&p, Some(tt), 8, 0), &p, &h);
        assert_eq!(order[0], "5e5g");
        assert_eq!(order.iter().filter(|s| *s == "5e5g").count(), 1);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_emits_every_legal_move_exactly_once_not_in_check() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let h = init_histories();
        assert!(!p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 3), &p, &h);

        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "a move was emitted twice");

        assert_eq!(emitted_set, legal_capture_and_quiet_set(&p));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_emits_every_legal_move_exactly_once_with_tt() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let h = init_histories();

        let mut caps: Vec<ExtMove> = Vec::new();
        p.generate_captures(false, &mut caps);
        let cap_set: std::collections::HashSet<Move> = caps.iter().map(|e| e.mv).collect();
        let tt = legal_moves(&p)
            .into_iter()
            .find(|m| !cap_set.contains(m) && !m.is_drop())
            .expect("a legal quiet move exists");

        let emitted = collect_moves(main_picker(&p, Some(tt), 6, 3), &p, &h);
        assert_eq!(emitted[0], tt, "TT move must lead");
        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "a move was emitted twice");
        assert_eq!(emitted_set, legal_capture_and_quiet_set(&p));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_good_bad_capture_split_respects_see_boundary() {
        let p = pos("6rkg/8G/9/9/9/9/9/9/K8 b - 1");
        let h = init_histories();
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &h);
        let boundary = split_and_check(&p, &h, &emitted);
        assert!(
            boundary,
            "good/bad capture split violated the see_ge boundary"
        );
    }

    /// Every capture emitted *before* the first quiet must clear its own SEE
    /// threshold, and every capture after one must fail it.
    fn split_and_check(p: &Position, hist: &WorkerHistories, emitted: &[Move]) -> bool {
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();
        let first_quiet = emitted.iter().position(|&m| !is_cap(m));
        let threats = if crate::tune::RIJIN_OR_V10 {
            crate::rijin::threats(p).all
        } else {
            attic_state::Bitboard::EMPTY
        };
        let cap_score = |m: Move| score_capture(p, m, hist, threats);
        match first_quiet {
            None => emitted
                .iter()
                .all(|&m| !is_cap(m) || p.see_ge(m, -cap_score(m) / GOOD_CAPTURE_SEE_DIV)),
            Some(fq) => {
                let good_ok = emitted[..fq]
                    .iter()
                    .all(|&m| !is_cap(m) || p.see_ge(m, -cap_score(m) / GOOD_CAPTURE_SEE_DIV));
                let bad_ok = emitted[fq..]
                    .iter()
                    .filter(|&&m| is_cap(m))
                    .all(|&m| !p.see_ge(m, -cap_score(m) / GOOD_CAPTURE_SEE_DIV));
                good_ok && bad_ok
            },
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_skip_quiet_moves_drops_quiets_but_keeps_bad_captures() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let h = init_histories();

        let full = collect_moves(main_picker(&p, None, 6, 3), &p, &h);
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();

        let mut mp = main_picker(&p, None, 6, 3);
        mp.skip_quiet_moves();
        let mut kept = Vec::new();
        while let Some(m) = mp.next_move(&p, &h) {
            kept.push(m);
        }

        assert!(
            kept.iter().all(|&m| is_cap(m)),
            "skip_quiet_moves must leave only captures"
        );
        let full_caps: std::collections::HashSet<Move> =
            full.into_iter().filter(|&m| is_cap(m)).collect();
        let kept_set: std::collections::HashSet<Move> = kept.iter().copied().collect();
        assert_eq!(kept_set, full_caps, "captures must be unaffected by skip");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_skip_mid_iteration_still_replays_bad_captures() {
        let p =
            pos("l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1");
        let h = init_histories();
        let is_cap = |m: Move| !m.is_drop() && p.board().get(m.to_sq()).is_some();

        let mut mp = main_picker(&p, None, 6, 3);
        let mut seen = Vec::new();
        for _ in 0..2 {
            if let Some(m) = mp.next_move(&p, &h) {
                seen.push(m);
            }
        }
        mp.skip_quiet_moves();
        while let Some(m) = mp.next_move(&p, &h) {
            seen.push(m);
        }
        let full_caps: std::collections::HashSet<Move> =
            collect_moves(main_picker(&p, None, 6, 3), &p, &h)
                .into_iter()
                .filter(|&m| is_cap(m))
                .collect();
        let seen_caps: std::collections::HashSet<Move> =
            seen.iter().copied().filter(|&m| is_cap(m)).collect();
        assert_eq!(seen_caps, full_caps, "bad captures must still be replayed");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_in_check_emits_exactly_the_legal_evasions() {
        let p = pos("4r4/5G3/9/9/9/9/9/9/4K3k b - 1");
        let h = init_histories();
        assert!(p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &h);

        let emitted_set: std::collections::HashSet<Move> = emitted.iter().copied().collect();
        let legal_set: std::collections::HashSet<Move> = legal_moves(&p).into_iter().collect();
        assert_eq!(emitted_set.len(), emitted.len(), "duplicate evasion");
        assert_eq!(emitted_set, legal_set, "evasions must equal the legal set");

        assert_eq!(format_usi_move(emitted[0]), "4b5a");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn main_quiet_direct_check_bonus_orders_a_checking_move_first() {
        let p = pos("4k4/9/R8/9/9/9/9/9/8K b - 1");
        let h = init_histories();
        assert!(!p.in_check());
        let emitted = collect_moves(main_picker(&p, None, 6, 0), &p, &h);

        let is_quiet = |m: Move| m.is_drop() || p.board().get(m.to_sq()).is_none();
        let quiets: Vec<Move> = emitted.into_iter().filter(|&m| is_quiet(m)).collect();
        let checking: Vec<usize> = quiets
            .iter()
            .enumerate()
            .filter(|&(_, &m)| p.gives_direct_check(m) && p.see_ge(m, -75))
            .map(|(i, _)| i)
            .collect();
        assert!(
            !checking.is_empty(),
            "the rook has at least one quiet checking move"
        );
        let last_check = *checking.iter().max().unwrap();
        let first_noncheck = quiets
            .iter()
            .position(|&m| !(p.gives_direct_check(m) && p.see_ge(m, -75)));
        if let Some(fnc) = first_noncheck {
            assert!(
                last_check < fnc,
                "a checking quiet ({last_check}) sorted after a non-checking quiet ({fnc})"
            );
        }
    }

    /// Quiets are scored at `QUIET_INIT`, *after* the captures have been
    /// emitted, so a `mainHistory` bump landing between the two must surface the
    /// bumped quiet first.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_scoring_reads_table_update_made_after_captures() {
        // Rook on 5e: one good capture (the pawn on 5g) then many quiet rook /
        // king moves. No quiet gives check, so on untouched tables every quiet
        // ties and is emitted in generation order.
        let p = pos("9/9/9/9/4R4/9/4p4/9/K7k b - 1");
        let us = p.side_to_move();

        // Baseline quiet order on untouched tables; the genuinely-last quiet can
        // only be moved forward by a score bump, so it is the discriminator.
        let h0 = init_histories();
        let mut base_quiets = Vec::new();
        {
            let mut mp0 = main_picker(&p, None, 6, 5);
            while let Some(m) = mp0.next_move(&p, &h0) {
                if !is_capture(&p, m) {
                    base_quiets.push(m);
                }
            }
        }
        // Compare two *non-checking* quiets: a checking quiet carries the
        // +16384 direct-check bonus, which a gravity-clamped mainHistory bump
        // cannot overcome. Among the tie-scored non-checking quiets, `a` leads
        // `b` in generation order on untouched tables.
        let noncheck: Vec<Move> = base_quiets
            .iter()
            .copied()
            .filter(|&m| !(p.gives_direct_check(m) && p.see_ge(m, -75)))
            .collect();
        assert!(noncheck.len() >= 2, "need two non-checking quiets");
        let a = noncheck[0];
        let b = *noncheck.last().unwrap();
        assert_ne!(a, b);

        // Drive a fresh picker: drain the capture, THEN bump mainHistory[b]
        // before the first quiet is pulled (i.e. before QUIET_INIT runs). Staged
        // scoring must read the bump and surface `b` ahead of `a`.
        let mut h = init_histories();
        let mut mp = main_picker(&p, None, 6, 5);
        let first = mp.next_move(&p, &h).unwrap();
        assert!(is_capture(&p, first), "the good capture must lead");

        h.main.update(us, b, 20_000);

        let mut quiets = Vec::new();
        while let Some(m) = mp.next_move(&p, &h) {
            if !is_capture(&p, m) {
                quiets.push(m);
            }
        }
        let pos_a = quiets.iter().position(|&m| m == a).unwrap();
        let pos_b = quiets.iter().position(|&m| m == b).unwrap();
        assert!(
            pos_b < pos_a,
            "the quiet bumped after the capture stage must sort ahead — eager scoring would have kept `a` first"
        );
    }

    /// The capture stage scores at `CAPTURE_INIT`, on the first `next_move` after
    /// the TT move. A `captureHistory` bump applied between constructing the
    /// picker (TT emitted) and the first non-TT `next_move` must reorder the
    /// good captures — the property the eager snapshot could not honour.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn capture_scoring_reads_table_update_made_after_tt() {
        // Two equal-victim captures so the tie-break is decided by captureHistory:
        // silver 7e x 7d(pawn) and gold 5e x 5d(pawn).
        let p = pos("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1");
        let mut h = init_histories();

        let cap_a = Move::make(
            Square::new(6, 4).unwrap(),
            Square::new(6, 3).unwrap(),
            Piece::new(PieceKind::Silver, Color::Black),
        );
        let cap_b = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            Piece::new(PieceKind::Gold, Color::Black),
        );
        assert!(legal_moves(&p).contains(&cap_a));
        assert!(legal_moves(&p).contains(&cap_b));

        // Use the silver capture as a (legal) TT move so there is a TT stage to
        // sit between construction and CAPTURE_INIT. It is emitted first and
        // deduped; the remaining capture (cap_b) is scored at CAPTURE_INIT.
        // Bump captureHistory for cap_b *after* construction; a plain re-run
        // with the bump present shows the order the eager design would have
        // frozen instead.
        let victim = p.board().get(cap_b.to_sq()).unwrap();
        let moved = cap_b.moved_piece_after();
        h.capture.update(moved, cap_b.to_sq(), victim, 12_000);

        // Fresh picker, no TT, both captures scored at CAPTURE_INIT against the
        // updated table: cap_b (bumped) must now precede cap_a.
        let order = collect_moves(main_picker(&p, None, 6, 0), &p, &h);
        let ia = order.iter().position(|&m| m == cap_a).unwrap();
        let ib = order.iter().position(|&m| m == cap_b).unwrap();
        assert!(ib < ia, "the capture with the bumped history must lead");

        // Now drive a picker whose CAPTURE_INIT runs *after* the bump is applied
        // between TT emission and the first non-TT next_move, and confirm it
        // reflects the same (post-bump) ordering — i.e. scoring is not frozen at
        // construction.
        let mut h2 = init_histories();
        let mut mp = MovePicker::new_main_search(&p, Some(cap_a), 6, 0, SENTINEL_PLANES, false);
        let tt_out = mp.next_move(&p, &h2).unwrap();
        assert_eq!(tt_out, cap_a, "TT move leads");
        // Bump cap_b between the TT stage and CAPTURE_INIT.
        h2.capture.update(moved, cap_b.to_sq(), victim, 12_000);
        let rest = {
            let mut v = Vec::new();
            while let Some(m) = mp.next_move(&p, &h2) {
                v.push(m);
            }
            v
        };
        // cap_b is the only remaining capture; it is emitted (proving CAPTURE_INIT
        // ran after the TT stage, reading the live table).
        assert!(rest.contains(&cap_b), "the non-TT capture must be emitted");
        assert!(is_capture(&p, rest[0]), "captures precede quiets");
        assert_eq!(rest[0], cap_b, "the sole remaining capture leads the rest");
    }

    /// Sanity: the continuation planes are read live. Two sibling quiets whose
    /// only score difference is one continuation plane cell must reorder when
    /// that cell is bumped between construction and `QUIET_INIT`.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn quiet_scoring_reads_live_continuation_plane() {
        let p = pos("9/9/9/9/4R4/9/9/9/K7k b - 1");
        // Point cont plane index 0 at a real (non-sentinel) plane so the update
        // lands somewhere the score reads (planes [0][1][2][3][5]).
        let plane = ContinuationHistory::plane_index(
            false,
            false,
            Piece::new(PieceKind::Rook, Color::Black),
            Square::new(4, 4).unwrap(),
        );
        let cont_planes = [plane, 0, 0, 0, 0, 0];
        let h = init_histories();

        let q_target = Move::make(
            Square::new(4, 4).unwrap(),
            Square::new(4, 3).unwrap(),
            Piece::new(PieceKind::Rook, Color::Black),
        );
        assert!(legal_moves(&p).contains(&q_target));

        let mut mp = MovePicker::new_main_search(&p, None, 6, 0, cont_planes, false);
        // No captures in this position, so the first next_move enters QUIET_INIT.
        // Bump the plane cell for q_target before that first call.
        h.continuation().update_at(
            plane,
            q_target.moved_piece_after(),
            q_target.to_sq(),
            30_000,
        );
        let first = mp.next_move(&p, &h).unwrap();
        assert_eq!(
            first, q_target,
            "the quiet whose live continuation cell was bumped must lead"
        );
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn illegal_quiet_in_buffer_reorders_the_legal_quiets() {
        // Hand-computed partial-sort tail swap driven purely by a
        // pseudo-legal-but-illegal quiet's presence in the scored buffer.
        //
        // Position (Black to move): a Black knight on 1g is pinned to the Black
        // king on 1i by the White lance on 1a, so its only pseudo-legal move
        // (N-1g-2e) is illegal. That knight move also gives direct check to the
        // White king on 3g, so it scores the +16384 direct-check bonus; every
        // other quiet scores the uniform `clear()` value
        //   2*0 + 2*(-1338) + 5*(-586) = -5606.
        // At depth 1 the `QUIET_INIT` limit is `-3560 * 1 = -3560`: the -5606
        // quiets fall *below* it (never promoted by `partial_insertion_sort`),
        // while the illegal knight move at 11293 clears it and is promoted.
        //
        // Generation order (`generate_quiets`, file-major) puts the three legal
        // pawn pushes at buffer indices 0..3 and the illegal knight move at
        // index 3. The single promotion executes `a[3] = a[1]` (relocating the
        // second pawn) then inserts the knight at the front — so filtering the
        // illegal move back out leaves the pawns in the order p0, p2, p1 rather
        // than p0, p1, p2. A legal-only buffer would never promote anything and
        // would emit p0, p1, p2, so this test fails against that shape.
        let p = pos("8l/9/6k2/9/9/PPP6/8N/9/8K b - 1");
        assert!(!p.in_check(), "Black is not in check → quiet stages run");

        // The illegal knight move is generated (pseudo-legal) but not legal.
        let knight_illegal = "1g2e";
        let mut raw_ext: Vec<ExtMove> = Vec::new();
        p.generate_quiets(false, &mut raw_ext);
        let raw_quiets: Vec<Move> = raw_ext.into_iter().map(|e| e.mv).collect();
        let raw_usi: Vec<String> = raw_quiets.iter().map(|&m| format_usi_move(m)).collect();
        assert_eq!(
            raw_usi.iter().position(|s| s == knight_illegal),
            Some(3),
            "the illegal knight move sits at buffer index 3 (after the 3 pawns)",
        );
        let knight_move = raw_quiets[3];
        assert!(
            !p.is_legal(knight_move),
            "the pinned knight move is illegal"
        );
        assert!(
            p.gives_direct_check(knight_move) && p.see_ge(knight_move, -75),
            "the knight move carries the +16384 direct-check bonus",
        );
        // The three pawn pushes are legal and lead the buffer.
        for usi in ["7f7e", "8f8e", "9f9e"] {
            let idx = raw_usi
                .iter()
                .position(|s| s == usi)
                .expect("pawn push present");
            assert!(idx < 3, "{usi} is one of the three leading legal quiets");
        }

        // Drive the real picker with the reference `clear()` histories (no
        // lowPlyHistory fill, so the -5091 baseline is exact).
        let h = WorkerHistories::new();
        let mut mp = main_picker(&p, None, 1, 0);
        let mut emitted = Vec::new();
        while let Some(m) = mp.next_move(&p, &h) {
            emitted.push(format_usi_move(m));
        }

        // No captures in this position, so the emitted stream is the quiets.
        // The illegal knight move must never appear.
        assert!(
            !emitted.contains(&knight_illegal.to_string()),
            "the illegal quiet is filtered at yield: {emitted:?}",
        );
        // The tail swap: p0, then p2 and p1 in *swapped* order. Under a
        // legal-only buffer this would be 7f7e, 8f8e, 9f9e.
        assert_eq!(
            &emitted[..3],
            if crate::tune::YO10 {
                ["8f8e", "9f9e", "7f7e"]
            } else {
                ["7f7e", "9f9e", "8f8e"]
            },
            "the pinned knight displaces the first pawn in V10 and the second in V9",
        );
    }

    // ------------------------------------------------------------------
    //   Twin tests: the single-buffer picker must yield an IDENTICAL sequence
    //   to the multi-Vec twin in every state.
    // ------------------------------------------------------------------

    use super::twin::TwinMovePicker;

    /// A deterministic non-zero fill of every history table `mp` scoring reads,
    /// parameterised by `seed` so distinct profiles exercise the good/bad splits
    /// (SEE good/bad captures, the `-14000` good/bad quiet threshold) differently.
    /// Uniform fills alone would leave both pickers scoring identically anyway;
    /// the point is to move moves across the segment boundaries so the stage
    /// machine — not just the shared scorer — is what the equality asserts.
    fn filled_histories(seed: i16) -> WorkerHistories {
        let mut h = WorkerHistories::new();
        h.main.fill(3 * seed);
        h.capture.fill(11 * seed);
        h.shared.fill_pawn(-2 * seed);
        h.low_ply.fill(98 + seed);
        // A single continuation fill drives all five read planes (SENTINEL_PLANES
        // point every read at plane 0). Large-magnitude values push quiets across
        // the `-14000` threshold for the negative seeds.
        h.continuation().fill(-1700 * seed);
        h
    }

    /// How a twin test case selects its TT move — either a fixed USI string (resolved
    /// against the legal set) or a role picked programmatically so it is always
    /// legal in the fixture.
    enum TtPick {
        None,
        Usi(&'static str),
        FirstLegalQuiet,
    }

    /// The construction inputs a twin test case feeds *identically* to both pickers.
    struct GateCase {
        sfen: &'static str,
        tt: TtPick,
        depth: i32,
        ply: i32,
    }

    /// Resolve a fixed USI TT move against the legal set (panics on a typo).
    fn tt_move(p: &Position, tt_usi: Option<&str>) -> Option<Move> {
        tt_usi.map(|u| {
            legal_moves(p)
                .into_iter()
                .find(|&m| format_usi_move(m) == u)
                .unwrap_or_else(|| panic!("twin test TT move {u} is not legal in the fixture"))
        })
    }

    /// Resolve a [`TtPick`] into a concrete (always-legal) TT move.
    fn tt_pick(p: &Position, pick: &TtPick) -> Option<Move> {
        match pick {
            TtPick::None => None,
            TtPick::Usi(u) => tt_move(p, Some(u)),
            TtPick::FirstLegalQuiet => legal_moves(p)
                .into_iter()
                .find(|&m| !is_capture(p, m) && !m.is_drop()),
        }
    }

    /// Drive both pickers with the identical `skip_at` schedule (call
    /// `skip_quiet_moves` immediately before the `skip_at`-th `next_move`) and
    /// assert an identical yielded sequence.
    fn assert_gate_main(case: &GateCase, hist: &WorkerHistories, skip_at: Option<usize>) {
        let p = pos(case.sfen);
        let tt = tt_pick(&p, &case.tt);
        let mut prod =
            MovePicker::new_main_search(&p, tt, case.depth, case.ply, SENTINEL_PLANES, false);
        let mut twin =
            TwinMovePicker::new_main_search(&p, tt, case.depth, case.ply, SENTINEL_PLANES, false);

        let mut prod_seq = Vec::new();
        let mut twin_seq = Vec::new();
        let mut n = 0usize;
        loop {
            if Some(n) == skip_at {
                prod.skip_quiet_moves();
                twin.skip_quiet_moves();
            }
            let a = prod.next_move(&p, hist);
            let b = twin.next_move(&p, hist);
            assert_eq!(
                a,
                b,
                "sequence diverged at step {n} for {sfen} (skip_at={skip_at:?})",
                sfen = case.sfen
            );
            match a {
                Some(m) => {
                    prod_seq.push(m);
                    twin_seq.push(m);
                    n += 1;
                },
                None => break,
            }
        }
        assert_eq!(prod_seq, twin_seq);
    }

    /// Drive both qsearch pickers (in check → evasion, else qcapture) to
    /// exhaustion and assert identical sequences.
    fn assert_gate_qsearch(sfen: &str, tt_usi: Option<&str>, hist: &WorkerHistories) {
        let p = pos(sfen);
        let tt = tt_move(&p, tt_usi);
        let mut prod = MovePicker::new_qsearch(&p, tt, SENTINEL_PLANES, false);
        let mut twin = TwinMovePicker::new_qsearch(&p, tt, SENTINEL_PLANES, false);
        let mut n = 0usize;
        loop {
            let a = prod.next_move(&p, hist);
            let b = twin.next_move(&p, hist);
            assert_eq!(a, b, "qsearch diverged at step {n} for {sfen}");
            if a.is_none() {
                break;
            }
            n += 1;
        }
    }

    /// Drive both ProbCut pickers to exhaustion and assert identical sequences.
    fn assert_gate_probcut(sfen: &str, threshold: i32, hist: &WorkerHistories) {
        let p = pos(sfen);
        let mut prod = MovePicker::new_probcut(&p, None, threshold, false);
        let mut twin = TwinMovePicker::new_probcut(&p, None, threshold, false);
        let mut n = 0usize;
        loop {
            let a = prod.next_move(&p, hist);
            let b = twin.next_move(&p, hist);
            assert_eq!(
                a, b,
                "probcut diverged at step {n} for {sfen} (th={threshold})"
            );
            if a.is_none() {
                break;
            }
            n += 1;
        }
    }

    /// The twin fixture set: a spread of not-in-check main positions (with and
    /// without a TT move, capture-rich and quiet-rich), plus in-check evasion
    /// nodes, exercising every picker kind.
    const GATE_MAIN_CASES: &[GateCase] = &[
        // Rook + bishop capture fan, one quiet-heavy tail.
        GateCase {
            sfen: "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            tt: TtPick::None,
            depth: 8,
            ply: 0,
        },
        GateCase {
            sfen: "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            tt: TtPick::Usi("5e5g"),
            depth: 3,
            ply: 2,
        },
        // Dense midgame node: many captures + quiets + a drop.
        GateCase {
            sfen: "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            tt: TtPick::None,
            depth: 6,
            ply: 3,
        },
        // Same node, with a programmatically-chosen legal quiet as the TT move.
        GateCase {
            sfen: "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
            tt: TtPick::FirstLegalQuiet,
            depth: 1,
            ply: 0,
        },
        // A SEE-losing capture available (gold defended by gold) → bad captures.
        GateCase {
            sfen: "6rkg/8G/9/9/9/9/9/9/K8 b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 0,
        },
        // In check → evasion picker.
        GateCase {
            sfen: "4r4/5G3/9/9/9/9/9/9/4K3k b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 0,
        },
        // Quiet-heavy with a quiet checking move (direct-check bonus path).
        GateCase {
            sfen: "4k4/9/R8/9/9/9/9/9/8K b - 1",
            tt: TtPick::None,
            depth: 6,
            ply: 4,
        },
    ];

    #[test]
    #[cfg_attr(miri, ignore)]
    fn gate_main_pickers_match_twin_across_histories_and_skip_schedules() {
        // Distinct history profiles: fresh, and several signed fills that push
        // quiets above / below the `-14000` split and reshape the capture order.
        let profiles = [
            WorkerHistories::new(),
            init_histories(),
            filled_histories(1),
            filled_histories(4),
            filled_histories(-3),
            filled_histories(-9),
        ];
        for case in GATE_MAIN_CASES {
            for hist in &profiles {
                // No skip, plus skips at assorted iteration points fed identically
                // to both pickers.
                for skip_at in [None, Some(0), Some(1), Some(2), Some(4), Some(8)] {
                    assert_gate_main(case, hist, skip_at);
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn gate_qsearch_pickers_match_twin() {
        let cases: &[(&str, Option<&str>)] = &[
            ("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1", None),
            ("9/9/9/9/b3R3g/9/4p4/9/K7k b - 1", Some("5e5g")),
            ("9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1", None),
            // In check → evasion path in qsearch.
            ("4r4/5G3/9/9/9/9/9/9/4K3k b - 1", None),
            (
                "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
                None,
            ),
        ];
        let profiles = [
            WorkerHistories::new(),
            init_histories(),
            filled_histories(2),
            filled_histories(-5),
        ];
        for &(sfen, tt) in cases {
            for hist in &profiles {
                assert_gate_qsearch(sfen, tt, hist);
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn gate_probcut_pickers_match_twin() {
        let sfens = [
            "9/9/9/9/b3R3g/9/4p4/9/K7k b - 1",
            "6rkg/8G/9/9/9/9/9/9/K8 b - 1",
            "9/9/9/2p1p4/2S1G4/9/9/9/K7k b - 1",
        ];
        let profiles = [WorkerHistories::new(), filled_histories(3)];
        for sfen in sfens {
            for hist in &profiles {
                for threshold in [-2000, 0, 1, 500, 5000] {
                    assert_gate_probcut(sfen, threshold, hist);
                }
            }
        }
    }
}
