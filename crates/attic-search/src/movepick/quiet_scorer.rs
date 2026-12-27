//! Node-scoped quiet-move scorer (`QuietScorer`), pipelining `piece_to_index`
//! and prefetching history entries 2 moves ahead.

use std::sync::atomic::{AtomicI16, Ordering};

use attic_state::board::{PATTERN_COUNT, pat};
use attic_state::{Bitboard, CheckSquares, ExtMove, Move, Position};

#[cfg(test)]
use crate::history::piece_to_index;
use crate::history::{
    LOW_PLY_HISTORY_SIZE, MOVE16_NB, PIECE_BASE_OF_FIELD, PIECE_TO_LEN, move16_index,
};

/// Unchecked `[pc][to]` index for well-formed generated moves, dropping the
/// per-move runtime assert in `piece_to_index`.
#[inline(always)]
unsafe fn piece_to_index_unchecked(m: Move) -> usize {
    let to = m.to_sq().index() as usize;
    let base = PIECE_BASE_OF_FIELD[((m.to_bits() >> 16) & 0x1F) as usize] as usize;
    let i = base + to;
    debug_assert!(
        i < PIECE_TO_LEN,
        "piece_to_index_unchecked: malformed move data"
    );
    i
}
use crate::rijin::NodeThreats;
use crate::tune::T;
use crate::update::WorkerHistories;

/// `score<QUIETS>`, with every table it reads resolved once per node.
pub(super) struct QuietScorer<'a> {
    main: &'a [i16; MOVE16_NB],
    pawn: &'a [AtomicI16; PIECE_TO_LEN],
    cont: [&'a [AtomicI16; PIECE_TO_LEN]; 5],
    low_ply: Option<&'a [i16; MOVE16_NB]>,
    ply: i32,
    lesser: [Bitboard; PATTERN_COUNT],
    from_threatened: Bitboard,
}

impl<'a> QuietScorer<'a> {
    pub(super) fn new(
        pos: &Position,
        ply: i32,
        hist: &'a WorkerHistories,
        cont_planes: [usize; 6],
        threats: &mut NodeThreats,
    ) -> Self {
        let cont = hist.continuation();
        let us = pos.side_to_move();
        let (lesser, from_threatened) = if crate::tune::RIJIN_OR_V10 {
            let lesser = threats.lesser(pos);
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
    fn prefetch_idx(&self, _idx: usize) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch(self.pawn.as_ptr().add(_idx).cast(), _MM_HINT_T0);
            _mm_prefetch(self.cont[0].as_ptr().add(_idx).cast(), _MM_HINT_T0);
            _mm_prefetch(self.cont[1].as_ptr().add(_idx).cast(), _MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "prfm pldl1keep, [{p}]",
                "prfm pldl1keep, [{c0}]",
                "prfm pldl1keep, [{c1}]",
                p = in(reg) self.pawn.as_ptr().add(_idx),
                c0 = in(reg) self.cont[0].as_ptr().add(_idx),
                c1 = in(reg) self.cont[1].as_ptr().add(_idx),
                options(nostack, readonly, preserves_flags),
            );
        }
    }

    #[inline(always)]
    fn score_base(
        &self,
        pos: &Position,
        m: Move,
        cs: &CheckSquares,
        raw: usize,
        pc_to: usize,
    ) -> i32 {
        const EXACT_INT_WEIGHTS: bool =
            T.mp_quiet_main_q8 % 256 == 0 && T.mp_quiet_pawn_q8 % 256 == 0;
        // SAFETY: `pc_to < PIECE_TO_LEN` is guaranteed by `piece_to_index`.
        let ld = |t: &[AtomicI16; PIECE_TO_LEN]| unsafe {
            t.get_unchecked(pc_to).load(Ordering::Relaxed) as i32
        };
        let (pw, csum) = (
            ld(self.pawn),
            ld(self.cont[0])
                + ld(self.cont[1])
                + ld(self.cont[2])
                + ld(self.cont[3])
                + ld(self.cont[4]),
        );
        let mut value = if EXACT_INT_WEIGHTS {
            let mut v = (T.mp_quiet_main_q8 / 256) * self.main[raw] as i32
                + (T.mp_quiet_pawn_q8 / 256) * pw
                + csum;
            if cs.gives_direct_check(m) && pos.see_ge(m, T.mp_quiet_check_see) {
                v += T.mp_quiet_check_bonus;
            }
            v
        } else {
            let mut q8 =
                T.mp_quiet_main_q8 * self.main[raw] as i32 + T.mp_quiet_pawn_q8 * pw + 256 * csum;
            if cs.gives_direct_check(m) && pos.see_ge(m, T.mp_quiet_check_see) {
                q8 += 256 * T.mp_quiet_check_bonus;
            }
            q8 / 256
        };
        if crate::tune::RIJIN_OR_V10 {
            let pt = ((m.to_bits() >> 16) & 0x0F) as usize;
            let from_threatened = !m.is_drop() && self.from_threatened.test(m.from_sq());
            let pat = PAT_OF_PT[pt];
            debug_assert!(pat < PATTERN_COUNT);
            // SAFETY: `m` is a well-formed move whose piece-type nibble maps to `< PATTERN_COUNT`.
            let to_threatened = unsafe { self.lesser.get_unchecked(pat) }.test(m.to_sq());
            value += VALUE_X20_OF_PT[pt] * (from_threatened as i32 - to_threatened as i32);
        }
        value
    }

    #[inline(always)]
    pub(super) fn score_slice(
        &self,
        pos: &Position,
        check_squares: &CheckSquares,
        slice: &mut [ExtMove],
    ) {
        let len = slice.len();
        if len == 0 {
            return;
        }
        // SAFETY: every move in `slice` is produced by the move generator and has a valid piece field.
        let mut p0 = unsafe { piece_to_index_unchecked(slice.get_unchecked(0).mv) };
        let mut p1 = if len > 1 {
            unsafe { piece_to_index_unchecked(slice.get_unchecked(1).mv) }
        } else {
            0
        };
        if let Some(low_ply) = self.low_ply {
            const LOW_PLY_RECIP: [i64; LOW_PLY_HISTORY_SIZE] = [
                ((1i64 << 40) + 255) / 256,
                ((1i64 << 40) + 511) / 512,
                ((1i64 << 40) + 767) / 768,
                ((1i64 << 40) + 1023) / 1024,
                ((1i64 << 40) + 1279) / 1280,
            ];
            let scale = T.mp_lowply_q8 as i64 * LOW_PLY_RECIP[self.ply as usize];
            for i in 0..len {
                let pc_to = p0;
                p0 = p1;
                if i + 2 < len {
                    p1 = unsafe { piece_to_index_unchecked(slice.get_unchecked(i + 2).mv) };
                    self.prefetch_idx(p1);
                }
                let entry = unsafe { slice.get_unchecked_mut(i) };
                let mv = entry.mv;
                let raw = move16_index(mv);
                let v = low_ply[raw] as i64;
                let bias = (v >> 63) & ((1i64 << 40) - 1);
                entry.value = self.score_base(pos, mv, check_squares, raw, pc_to)
                    + ((v * scale + bias) >> 40) as i32;
            }
        } else {
            for i in 0..len {
                let pc_to = p0;
                p0 = p1;
                if i + 2 < len {
                    p1 = unsafe { piece_to_index_unchecked(slice.get_unchecked(i + 2).mv) };
                    self.prefetch_idx(p1);
                }
                let entry = unsafe { slice.get_unchecked_mut(i) };
                let mv = entry.mv;
                let raw = move16_index(mv);
                entry.value = self.score_base(pos, mv, check_squares, raw, pc_to);
            }
        }
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn score(&self, pos: &Position, m: Move, check_squares: &CheckSquares) -> i32 {
        let raw = move16_index(m);
        let mut value = self.score_base(pos, m, check_squares, raw, piece_to_index(m));
        if let Some(low_ply) = self.low_ply {
            value += T.mp_lowply_q8 * low_ply[raw] as i32 / (256 * (1 + self.ply));
        }
        value
    }
}

/// Direct attack-pattern lookup indexed by the 4-bit piece-type nibble of a packed `Move`.
pub(super) const PAT_OF_PT: [usize; 16] = [
    PATTERN_COUNT, // 0: invalid
    pat::PAWN,
    pat::LANCE,
    pat::KNIGHT,
    pat::SILVER,
    pat::BISHOP,
    pat::ROOK,
    pat::GOLD,
    pat::KING,
    pat::GOLD, // 9..=12: pro pawn/lance/knight/silver
    pat::GOLD,
    pat::GOLD,
    pat::GOLD,
    pat::HORSE,
    pat::DRAGON,
    PATTERN_COUNT, // 15: invalid
];

/// Direct `piece_value(moved) * 20` lookup indexed by the 4-bit piece-type nibble of a packed `Move`.
pub(super) const VALUE_X20_OF_PT: [i32; 16] = [
    0,
    90 * 20,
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
    0,
];
