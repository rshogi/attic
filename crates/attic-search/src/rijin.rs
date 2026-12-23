//! What Rijin 1.0 changes in YaneuraOu 9.96's search, for the build of its shape
//! (`sfnn_halfkahm2txd_768_15_32_k3k3`, which turns this crate's `rijin` feature on).
//!
//! Rijin is built with `-DENG_REP2 -DENG_YP1 -DENG_YP2 -DENG_YP3 -DENG_YP4 -DENG_HISTPF
//! -DENG_QDECAY -DENG_QDECAY_DEFAULT=1 -DBULLETOU_RELEASE`. Of those:
//!
//! * the SPSA-tuned constants live in `crate::tune::RIJIN`, selected as `T`
//!   when this crate is built for Rijin's shape;
//! * `ENG_YP1` (four YaneuraOu 10 search changes), `ENG_YP2` (the capture history split by
//!   whether the target square is attacked, and the quiet ordering by "threatened by a lesser
//!   piece"), `ENG_YP4` (the declaration-win marker in the transposition table) are
//!   behaviour, gated at their sites on `cfg!(feature = "rijin")`; the threat bitboards
//!   `ENG_YP2` reads are [`threats`];
//! * `ENG_QDECAY` is [`QuietDecay`], the decay of the static evaluation over a run of plies
//!   without progress, with the transposition-table key it changes;
//! * `ENG_YP3`, `ENG_REP2` and `ENG_HISTPF` change no value: they hoist table rows, take a
//!   shortcut through the state chain and prefetch history lines.

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
    lance_attacks, rook_attacks, silver_attacks,
};
use attic_state::board::{PATTERN_COUNT, pat};
use attic_state::{Bitboard, Position};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

/// Rijin's `QuietDecay` (after an idea of tayayan's): once more than `start` plies have gone
/// by without a pawn move, a capture or a drop (`Position::quiet_ply`), the static evaluation
/// shrinks linearly to zero at `end`; and, so that the table does not mix the two, the
/// transposition-table key of such a position changes every `bucket` plies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuietDecay {
    pub on: bool,
    pub start: i32,
    pub end: i32,
    pub bucket: i32,
}

impl QuietDecay {
    /// Rijin 1.0's release defaults (`ENG_QDECAY_DEFAULT=1`).
    pub const RIJIN: QuietDecay = QuietDecay {
        on: true,
        start: 16,
        end: 24,
        bucket: 4,
    };

    /// Off: the evaluation and the key are YaneuraOu's.
    pub const OFF: QuietDecay = QuietDecay {
        on: false,
        ..Self::RIJIN
    };

    /// `BulletOuQD::apply`: the static evaluation `v` of a position `q` quiet plies in.
    #[inline]
    pub fn apply(&self, q: i32, v: i32) -> i32 {
        if !self.on || q <= self.start {
            v
        } else if q >= self.end {
            0
        } else {
            v * (self.end - q) / (self.end - self.start)
        }
    }

    /// `BulletOuQD::key`: the transposition-table key of a position with key `k`, `q` quiet
    /// plies in. Bit 0 of the key is left alone.
    #[inline]
    pub fn key(&self, q: i32, k: u64) -> u64 {
        if !self.on || q <= self.start {
            return k;
        }
        let b = 1 + (q.min(self.end) - self.start - 1) / self.bucket.max(1);
        k ^ (make_key(0x5144u64.wrapping_add(b as u64)) & !1)
    }
}

impl Default for QuietDecay {
    fn default() -> Self {
        Self::RIJIN
    }
}

// The settings every new search reads, as Rijin keeps them in globals its USI options write.
static QD_ON: AtomicBool = AtomicBool::new(QuietDecay::RIJIN.on);
static QD_START: AtomicI32 = AtomicI32::new(QuietDecay::RIJIN.start);
static QD_END: AtomicI32 = AtomicI32::new(QuietDecay::RIJIN.end);
static QD_BUCKET: AtomicI32 = AtomicI32::new(QuietDecay::RIJIN.bucket);

impl QuietDecay {
    /// The settings the USI layer last installed ([`Self::install`]), Rijin's defaults until
    /// then.
    pub fn current() -> QuietDecay {
        QuietDecay {
            on: QD_ON.load(Ordering::Relaxed),
            start: QD_START.load(Ordering::Relaxed),
            end: QD_END.load(Ordering::Relaxed),
            bucket: QD_BUCKET.load(Ordering::Relaxed),
        }
    }

    /// Make these the settings later searches read.
    pub fn install(self) {
        QD_ON.store(self.on, Ordering::Relaxed);
        QD_START.store(self.start, Ordering::Relaxed);
        QD_END.store(self.end, Ordering::Relaxed);
        QD_BUCKET.store(self.bucket, Ordering::Relaxed);
    }
}

/// YaneuraOu's `make_key`: one step of a linear congruential generator.
#[inline]
const fn make_key(seed: u64) -> u64 {
    seed.wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407)
}

/// The side not to move's attacks (`Position::threats_by`), seen through the king of the side
/// to move: per attack pattern (indexed by [`pat`]), and all of them together.
pub struct Threats {
    pub by: [Bitboard; PATTERN_COUNT],
    pub all: Bitboard,
}

/// `compute_threats` (YaneuraOu 10, `ENG_YP2`).
///
/// # Panics
/// Panics if the side to move has no king.
#[inline(always)]
fn union_attacks(bb: Bitboard, mut f: impl FnMut(attic_state::Square) -> Bitboard) -> Bitboard {
    bb.squares().fold(Bitboard::EMPTY, |acc, sq| acc | f(sq))
}

pub fn threats(pos: &Position) -> Threats {
    let board = pos.board();
    let us = pos.side_to_move();
    let them = us.flip();
    let our_king = pos.king_square(us).expect("the side to move has a king");
    let occ = board.occupied().and_not(Bitboard::from_square(our_king));
    let of = |p: usize| board.pieces_pattern(them, p);
    let mut by = [Bitboard::EMPTY; PATTERN_COUNT];
    by[pat::PAWN] = of(pat::PAWN).pawn_advance(them);
    by[pat::LANCE] = union_attacks(of(pat::LANCE), |s| lance_attacks(them, s, occ));
    by[pat::KNIGHT] = union_attacks(of(pat::KNIGHT), |s| knight_attacks(them, s));
    by[pat::SILVER] = union_attacks(of(pat::SILVER), |s| silver_attacks(them, s));
    by[pat::GOLD] = union_attacks(of(pat::GOLD), |s| gold_attacks(them, s));
    by[pat::BISHOP] = union_attacks(of(pat::BISHOP), |s| bishop_attacks(s, occ));
    by[pat::ROOK] = union_attacks(of(pat::ROOK), |s| rook_attacks(s, occ));
    by[pat::HORSE] = union_attacks(of(pat::HORSE), |s| horse_attacks(s, occ));
    by[pat::DRAGON] = union_attacks(of(pat::DRAGON), |s| dragon_attacks(s, occ));
    by[pat::KING] = pos
        .king_square(them)
        .map_or(Bitboard::EMPTY, |s| king_attacks(them, s));
    let all = by.iter().fold(Bitboard::EMPTY, |a, &b| a | b);
    Threats { by, all }
}

/// [`threats`] of one search node, computed the first time the node reads it and kept for
/// the rest of the node.
///
/// The search and the move pickers it builds at a node (ProbCut's and the main or
/// quiescence one) all read the same position, the board being restored around every move
/// they try, so one value serves them all (the reference's lazily filled `st->threats`).
/// Only Rijin's and the 10.00beta searches read it; every other build carries nothing.
#[derive(Default)]
pub struct NodeThreats {
    #[cfg(any(feature = "rijin", feature = "yo10"))]
    cached: Option<Threats>,
}

impl NodeThreats {
    /// Nothing computed yet.
    #[inline(always)]
    pub const fn new() -> Self {
        NodeThreats {
            #[cfg(any(feature = "rijin", feature = "yo10"))]
            cached: None,
        }
    }

    /// [`threats`] of `pos`, which must be the position of every earlier call.
    #[cfg(any(feature = "rijin", feature = "yo10"))]
    #[inline(always)]
    fn get(&mut self, pos: &Position) -> &Threats {
        self.cached.get_or_insert_with(|| threats(pos))
    }

    /// Every square the side not to move attacks ([`Threats::all`]).
    #[inline(always)]
    pub fn all(&mut self, pos: &Position) -> Bitboard {
        #[cfg(any(feature = "rijin", feature = "yo10"))]
        {
            self.get(pos).all
        }
        #[cfg(not(any(feature = "rijin", feature = "yo10")))]
        {
            threats(pos).all
        }
    }

    /// [`threat_by_lesser`] of the node's threats.
    #[inline(always)]
    pub fn lesser(&mut self, pos: &Position) -> [Bitboard; PATTERN_COUNT] {
        #[cfg(any(feature = "rijin", feature = "yo10"))]
        {
            threat_by_lesser(self.get(pos))
        }
        #[cfg(not(any(feature = "rijin", feature = "yo10")))]
        {
            threat_by_lesser(&threats(pos))
        }
    }
}

/// The side not to move's attacks of the pieces worth less than each pattern, indexed by
/// [`pat`] (`threatByLesser`). The order by value is pawn, lance, knight, silver, gold,
/// bishop, horse, rook, dragon, no two equal; a king has none.
pub fn threat_by_lesser(t: &Threats) -> [Bitboard; PATTERN_COUNT] {
    const ORDER: [usize; 9] = [
        pat::PAWN,
        pat::LANCE,
        pat::KNIGHT,
        pat::SILVER,
        pat::GOLD,
        pat::BISHOP,
        pat::HORSE,
        pat::ROOK,
        pat::DRAGON,
    ];
    let mut out = [Bitboard::EMPTY; PATTERN_COUNT];
    let mut lower = Bitboard::EMPTY;
    for p in ORDER {
        out[p] = lower;
        lower |= t.by[p];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use attic_state::{Color, parse_sfen};

    #[test]
    fn quiet_decay_shrinks_between_start_and_end() {
        let qd = QuietDecay::RIJIN;
        assert_eq!(qd.apply(16, 800), 800);
        assert_eq!(qd.apply(17, 800), 700);
        assert_eq!(qd.apply(20, -801), -400);
        assert_eq!(qd.apply(24, 800), 0);
        assert_eq!(qd.apply(99, 800), 0);
        assert_eq!(QuietDecay::OFF.apply(30, 800), 800);
    }

    #[test]
    fn quiet_decay_key_keeps_bit_zero_and_changes_per_bucket() {
        let qd = QuietDecay::RIJIN;
        let k = 0x1234_5678_9abc_def1;
        assert_eq!(qd.key(16, k), k);
        let k17 = qd.key(17, k);
        assert_ne!(k17, k);
        assert_eq!(k17 & 1, k & 1);
        assert_eq!(qd.key(20, k), k17);
        assert_ne!(qd.key(21, k), k17);
        assert_eq!(qd.key(24, k), qd.key(30, k));
        assert_eq!(k17, k ^ (make_key(0x5145) & !1));
    }

    #[test]
    fn quiet_decay_key_wraps_when_start_exceeds_end() {
        let qd = QuietDecay {
            on: true,
            start: 24,
            end: 16,
            bucket: 4,
        };
        let k = 0x1234_5678_9abc_def0;
        let out = qd.key(26, k);
        assert_eq!(out & 1, k & 1);
        assert_eq!(out, k ^ (make_key(0x5143) & !1));
    }

    #[test]
    fn threats_see_through_the_side_to_moves_king() {
        // A White rook on 5a looks down the file through Black's king on 5e to 5i.
        let pos = parse_sfen("4r4/9/9/9/4K4/9/9/9/k8 b - 1").unwrap();
        let t = threats(&pos);
        let five_i = attic_state::Square::new(4, 8).unwrap();
        assert!(t.all.test(five_i));
        assert_eq!(pos.side_to_move(), Color::Black);
        let lesser = threat_by_lesser(&t);
        assert!(lesser[pat::PAWN].is_empty());
        assert!(lesser[pat::DRAGON].test(five_i));
        assert!(!lesser[pat::ROOK].test(five_i));
    }
}
