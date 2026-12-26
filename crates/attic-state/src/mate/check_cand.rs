//! Compile-time `CHECK_CAND_BB` candidate-origin tables, ported from the
//! reference's initialiser.
//!
//! For each enemy-king square, mover colour and piece-kind, the entry is the
//! **superset** of origin squares from which a mover piece of that kind could
//! deliver the relevant check. Being a superset is what lets [`super`]'s loops
//! pre-filter with it without changing which mate they find first.
//!
//! Only the kinds the live code path consumes are built; the reference leaves
//! the `#if 0` slider blocks' entries empty too. The `NON_SLIDER` entry is the
//! union of the gold / knight / silver / pawn kinds, for the early-out that
//! skips the whole group.

use super::Bb;
use crate::bitboard::Bitboard;
use crate::color::Color;
use crate::square::Square;

const N: usize = 81;

const fn c_file(idx: usize) -> i32 {
    (idx / 9) as i32
}
const fn c_rank(idx: usize) -> i32 {
    (idx % 9) as i32
}
const fn c_on(f: i32, r: i32) -> bool {
    f >= 0 && f < 9 && r >= 0 && r < 9
}
const fn c_bit_fr(f: i32, r: i32) -> Bitboard {
    Bitboard::single((f as usize) * 9 + (r as usize))
}
const fn c_bit(idx: usize) -> Bitboard {
    Bitboard::single(idx)
}
/// Rank-axis sign for a colour (`dr_sign_for`).
const fn c_sign(color: usize) -> i32 {
    if color == 0 { 1 } else { -1 }
}
/// `enemy_field(mc) & idx`: is `idx` in the mover's promotion zone.
const fn c_is_promo(idx: usize, mc: usize) -> bool {
    let r = c_rank(idx);
    if mc == 0 { r < 3 } else { r >= 6 }
}

/// Step-effect mask, mirroring [`crate::movegen::step_signed`].
const fn c_step(idx: usize, deltas: &[(i32, i32)], sign: i32) -> Bitboard {
    let f0 = c_file(idx);
    let r0 = c_rank(idx);
    let mut m = Bitboard::EMPTY;
    let mut i = 0;
    while i < deltas.len() {
        let (df, dr) = deltas[i];
        let f = f0 + df;
        let r = r0 + dr * sign;
        if c_on(f, r) {
            m = m.or(c_bit_fr(f, r));
        }
        i += 1;
    }
    m
}

/// Full ray to the board edge along `(df, dr)`, excluding `idx`.
const fn c_ray(idx: usize, df: i32, dr: i32) -> Bitboard {
    let mut f = c_file(idx);
    let mut r = c_rank(idx);
    let mut m = Bitboard::EMPTY;
    loop {
        f += df;
        r += dr;
        if !c_on(f, r) {
            break;
        }
        m = m.or(c_bit_fr(f, r));
    }
    m
}

// Black-orientation step tables, matching the runtime `*_D` tables in [`super`].
const PAWN_D: [(i32, i32); 1] = [(0, -1)];
const KNIGHT_D: [(i32, i32); 2] = [(-1, -2), (1, -2)];
const SILVER_D: [(i32, i32); 5] = [(0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
const GOLD_D: [(i32, i32); 6] = [(0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1)];
const CROSS45_D: [(i32, i32); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];

const fn c_pawn(idx: usize, color: usize) -> Bitboard {
    c_step(idx, &PAWN_D, c_sign(color))
}
const fn c_knight(idx: usize, color: usize) -> Bitboard {
    c_step(idx, &KNIGHT_D, c_sign(color))
}
const fn c_silver(idx: usize, color: usize) -> Bitboard {
    c_step(idx, &SILVER_D, c_sign(color))
}
const fn c_gold(idx: usize, color: usize) -> Bitboard {
    c_step(idx, &GOLD_D, c_sign(color))
}
const fn c_cross45(idx: usize) -> Bitboard {
    c_step(idx, &CROSS45_D, 1)
}
const fn c_lance_ray(idx: usize, color: usize) -> Bitboard {
    let dr = if color == 0 { -1 } else { 1 };
    c_ray(idx, 0, dr)
}

// In every builder below `ksq` is the enemy-king square, `mc` the mover colour,
// and `kc = ~mc` the king colour; the reference's effects use `~c`.

const fn b_pawn_no_pro(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    // The unique square in front of the king, unless the push would land in the
    // promotion zone.
    let pe = c_pawn(ksq, kc);
    if pe.is_empty() {
        return Bitboard::EMPTY;
    }
    let to = pe.lowest_index() as usize;
    if c_is_promo(to, mc) {
        return Bitboard::EMPTY;
    }
    c_pawn(to, kc).without_index(ksq)
}

const fn b_pawn_pro(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    let gold = c_gold(ksq, kc);
    let mut out = Bitboard::EMPTY;
    let mut to = 0;
    while to < N {
        if gold.contains_index(to) && c_is_promo(to, mc) {
            out = out.or(c_pawn(to, kc));
        }
        to += 1;
    }
    out.without_index(ksq)
}

const fn b_lance(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    let mut bb = c_lance_ray(ksq, kc);
    if c_is_promo(ksq, mc) {
        // In the enemy field a promoting lance one file either side also checks.
        let f = c_file(ksq);
        let r = c_rank(ksq);
        if f != 0 {
            bb = bb.or(c_lance_ray(((f - 1) as usize) * 9 + r as usize, kc));
        }
        if f != 8 {
            bb = bb.or(c_lance_ray(((f + 1) as usize) * 9 + r as usize, kc));
        }
    }
    bb.without_index(ksq)
}

const fn b_knight(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    let mut bb = Bitboard::EMPTY;
    let n = c_knight(ksq, kc);
    let mut to = 0;
    while to < N {
        if n.contains_index(to) {
            bb = bb.or(c_knight(to, kc));
        }
        to += 1;
    }
    // Promote-to-gold checks, reversed by the knight hop.
    let g = c_gold(ksq, kc);
    let mut to2 = 0;
    while to2 < N {
        if g.contains_index(to2) && c_is_promo(to2, mc) {
            bb = bb.or(c_knight(to2, kc));
        }
        to2 += 1;
    }
    bb.without_index(ksq)
}

const fn b_gold(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    let g = c_gold(ksq, kc);
    let mut bb = Bitboard::EMPTY;
    let mut to = 0;
    while to < N {
        if g.contains_index(to) {
            bb = bb.or(c_gold(to, kc));
        }
        to += 1;
    }
    bb.without_index(ksq)
}

const fn b_silver(ksq: usize, mc: usize) -> Bitboard {
    let kc = 1 - mc;
    let mut bb = Bitboard::EMPTY;
    let s = c_silver(ksq, kc);
    let mut to = 0;
    while to < N {
        if s.contains_index(to) {
            bb = bb.or(c_silver(to, kc));
        }
        to += 1;
    }
    // Promote-to-gold checks, reversed by a silver step.
    let g = c_gold(ksq, kc);
    let mut to2 = 0;
    while to2 < N {
        if g.contains_index(to2) && c_is_promo(to2, mc) {
            bb = bb.or(c_silver(to2, kc));
        }
        to2 += 1;
    }
    // A 4th-rank king reached by a 3rd-rank silver promoting.
    let kf = c_file(ksq);
    let kr = c_rank(ksq);
    let r4 = if mc == 0 { 3 } else { 5 };
    if kr == r4 {
        let r3 = if mc == 0 { 2 } else { 6 };
        let toi = (kf as usize) * 9 + (r3 as usize);
        bb = bb.or(c_bit(toi));
        bb = bb.or(c_cross45(toi));
        if kf >= 2 {
            bb = bb.or(c_bit_fr(kf - 2, r3));
        }
        if kf <= 6 {
            bb = bb.or(c_bit_fr(kf + 2, r3));
        }
    }
    // A 5th-rank king, promoting "back-attack" from a knight square.
    if kr == 4 {
        bb = bb.or(c_knight(ksq, mc));
    }
    bb.without_index(ksq)
}

const fn build() -> [[Cands; N]; 2] {
    let mut t = [[Cands::EMPTY; N]; 2];
    let mut mc = 0;
    while mc < 2 {
        let mut sq = 0;
        while sq < N {
            let p = b_pawn_no_pro(sq, mc);
            let pp = b_pawn_pro(sq, mc);
            let l = b_lance(sq, mc);
            let k = b_knight(sq, mc);
            let s = b_silver(sq, mc);
            let g = b_gold(sq, mc);
            t[mc][sq] = Cands {
                lance: Bb(l),
                gold: Bb(g),
                silver: Bb(s),
                knight: Bb(k),
                pawn_no_pro: Bb(p),
                pawn_pro: Bb(pp),
                non_slider: Bb(g.or(k).or(s).or(p).or(pp).without_index(sq)),
            };
            sq += 1;
        }
        mc += 1;
    }
    t
}

/// `CHECK_CAND_BB[color][sq_king]`, stored contiguously per `(color, sq_king)`
/// so [`Cands::for_king`] returns a zero-copy `&'static Cands`.
static TABLE: [[Cands; N]; 2] = build();

/// The per-`(king, mover)` candidate masks threaded through the move-mate loops.
#[derive(Clone, Copy)]
pub(super) struct Cands {
    pub(super) lance: Bb,
    pub(super) gold: Bb,
    pub(super) silver: Bb,
    pub(super) knight: Bb,
    pub(super) pawn_no_pro: Bb,
    pub(super) pawn_pro: Bb,
    pub(super) non_slider: Bb,
}

impl Cands {
    const EMPTY: Cands = Cands {
        lance: Bb::EMPTY,
        gold: Bb::EMPTY,
        silver: Bb::EMPTY,
        knight: Bb::EMPTY,
        pawn_no_pro: Bb::EMPTY,
        pawn_pro: Bb::EMPTY,
        non_slider: Bb::EMPTY,
    };
    #[inline(always)]
    pub(super) fn for_king(us: Color, sq_king: Square) -> &'static Cands {
        &TABLE[us.index()][sq_king.index() as usize]
    }

    /// All-ones masks, degenerating the filter to the identity.
    #[cfg(test)]
    pub(super) fn unfiltered() -> Cands {
        let full = super::full_board();
        Cands {
            lance: full,
            gold: full,
            silver: full,
            knight: full,
            pawn_no_pro: full,
            pawn_pro: full,
            non_slider: full,
        }
    }
}

/// The `const`-built [`TABLE`] must equal a runtime `init_check_bb` over all 81
/// king squares × 2 colours × every ported kind. Independent of position
/// sampling, so it reaches entries no playout does.
#[cfg(test)]
mod tests {

    use super::super::{
        cross45_step_effect, gold_effect, knight_effect, lance_step_effect, pawn_effect,
        silver_effect,
    };
    use super::*;
    use crate::movegen::is_in_promotion_zone;

    fn sq(i: usize) -> Square {
        Square::from_index(i as u8).unwrap()
    }

    /// The mover's promotion zone as a set.
    fn ef(mc: Color) -> Bb {
        let mut bb = Bb::EMPTY;
        for i in 0..N {
            let s = sq(i);
            if is_in_promotion_zone(s, mc) {
                bb = bb.with(s);
            }
        }
        bb
    }

    fn ref_pawn_no_pro(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let masked = pawn_effect(kc, ksq).sub(ef(mc));
        let Some(to) = masked.iter().next() else {
            return Bb::EMPTY;
        };
        pawn_effect(kc, to).without(ksq)
    }

    fn ref_pawn_pro(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let mut out = Bb::EMPTY;
        for to in gold_effect(kc, ksq).and(ef(mc)).iter() {
            for from in pawn_effect(kc, to).iter() {
                out = out.with(from);
            }
        }
        out.without(ksq)
    }

    fn ref_lance(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let mut bb = lance_step_effect(kc, ksq);
        if is_in_promotion_zone(ksq, mc) {
            let f = ksq.file();
            if f != 0 {
                bb = bb.or(lance_step_effect(
                    kc,
                    Square::new(f - 1, ksq.rank()).unwrap(),
                ));
            }
            if f != 8 {
                bb = bb.or(lance_step_effect(
                    kc,
                    Square::new(f + 1, ksq.rank()).unwrap(),
                ));
            }
        }
        bb.without(ksq)
    }

    fn ref_knight(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let mut bb = Bb::EMPTY;
        for to in knight_effect(kc, ksq).iter() {
            bb = bb.or(knight_effect(kc, to));
        }
        for to in gold_effect(kc, ksq).and(ef(mc)).iter() {
            bb = bb.or(knight_effect(kc, to));
        }
        bb.without(ksq)
    }

    fn ref_gold(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let mut bb = Bb::EMPTY;
        for to in gold_effect(kc, ksq).iter() {
            bb = bb.or(gold_effect(kc, to));
        }
        bb.without(ksq)
    }

    fn ref_silver(ksq: Square, mc: Color) -> Bb {
        let kc = mc.flip();
        let mut bb = Bb::EMPTY;
        for to in silver_effect(kc, ksq).iter() {
            bb = bb.or(silver_effect(kc, to));
        }
        for to in gold_effect(kc, ksq).and(ef(mc)).iter() {
            bb = bb.or(silver_effect(kc, to));
        }
        let r4 = if mc == Color::Black { 3u8 } else { 5 };
        if ksq.rank() == r4 {
            let r3 = if mc == Color::Black { 2u8 } else { 6 };
            let to = Square::new(ksq.file(), r3).unwrap();
            bb = bb.with(to);
            bb = bb.or(cross45_step_effect(to));
            let f = to.file();
            if f >= 2 {
                bb = bb.with(Square::new(f - 2, r3).unwrap());
            }
            if f <= 6 {
                bb = bb.with(Square::new(f + 2, r3).unwrap());
            }
        }
        if ksq.rank() == 4 {
            bb = bb.or(knight_effect(mc, ksq));
        }
        bb.without(ksq)
    }

    #[test]
    fn const_tables_match_runtime_reference() {
        for i in 0..N {
            let ksq = sq(i);
            for mc in [Color::Black, Color::White] {
                let p = ref_pawn_no_pro(ksq, mc);
                let pp = ref_pawn_pro(ksq, mc);
                let l = ref_lance(ksq, mc);
                let k = ref_knight(ksq, mc);
                let s = ref_silver(ksq, mc);
                let g = ref_gold(ksq, mc);
                let ns = g.or(k).or(s).or(p).or(pp).without(ksq);

                let c = Cands::for_king(mc, ksq);
                for (got, want, name) in [
                    (c.pawn_no_pro, p, "pawn_no_pro"),
                    (c.pawn_pro, pp, "pawn_pro"),
                    (c.lance, l, "lance"),
                    (c.knight, k, "knight"),
                    (c.silver, s, "silver"),
                    (c.gold, g, "gold"),
                    (c.non_slider, ns, "non_slider"),
                ] {
                    assert_eq!(got, want, "CHECK_CAND_BB[{ksq:?}][{name}][{mc:?}] mismatch");
                }
            }
        }
    }
}
