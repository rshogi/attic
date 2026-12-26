//! Bulk move emitters for [`super`] using precomputed bitboard rank masks,
//! pre-shifted move templates, and single-reserve pointer writes.

use crate::bitboard::{Bitboard, rank_mask};
use crate::color::Color;
use crate::move_::Move;
use crate::piece::{Piece, PieceKind};
use crate::square::Square;

use super::ExtMove;

/// Append `mv` (score `0`) at `dst` and return the next slot.
///
/// # Safety
/// `dst` must point at writable storage for one [`ExtMove`], inside an
/// allocation that outlives the write.
#[inline(always)]
pub(super) unsafe fn put(dst: *mut ExtMove, mv: Move) -> *mut ExtMove {
    unsafe {
        dst.write(ExtMove { mv, value: 0 });
        dst.add(1)
    }
}

/// Append the moves `f` writes to `out`, having made room for `room` of them.
/// `f` receives the first free slot and returns the slot after its last move.
#[inline(always)]
pub(super) fn append_with(
    out: &mut Vec<ExtMove>,
    room: usize,
    f: impl FnOnce(*mut ExtMove) -> *mut ExtMove,
) {
    out.reserve(room);
    let len = out.len();
    unsafe {
        let start = out.as_mut_ptr().add(len);
        let end = f(start);
        let written = end.offset_from(start) as usize;
        debug_assert!(written <= room);
        out.set_len(len + written);
    }
}

/// The drop of `kind` by `color` with its destination still zero: OR-ing a
/// square index into it completes the move ([`drop_move`]).
#[inline(always)]
pub(super) fn drop_template(kind: PieceKind, color: Color) -> u32 {
    let sq0 = Square::from_index(0).expect("square 0 exists");
    Move::make_drop(kind, color, sq0).to_bits()
}

/// Complete a [`drop_template`] with its destination.
#[inline(always)]
pub(super) fn drop_move(template: u32, to: Square) -> Move {
    Move::from_bits(template | u32::from(to.index()))
}

#[inline(always)]
fn plain_template(from: Square, piece: Piece) -> u32 {
    let sq0 = Square::from_index(0).expect("square 0 exists");
    Move::make(from, sq0, piece).to_bits()
}

#[inline(always)]
fn promote_template(from: Square, piece: Piece) -> u32 {
    let sq0 = Square::from_index(0).expect("square 0 exists");
    Move::make_promote(from, sq0, piece).to_bits()
}

#[inline(always)]
pub(super) fn promo_zone_mask(color: Color) -> Bitboard {
    match color {
        Color::Black => rank_mask(0) | rank_mask(1) | rank_mask(2),
        Color::White => rank_mask(6) | rank_mask(7) | rank_mask(8),
    }
}

#[inline(always)]
fn nonpromote_rank_mask(color: Color) -> Bitboard {
    match color {
        Color::Black => !(rank_mask(0) | rank_mask(1)),
        Color::White => !(rank_mask(7) | rank_mask(8)),
    }
}

#[inline(always)]
fn lance_nonpromote_mask(color: Color, all: bool) -> Bitboard {
    if all {
        match color {
            Color::Black => !rank_mask(0),
            Color::White => !rank_mask(8),
        }
    } else {
        nonpromote_rank_mask(color)
    }
}

/// Emit pawn moves in ascending destination order using bitboard zone/last-rank masks.
#[inline(always)]
pub(super) fn emit_pawns_bulk(targets: Bitboard, stm: Color, all: bool, out: &mut Vec<ExtMove>) {
    let piece = Piece::new(PieceKind::Pawn, stm);
    let sq0 = Square::from_index(0).expect("square 0 exists");
    let plain_bits = Move::make(sq0, sq0, piece).to_bits();
    let promo_bits = Move::make_promote(sq0, sq0, piece).to_bits();
    let zone = promo_zone_mask(stm);
    let not_last = match stm {
        Color::Black => !rank_mask(0),
        Color::White => !rank_mask(8),
    };
    append_with(out, 2 * targets.popcount() as usize, |mut dst| {
        for to in targets.squares() {
            let to_idx = u32::from(to.index());
            let from_idx = match stm {
                Color::Black => to_idx + 1,
                Color::White => to_idx - 1,
            };
            let ft = (from_idx << 7) | to_idx;
            unsafe {
                if zone.test(to) {
                    dst = put(dst, Move::from_bits(promo_bits | ft));
                    if all && not_last.test(to) {
                        dst = put(dst, Move::from_bits(plain_bits | ft));
                    }
                } else {
                    dst = put(dst, Move::from_bits(plain_bits | ft));
                }
            }
        }
        dst
    });
}

/// Emit a lance's moves: all promotions into the enemy field first, then the
/// rank-masked non-promotions.
#[inline(always)]
pub(super) fn emit_lance(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    all: bool,
    out: &mut Vec<ExtMove>,
) {
    let promo = targets & promo_zone_mask(piece.color);
    let plain = targets & lance_nonpromote_mask(piece.color, all);
    let room = (promo.popcount() + plain.popcount()) as usize;
    let promo_base = promote_template(from, piece);
    let plain_base = plain_template(from, piece);
    append_with(out, room, |mut dst| {
        for to in promo.squares() {
            dst = unsafe { put(dst, Move::from_bits(promo_base | u32::from(to.index()))) };
        }
        for to in plain.squares() {
            dst = unsafe { put(dst, Move::from_bits(plain_base | u32::from(to.index()))) };
        }
        dst
    });
}

/// Emit a knight's moves, per destination: promotion where legal, then the
/// non-promotion where a non-promoted knight is not stuck.
#[inline(always)]
pub(super) fn emit_knight(from: Square, targets: Bitboard, piece: Piece, out: &mut Vec<ExtMove>) {
    let promo = promo_zone_mask(piece.color);
    let nonpromo = nonpromote_rank_mask(piece.color);
    let promo_base = promote_template(from, piece);
    let plain_base = plain_template(from, piece);
    append_with(out, 2 * targets.popcount() as usize, |mut dst| {
        for to in targets.squares() {
            let idx = u32::from(to.index());
            if promo.test(to) {
                dst = unsafe { put(dst, Move::from_bits(promo_base | idx)) };
            }
            if nonpromo.test(to) {
                dst = unsafe { put(dst, Move::from_bits(plain_base | idx)) };
            }
        }
        dst
    });
}

/// Emit a silver's moves. A silver always keeps its non-promotion, and
/// additionally promotes whenever a promotion is available.
#[inline(always)]
pub(super) fn emit_silver(from: Square, targets: Bitboard, piece: Piece, out: &mut Vec<ExtMove>) {
    let zone = promo_zone_mask(piece.color);
    let promo_base = promote_template(from, piece);
    let plain_base = plain_template(from, piece);
    if zone.test(from) {
        append_with(out, 2 * targets.popcount() as usize, |mut dst| {
            for to in targets.squares() {
                let idx = u32::from(to.index());
                dst = unsafe { put(dst, Move::from_bits(promo_base | idx)) };
                dst = unsafe { put(dst, Move::from_bits(plain_base | idx)) };
            }
            dst
        });
    } else {
        let in_zone = targets & zone;
        let out_zone = targets & !zone;
        let room = (2 * in_zone.popcount() + out_zone.popcount()) as usize;
        append_with(out, room, |mut dst| {
            for to in in_zone.squares() {
                let idx = u32::from(to.index());
                dst = unsafe { put(dst, Move::from_bits(promo_base | idx)) };
                dst = unsafe { put(dst, Move::from_bits(plain_base | idx)) };
            }
            for to in out_zone.squares() {
                dst = unsafe { put(dst, Move::from_bits(plain_base | u32::from(to.index()))) };
            }
            dst
        });
    }
}

/// Emit a bishop's / rook's moves. These always promote when they can; the
/// non-promotion is `All`-only, interleaved right after each promotion.
#[inline(always)]
pub(super) fn emit_bishop_rook(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    all: bool,
    out: &mut Vec<ExtMove>,
) {
    let zone = promo_zone_mask(piece.color);
    let promo_base = promote_template(from, piece);
    let plain_base = plain_template(from, piece);
    let mult = if all { 2 } else { 1 };
    if zone.test(from) {
        append_with(out, mult * targets.popcount() as usize, |mut dst| {
            for to in targets.squares() {
                let idx = u32::from(to.index());
                dst = unsafe { put(dst, Move::from_bits(promo_base | idx)) };
                if all {
                    dst = unsafe { put(dst, Move::from_bits(plain_base | idx)) };
                }
            }
            dst
        });
    } else {
        let in_zone = targets & zone;
        let out_zone = targets & !zone;
        let room = (mult * in_zone.popcount() as usize) + out_zone.popcount() as usize;
        append_with(out, room, |mut dst| {
            for to in in_zone.squares() {
                let idx = u32::from(to.index());
                dst = unsafe { put(dst, Move::from_bits(promo_base | idx)) };
                if all {
                    dst = unsafe { put(dst, Move::from_bits(plain_base | idx)) };
                }
            }
            for to in out_zone.squares() {
                dst = unsafe { put(dst, Move::from_bits(plain_base | u32::from(to.index()))) };
            }
            dst
        });
    }
}

/// Emit a never-promoting piece's moves (gold-likes, horse, dragon, king).
#[inline(always)]
pub(super) fn emit_plain_only(
    from: Square,
    targets: Bitboard,
    piece: Piece,
    out: &mut Vec<ExtMove>,
) {
    let plain_base = plain_template(from, piece);
    append_with(out, targets.popcount() as usize, |mut dst| {
        for to in targets.squares() {
            dst = unsafe { put(dst, Move::from_bits(plain_base | u32::from(to.index()))) };
        }
        dst
    });
}
