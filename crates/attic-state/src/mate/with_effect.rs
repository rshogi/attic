//! One-ply mate detector over attack counts, ported from the reference's
//! `mate1ply_with_effect.cpp`: the variant its builds with `LONG_EFFECT_LIBRARY`
//! use, which among the shapes here is HalfKPE9's.
//!
//! It is not interchangeable with [`Position::mate_1ply`]. Both miss mates, but not
//! the same ones, and they name different moves where several mate; either
//! difference changes a search. So the misses are ported as they are:
//!
//! * a drop or move onto a square the defender attacks twice (the king being one)
//!   is given up, even if the other attacker is pinned;
//! * a double check is not looked for;
//! * nor is a move that leans on the slider behind it. The source ends with a pass for
//!   those ("shadow" support), but it masks its candidates with `around24_bb`, whose
//!   table (`CheckCandidateKingBB`) 10.00beta `78b7d6e7` declares and never fills. The
//!   pass finds nothing in that engine, so it is left out here.
//!
//! The reference keeps `board_effect` and `long_effect` up to date in `do_move`.
//! Here both are worked out on the few squares asked about, so that a [`Position`]
//! costs nothing extra.
//!
//! Two things in the source are easy to misread. The `QUEEN` its drop table tries is
//! the value of `GOLDS` and attacks as a gold; and a quiet mating move is returned
//! as a knight's, of which only the squares survive in the transposition table. The
//! piece that moves is returned here.

use super::{Ctx, aligned, make_move, make_move_promote, mate_ctx};
use crate::bitboard::{self, Bitboard};
use crate::board::{pat, pattern_of};
use crate::color::Color;
use crate::hand::Hand;
use crate::move_::Move;
use crate::movegen::{attackers_bb_occ, is_in_promotion_zone};
use crate::piece::{Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;

mod tables;
use tables::{
    DIAGONALS, Dirs, TABLES, Tables, around8, attacks, direction, each, neighbour, slides,
};

impl Position {
    /// [`Position::mate_1ply`] as the reference finds it with attack counts at hand; see
    /// the module head. The side to move must not be in check.
    pub fn mate_1ply_with_effect(&self) -> Option<Move> {
        let ctx = mate_ctx(self)?;
        let near = Near::new(&ctx)?;
        let hand = self.hand(ctx.us);
        near.drop_mate(hand)
            .or_else(|| near.knight_mate(hand))
            .or_else(|| near.supported_mate())
    }
}

/// The neighbourhood of the king to be mated.
struct Near<'a> {
    ctx: &'a Ctx<'a>,
    tables: &'static Tables,
    occ: Bitboard,
    king: Square,
    /// How often we attack each neighbour (`board_effect[Us]`).
    ours: [u8; 8],
    /// Neighbours we attack twice or more (`a8_effect_us_gt1`).
    ours_twice: Dirs,
    /// Neighbours not holding one of their pieces (`a8_them_movable`).
    movable: Dirs,
    /// Where the king could go: movable and not attacked by us (`info2`).
    free: Dirs,
    /// Where a gold would leave the king no square (`mi.directions`).
    gold_seals: Dirs,
    /// Empty neighbours we attack and only the king defends (`info1`).
    open: Dirs,
}

impl<'a> Near<'a> {
    /// `None` if there is no mate the detector knows: every one of them is on a square where
    /// a gold would do, or is a knight's with the king out of squares, when a gold would too.
    fn new(ctx: &'a Ctx<'a>) -> Option<Self> {
        let (king, occ) = (ctx.sq_king, ctx.occ_all.0);
        let on_board = around8(Bitboard::FULL, king);
        let mut near = Near {
            ctx,
            tables: &TABLES,
            occ,
            king,
            ours: [0; 8],
            ours_twice: 0,
            movable: on_board & !around8(ctx.occ_them_pieces().0, king),
            free: 0,
            gold_seals: 0,
            open: 0,
        };
        let mut attacked: Dirs = 0;
        for dir in each(on_board) {
            let n = near.attackers(ctx.us, neighbour(king, dir));
            near.ours[dir] = n;
            attacked |= Dirs::from(n > 0) << dir;
            near.ours_twice |= Dirs::from(n > 1) << dir;
        }
        near.free = near.movable & !attacked;
        near.gold_seals = near.seals(pat::GOLD);
        if near.gold_seals == 0 {
            return None;
        }
        near.open = near.king_only(attacked & !around8(occ, king));
        Some(near)
    }

    /// `board_effect[color].effect(sq)`.
    #[inline]
    fn attackers(&self, color: Color, sq: Square) -> u8 {
        attackers_bb_occ(self.ctx.board, sq, color, self.occ).popcount() as u8
    }

    /// Those of `dirs` that no more than one of their pieces defends (`~a8_effect_them`).
    fn king_only(&self, dirs: Dirs) -> Dirs {
        each(dirs)
            .filter(|&dir| self.attackers(self.ctx.them, neighbour(self.king, dir)) < 2)
            .fold(0, |kept, dir| kept | 1 << dir)
    }

    /// The directions `color`'s sliders run in as they reach `sq` (`long_effect.directions_of`).
    fn slides_onto(&self, color: Color, sq: Square) -> Dirs {
        let pieces = |pattern| self.ctx.board.pieces_pattern(color, pattern);
        let sliders = (bitboard::rook_attacks(sq, self.occ)
            & (pieces(pat::ROOK) | pieces(pat::DRAGON)))
            | (bitboard::bishop_attacks(sq, self.occ) & (pieces(pat::BISHOP) | pieces(pat::HORSE)))
            | (bitboard::lance_attacks(color.flip(), sq, self.occ) & pieces(pat::LANCE));
        sliders
            .squares()
            .fold(0, |dirs, from| dirs | direction(from, sq))
    }

    /// Where a piece would leave the king no square.
    fn seals(&self, pattern: usize) -> Dirs {
        self.tables.seals[self.ctx.us.index()][pattern][usize::from(self.free)]
    }

    fn drop_mate(&self, hand: &Hand) -> Option<Move> {
        // What the hand and the table (`mi.hand_kind`) both have.
        let usable = |kind, pattern| hand.count(kind) > 0 && self.seals(pattern) & self.open != 0;
        let try_drop = |kind, pattern| {
            usable(kind, pattern)
                .then(|| self.drop_of(kind, pattern))
                .flatten()
        };
        try_drop(PieceKind::Gold, pat::GOLD)
            .or_else(|| try_drop(PieceKind::Silver, pat::SILVER))
            .or_else(|| {
                // Where a rook does not mate, neither does a lance.
                if usable(PieceKind::Rook, pat::ROOK) {
                    self.drop_of(PieceKind::Rook, pat::ROOK)
                } else {
                    try_drop(PieceKind::Lance, pat::LANCE)
                }
            })
            .or_else(|| try_drop(PieceKind::Bishop, pat::BISHOP))
    }

    /// `CHECK_PIECE`: drop a `kind` next to the king.
    fn drop_of(&self, kind: PieceKind, pattern: usize) -> Option<Move> {
        let us = self.ctx.us;
        let checks = self.tables.checks[us.index()][pattern];
        each(self.gold_seals & checks & self.open & self.seals(pattern))
            .find(|&dir| {
                let unattacked = self.tables.unattacked[us.index()][pattern][dir];
                let onto = self.slides_onto(us, neighbour(self.king, dir));
                let cut = self.tables.cutoff[dir][usize::from(onto)];
                // A square whose slider the piece blocks needs another attacker.
                each(cut & unattacked & self.movable).all(|lost| self.ours[lost] > 1)
            })
            .map(|dir| Move::make_drop(kind, us, neighbour(self.king, dir)))
    }

    /// A knight dropped or moved, with the king already short of squares.
    fn knight_mate(&self, hand: &Hand) -> Option<Move> {
        if self.free != 0 {
            return None;
        }
        let (us, them, board) = (self.ctx.us, self.ctx.them, self.ctx.board);
        let targets = bitboard::knight_attacks(them, self.king) & !self.ctx.occ_us.0;
        for to in targets.squares() {
            if self.attackers(them, to) != 0 {
                continue;
            }
            let place = 8
                + usize::from(self.king.index() < to.index())
                + if us == Color::White { 0 } else { 2 };
            let onto = self.slides_onto(us, to);
            let cut = self.tables.cutoff[place][usize::from(onto)];
            let sealed = cut & self.movable & !self.ours_twice == 0;
            if hand.count(PieceKind::Knight) > 0 && !self.occ.test(to) {
                if sealed {
                    return Some(Move::make_drop(PieceKind::Knight, us, to));
                }
                continue;
            }
            let knights =
                bitboard::knight_attacks(them, to) & board.pieces_pattern(us, pat::KNIGHT);
            if let Some(from) = knights
                .squares()
                .find(|&from| sealed && !self.ctx.our_pinned.contains(from))
            {
                return Some(make_move(board, from, to));
            }
        }
        None
    }

    /// A move next to the king, onto a square another of our pieces attacks too.
    fn supported_mate(&self) -> Option<Move> {
        let (us, board) = (self.ctx.us, self.ctx.board);
        let ours = around8(self.ctx.occ_us.0, self.king);
        let candidates = self.king_only(self.ours_twice & !ours & self.gold_seals);
        each(candidates).find_map(|dir| {
            let to = neighbour(self.king, dir);
            attackers_bb_occ(board, to, us, self.occ)
                .squares()
                .find_map(|from| self.move_mates(from, to, dir))
        })
    }

    fn mover(&self, from: Square) -> Piece {
        self.ctx.board.get(from).expect("a piece stands on `from`")
    }

    /// Whether the piece on `from` mates on `to`, which is in direction `dir` from the king
    /// (`is_mated_by_from_to`): promoting first, and then only if that does not.
    fn move_mates(&self, from: Square, to: Square, dir: usize) -> Option<Move> {
        let (us, board) = (self.ctx.us, self.ctx.board);
        let piece = self.mover(from);
        if piece.kind == PieceKind::King
            || (self.ctx.our_pinned.contains(from) && !aligned(from, to, self.ctx.our_king))
        {
            return None;
        }
        // A slider of theirs behind the mover would take it on `to`.
        let chased = || direction(from, to) & self.slides_onto(self.ctx.them, from) != 0;
        let in_zone = is_in_promotion_zone(from, us) || is_in_promotion_zone(to, us);
        if piece.kind.can_promote() && !piece.promoted && in_zone {
            let promoted = Piece::promoted(piece.kind, us).expect("the kind promotes");
            if let Some(unattacked) = self.seals_from(pattern_of(promoted), to, dir) {
                if chased() {
                    return None;
                }
                if self.still_attacked(piece, from, to, dir, unattacked) {
                    return Some(make_move_promote(board, from, to));
                }
            }
            let second_rank = if us == Color::Black { 1 } else { 7 };
            match piece.kind {
                PieceKind::Pawn | PieceKind::Bishop | PieceKind::Rook => return None,
                PieceKind::Lance if to.rank() == second_rank => return None,
                _ => {}
            }
        }
        let pattern = pattern_of(piece);
        if pattern == pat::KNIGHT {
            return None;
        }
        let unattacked = self.seals_from(pattern, to, dir)?;
        (!chased() && self.still_attacked(piece, from, to, dir, unattacked))
            .then(|| make_move(board, from, to))
    }

    /// The neighbours a piece on `to` does not attack, if it gives check there and none of
    /// them is free.
    fn seals_from(&self, pattern: usize, to: Square, dir: usize) -> Option<Dirs> {
        let us = self.ctx.us.index();
        if self.tables.checks[us][pattern] >> dir & 1 == 0 {
            return None;
        }
        // The one piece whose attacks around the king other pieces can block.
        let unattacked = if pattern == pat::DRAGON && DIAGONALS >> dir & 1 != 0 {
            !around8(bitboard::dragon_attacks(to, self.occ), self.king)
        } else {
            self.tables.unattacked[us][pattern][dir]
        };
        (unattacked & self.free == 0).then_some(unattacked)
    }

    /// Whether each neighbour in `unattacked` the king could step to keeps an attacker once
    /// `piece` has left `from` and stands on `to`.
    fn still_attacked(
        &self,
        piece: Piece,
        from: Square,
        to: Square,
        dir: usize,
        unattacked: Dirs,
    ) -> bool {
        let (us, pattern) = (self.ctx.us, pattern_of(piece));
        let left = around8(attacks(us, pattern, from, self.occ), self.king);
        let onto = self.slides_onto(us, to) & !slides(us, pattern);
        let cut = self.tables.cutoff[dir][usize::from(onto)];
        each((left | cut) & unattacked & self.movable & !(1 << dir))
            .all(|lost| self.ours[lost] > (left >> lost & 1) + (cut >> lost & 1))
    }
}

#[cfg(test)]
mod tests;
