//! The hot search path cannot afford [`active_features`]'s full 40-slot scan and
//! merge at every `do_move`, so the reference instead tracks the handful of
//! "dirty" pieces a move touches and rewrites only their feature columns.
//! [`MoveDelta::from_move`] reads those straight off the move and the pre-move
//! position.
//!
//! The result is bit-exact, not approximate: the only `active_features` entries
//! that differ between the pre- and post-move positions are exactly these dirty
//! pieces, every legal move conserving the total piece count so that the
//! `BONA_PIECE_ZERO` padding multiplicity cancels.

use super::*;

/// One board or hand slot a move touches, in a perspective-independent form.
#[derive(Clone, Copy)]
enum Dirty {
    /// A piece sitting on `sq` (a king is encoded via the shared king plane).
    Board { sq: Square, piece: Piece },
    /// The `count`-th (1-based) held piece of `kind` in `color`'s hand.
    Hand {
        color: Color,
        kind: PieceKind,
        count: usize,
    },
}

impl Dirty {
    /// Encode this slot into the feature index for `persp`, whose own-king code
    /// is `(sq_k_code, mirror)`.
    #[inline]
    fn encode(self, persp: Color, sq_k_code: usize, mirror: bool) -> Option<FeatureIndex> {
        match self {
            Dirty::Board { sq, piece } => {
                let sq_code = mirror_if_needed(from_persp(sq, persp), mirror).index() as usize;
                if piece.kind == PieceKind::King {
                    return king_feature(piece.color == persp, sq_code, sq_k_code);
                }
                let p_adj = board_plane(piece.kind, piece.promoted, piece.color == persp) + sq_code;
                Some(encode_feature(sq_k_code, p_adj))
            }
            Dirty::Hand { color, kind, count } => Some(encode_feature(
                sq_k_code,
                hand_plane(kind, color == persp) + count,
            )),
        }
    }

    #[inline(always)]
    fn append_indices(
        self,
        persp: Color,
        sq_k_code: usize,
        mirror: bool,
        indices: &mut [FeatureIndex; MAX_DIRTY_FEATURES],
        count: &mut u8,
    ) {
        if let Some(index) = self.encode(persp, sq_k_code, mirror) {
            indices[*count as usize] = index;
            *count += 1;
        }
        #[cfg(feature = "sfnn_ka2")]
        if let Dirty::Board { sq, piece } = self
            && piece.kind == PieceKind::King
        {
            let sq = from_persp(sq, persp).index() as usize;
            indices[*count as usize] = ka2_side_king_feature(piece.color == persp, sq);
            *count += 1;
        }
    }
}

// A K-A2 king capture changes the two king indices and the captured piece.
const MAX_DIRTY_FEATURES: usize = if cfg!(feature = "sfnn_ka2") { 3 } else { 2 };

/// The add/sub feature delta for one perspective across a move.
///
/// Plain data, written field by field and read back field by field at the same
/// width. It used to be built zero-initialised, counted in `usize`s, wrapped in
/// an `Option` and moved by value, and the compiled code copied it with 32-byte
/// vector moves out of a stack slot that had just been written with 4-byte
/// stores -- a load spanning several recent stores cannot be store-forwarded
/// (the old profile's hottest instructions in `from_move` were exactly those
/// loads).
#[derive(Clone, Copy)]
pub struct PerspectiveDelta {
    removed: [FeatureIndex; MAX_DIRTY_FEATURES],
    added: [FeatureIndex; MAX_DIRTY_FEATURES],
    n_removed: u8,
    n_added: u8,
    /// This perspective's own king moved: no add/sub delta exists and its half
    /// must be rebuilt from scratch.
    rebuild: bool,
}

impl PerspectiveDelta {
    /// The marker for a half that is rebuilt rather than updated.
    const REBUILD: PerspectiveDelta = PerspectiveDelta {
        removed: [0; MAX_DIRTY_FEATURES],
        added: [0; MAX_DIRTY_FEATURES],
        n_removed: 0,
        n_added: 0,
        rebuild: true,
    };

    /// Feature columns to subtract from the pre-move accumulator half.
    #[inline]
    pub fn removed(&self) -> &[FeatureIndex] {
        &self.removed[..self.n_removed as usize]
    }

    /// Feature columns to add to the pre-move accumulator half.
    #[inline]
    pub fn added(&self) -> &[FeatureIndex] {
        &self.added[..self.n_added as usize]
    }
}

/// The per-perspective feature delta a move induces, computed straight from the
/// pre-move position without the [`active_features`] scan.
#[derive(Clone, Copy)]
pub struct MoveDelta {
    halves: [PerspectiveDelta; Color::COUNT],
}

impl MoveDelta {
    /// Empty sentinel delta (used to preallocate the lazy accumulator delta stack).
    pub const EMPTY: MoveDelta = MoveDelta {
        halves: [PerspectiveDelta::REBUILD; Color::COUNT],
    };

    /// Whether both perspectives can be derived incrementally without reading
    /// the post-move position or finny cache.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        !cfg!(feature = "threat_force_refresh")
            && !self.halves[0].rebuild
            && !self.halves[1].rebuild
    }

    /// This move's delta for `perspective`, or `None` if that perspective's own
    /// king moved and its half must be refreshed from scratch.
    #[inline]
    pub fn half(&self, perspective: Color) -> Option<&PerspectiveDelta> {
        let half = &self.halves[perspective.index()];
        if half.rebuild { None } else { Some(half) }
    }

    /// Compute the delta for `mv` from the **pre-move** `pos`, which is not
    /// mutated.
    ///
    /// # Panics
    /// Panics if a non-drop move has no piece on its origin square, or if an
    /// incrementally-updated perspective is missing its king.
    #[inline]
    pub fn from_move(pos: &Position, mv: Move) -> MoveDelta {
        // A HalfKPE9 feature carries attack counts, which a move changes on squares it never
        // touches: no delta, and the accumulator compares whole feature sets instead.
        if cfg!(feature = "nnue_halfkpe9") {
            return MoveDelta::EMPTY;
        }
        let mover = pos.side_to_move();
        let to = mv.to_sq();

        // The three shapes a move can take are spelled out so that each
        // `assemble` sees its slots, and their arities, as constants.
        if mv.is_drop() {
            // The top held slot leaves the hand and an unpromoted board piece
            // appears at `to`.
            let kind = mv.dropped_piece_kind();
            let count = pos.hand(mover).count(kind) as usize;
            return Self::assemble(
                pos,
                mv,
                [Dirty::Hand {
                    color: mover,
                    kind,
                    count,
                }],
                [Dirty::Board {
                    sq: to,
                    piece: Piece::new(kind, mover),
                }],
            );
        }

        let from = mv.from_sq();
        // The `Move` encoding already carries the moving piece, so there is no
        // need to re-read the board. `before` undoes any promotion.
        let after = mv.moved_piece_after();
        let before = if mv.is_promote() {
            Piece {
                promoted: false,
                ..after
            }
        } else {
            after
        };
        debug_assert_eq!(
            pos.board().get(from),
            Some(before),
            "Move encoding disagrees with the board on the mover at {from:?}",
        );
        let lifted = Dirty::Board {
            sq: from,
            piece: before,
        };
        let placed = Dirty::Board {
            sq: to,
            piece: after,
        };

        match pos.board().get(to) {
            None => Self::assemble(pos, mv, [lifted], [placed]),
            // The victim leaves the board and enters the mover's hand as its
            // unpromoted kind, at the next count slot.
            Some(captured) => {
                let base = captured.kind;
                let count = pos.hand(mover).count(base) as usize + 1;
                Self::assemble(
                    pos,
                    mv,
                    [
                        lifted,
                        Dirty::Board {
                            sq: to,
                            piece: captured,
                        },
                    ],
                    [
                        placed,
                        Dirty::Hand {
                            color: mover,
                            kind: base,
                            count,
                        },
                    ],
                )
            }
        }
    }

    /// Encode the dirty slots for both perspectives.
    #[inline(always)]
    fn assemble<const R: usize, const A: usize>(
        pos: &Position,
        mv: Move,
        removed: [Dirty; R],
        added: [Dirty; A],
    ) -> MoveDelta {
        MoveDelta {
            halves: [
                Self::encode_half(pos, mv, Color::Black, &removed, &added),
                Self::encode_half(pos, mv, Color::White, &removed, &added),
            ],
        }
    }

    #[inline(always)]
    fn encode_half<const R: usize, const A: usize>(
        pos: &Position,
        mv: Move,
        persp: Color,
        removed: &[Dirty; R],
        added: &[Dirty; A],
    ) -> PerspectiveDelta {
        if requires_full_refresh(mv, persp) {
            return PerspectiveDelta::REBUILD;
        }
        // The perspective's own king did not move, so its `(sq_k_code,
        // mirror)` is the same pre- and post-move; read it from `pos`.
        //
        // Through `king_code`, not `needs_mirror` spelled out again: which
        // king code a shape crosses its pieces on, and whether it mirrors
        // at all, is exactly what differs between the feature sets. This
        // used to recompute the `hm` mirror unconditionally, so the KP
        // shapes -- whose `king_code` is `(0, false)` and whose
        // `active_features` therefore never mirrors -- got a delta whose
        // squares were file-mirrored whenever that perspective's king stood
        // on files 6-9. The incremental accumulator then walked away from a
        // full refresh, silently, from that move on.
        let (sq_k_code, mirror) = king_code(pos, persp);

        let mut pd = PerspectiveDelta {
            removed: [0; MAX_DIRTY_FEATURES],
            added: [0; MAX_DIRTY_FEATURES],
            n_removed: 0,
            n_added: 0,
            rebuild: false,
        };
        // A slot that encodes to nothing is dropped rather than counted.
        // Only HalfKP produces one, and only for a king -- whose move that
        // space answers with a full refresh anyway.
        for d in removed {
            d.append_indices(persp, sq_k_code, mirror, &mut pd.removed, &mut pd.n_removed);
        }
        for d in added {
            d.append_indices(persp, sq_k_code, mirror, &mut pd.added, &mut pd.n_added);
        }
        pd
    }
}
