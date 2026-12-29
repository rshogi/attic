//! `HalfKPE9<Side::kFriend>`, ported from `eval/nnue/features/half_kpe9.cpp`: HalfKP with every
//! piece on the board also numbered by how many times its own square is attacked.
//!
//! The index is `HalfKP index + 125,388 * (3 * e1 + e2)`, where `e1` is the number of attacks on
//! the piece's square by the perspective's side and `e2` by the other side, each capped at two.
//! Pieces in hand and the `BONA_PIECE_ZERO` padding have no square and stay in the first block.
//!
//! The attacks are the reference's `board_effect` (`LongEffect::calc_effect`): every piece of a
//! side, its king included, attacks what it could reach with the pieces where they are, pins
//! and check ignored.
//!
//! One move can change the counts under many pieces that did not move, so there is no delta to
//! read off the move. The accumulator keeps the [`FeatureSet`] each half was built from and
//! compares it with the new position's.

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
    lance_attacks, rook_attacks, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Hand};

use super::*;

/// Rows of one block: the whole HalfKP table.
const BLOCK_FEATURES: usize = SQ_NB * FE_END;
/// Pairs of attack counts.
const BLOCKS: usize = 9;

/// The attack patterns in the order of their board planes, a friend's and an enemy's each. The
/// promoted minors have the gold's pattern and its plane.
const PLANE_PATTERNS: [usize; 9] = [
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
const _: () = assert!(F_PAWN + 2 * PLANE_PATTERNS.len() * SQ_NB == FE_END);

/// How often each side attacks each square, up to two, as two sets of squares per side.
pub(crate) struct AttackCounts {
    /// Squares attacked at least once, by [`Color::index`].
    once: [Bitboard; Color::COUNT],
    /// Squares attacked at least twice.
    twice: [Bitboard; Color::COUNT],
}

impl AttackCounts {
    /// Count the attacks of every piece on `pos`'s board.
    pub(crate) fn of(pos: &Position) -> Self {
        let board = pos.board();
        let occ = board.occupied();
        let mut counts = AttackCounts {
            once: [Bitboard::EMPTY; Color::COUNT],
            twice: [Bitboard::EMPTY; Color::COUNT],
        };
        for color in [Color::Black, Color::White] {
            // No two pawns of a side attack the same square, so they are one set.
            let mut once = board.pieces_pattern(color, pat::PAWN).pawn_advance(color);
            let mut twice = Bitboard::EMPTY;
            let mut add = |pattern: usize, attacks: &dyn Fn(Square) -> Bitboard| {
                for sq in board.pieces_pattern(color, pattern).squares() {
                    let to = attacks(sq);
                    twice |= once & to;
                    once |= to;
                }
            };
            add(pat::LANCE, &|sq| lance_attacks(color, sq, occ));
            add(pat::KNIGHT, &|sq| knight_attacks(color, sq));
            add(pat::SILVER, &|sq| silver_attacks(color, sq));
            add(pat::GOLD, &|sq| gold_attacks(color, sq));
            add(pat::BISHOP, &|sq| bishop_attacks(sq, occ));
            add(pat::ROOK, &|sq| rook_attacks(sq, occ));
            add(pat::HORSE, &|sq| horse_attacks(sq, occ));
            add(pat::DRAGON, &|sq| dragon_attacks(sq, occ));
            add(pat::KING, &|sq| king_attacks(color, sq));
            counts.once[color.index()] = once;
            counts.twice[color.index()] = twice;
        }
        counts
    }

    /// Attacks on `sq` by `color`'s pieces, at most two.
    #[inline(always)]
    fn capped(&self, color: Color, sq: Square) -> usize {
        let i = color.index();
        usize::from(self.once[i].test(sq)) + usize::from(self.twice[i].test(sq))
    }

    /// The block a piece on `sq` belongs to, seen from `perspective`.
    #[inline(always)]
    fn block(&self, perspective: Color, sq: Square) -> usize {
        3 * self.capped(perspective, sq) + self.capped(perspective.flip(), sq)
    }

    /// The first row of that block.
    #[inline(always)]
    pub(super) fn first_row(&self, perspective: Color, sq: Square) -> FeatureIndex {
        (BLOCK_FEATURES * self.block(perspective, sq)) as FeatureIndex
    }
}

/// The active-feature multiset of one position and perspective, in ascending order.
#[derive(Clone, Debug)]
pub(crate) struct FeatureSet {
    indices: [FeatureIndex; MAX_ACTIVE_FEATURES],
}

impl FeatureSet {
    pub(crate) const fn new() -> Self {
        FeatureSet {
            indices: [0; MAX_ACTIVE_FEATURES],
        }
    }

    /// Overwrite `self` with the multiset [`active_features`] would list, given `counts` of
    /// `pos`, which serve both perspectives.
    ///
    /// The list comes out in order without a sort. The board is read plane by plane, which is
    /// the order within a block, and each feature then goes to the next place of its block.
    ///
    /// # Panics
    /// Panics if `pos` is missing `perspective`'s king or holds more than 38 other pieces.
    pub(crate) fn fill_from_counts(
        &mut self,
        pos: &Position,
        perspective: Color,
        counts: &AttackCounts,
    ) {
        let (sq_k_code, _) = king_code(pos, perspective);
        let base = encode_feature(sq_k_code, BONA_PIECE_ZERO);
        let board = pos.board();

        // The board pieces in the order of their places within a block.
        let mut pieces = [(0 as FeatureIndex, 0u8); MAX_ACTIVE_FEATURES];
        let mut sizes = [0u8; BLOCKS];
        let mut read = |plane: usize, sq: Square, place: usize| {
            let block = counts.block(perspective, sq);
            sizes[block] += 1;
            let row = F_PAWN + SQ_NB * plane + from_persp(sq, perspective).index() as usize;
            pieces[place] = (base + row as FeatureIndex, block as u8);
        };
        let planes = |plane: usize| {
            let color = if plane.is_multiple_of(2) {
                perspective
            } else {
                perspective.flip()
            };
            board.pieces_pattern(color, PLANE_PATTERNS[plane / 2])
        };
        let on_board = match perspective {
            Color::Black => {
                let mut end = 0;
                for plane in 0..2 * PLANE_PATTERNS.len() {
                    for sq in planes(plane).squares() {
                        read(plane, sq, end);
                        end += 1;
                    }
                }
                0..end
            }
            // White's squares are numbered from the other end, so everything runs backwards.
            Color::White => {
                let mut start = MAX_ACTIVE_FEATURES;
                for plane in (0..2 * PLANE_PATTERNS.len()).rev() {
                    for sq in planes(plane).squares() {
                        start -= 1;
                        read(plane, sq, start);
                    }
                }
                start..MAX_ACTIVE_FEATURES
            }
        };

        // Block 0 opens with the padding and the hands, whose rows are the lowest.
        let hands = [perspective, perspective.flip()].map(|color| pos.hand(color));
        let in_hand = |hand: &Hand| HAND_KINDS.map(|kind| usize::from(hand.count(kind)));
        let held: usize = hands.iter().flat_map(|hand| in_hand(hand)).sum();
        let padding = MAX_ACTIVE_FEATURES - on_board.len() - held;
        self.indices[..padding].fill(base);
        let mut next = padding;
        for kind in HAND_KINDS {
            for (hand, is_friend) in hands.iter().zip([true, false]) {
                let first = base + hand_plane(kind, is_friend) as FeatureIndex;
                for held in 1..=FeatureIndex::from(hand.count(kind)) {
                    self.indices[next] = first + held;
                    next += 1;
                }
            }
        }

        let mut places = [0usize; BLOCKS];
        for (place, size) in places.iter_mut().zip(sizes) {
            *place = next;
            next += usize::from(size);
        }
        for &(index, block) in &pieces[on_board] {
            let block = usize::from(block);
            self.indices[places[block]] = index + (BLOCK_FEATURES * block) as FeatureIndex;
            places[block] += 1;
        }
        debug_assert!(self.indices.is_sorted());
    }

    /// [`fill_from_counts`](Self::fill_from_counts), counting the attacks itself.
    #[cfg(test)]
    pub(crate) fn fill(&mut self, pos: &Position, perspective: Color) {
        self.fill_from_counts(pos, perspective, &AttackCounts::of(pos));
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[FeatureIndex] {
        &self.indices
    }

    #[cfg(test)]
    pub(crate) fn to_indices(&self) -> Vec<FeatureIndex> {
        self.indices.to_vec()
    }
}

/// What turns one [`FeatureSet`] into another, on the stack.
pub(crate) struct FeatureDiff {
    removed: [FeatureIndex; MAX_ACTIVE_FEATURES],
    added: [FeatureIndex; MAX_ACTIVE_FEATURES],
    /// Both lists have this length, as both sets do.
    len: usize,
}

impl FeatureDiff {
    /// `removed = before - after` and `added = after - before`, both ascending.
    #[inline]
    pub(crate) fn between(before: &FeatureSet, after: &FeatureSet) -> Self {
        let mut diff = FeatureDiff {
            removed: [0; MAX_ACTIVE_FEATURES],
            added: [0; MAX_ACTIVE_FEATURES],
            len: 0,
        };
        let (b, a) = (&before.indices, &after.indices);
        let (mut i, mut j) = (0, 0);
        let (mut removed, mut added) = (0, 0);
        // Both heads are always written and the lengths decide what stays: which one is
        // smaller cannot be predicted, so there is no branch on it.
        while i < b.len() && j < a.len() {
            let (gone, new) = (b[i], a[j]);
            diff.removed[removed] = gone;
            diff.added[added] = new;
            removed += usize::from(gone < new);
            added += usize::from(new < gone);
            i += usize::from(gone <= new);
            j += usize::from(new <= gone);
        }
        for &index in &b[i..] {
            diff.removed[removed] = index;
            removed += 1;
        }
        for &index in &a[j..] {
            diff.added[added] = index;
            added += 1;
        }
        debug_assert_eq!(removed, added, "the sets are equally large");
        diff.len = removed;
        diff
    }

    #[inline]
    pub(crate) fn removed(&self) -> &[FeatureIndex] {
        &self.removed[..self.len]
    }

    #[inline]
    pub(crate) fn added(&self) -> &[FeatureIndex] {
        &self.added[..self.len]
    }

    /// Whether applying the difference touches fewer columns than a rebuild.
    #[inline]
    pub(crate) fn beats_rebuild(&self) -> bool {
        2 * self.len < MAX_ACTIVE_FEATURES
    }
}

/// [`FeatureDiff::between`] in the form the bitset shapes' tests call.
#[cfg(test)]
pub(crate) fn diff_feature_sets(
    before: &FeatureSet,
    after: &FeatureSet,
    removed: &mut Vec<FeatureIndex>,
    added: &mut Vec<FeatureIndex>,
) {
    let diff = FeatureDiff::between(before, after);
    *removed = diff.removed().to_vec();
    *added = diff.added().to_vec();
}

#[cfg(test)]
mod tests;
