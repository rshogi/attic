//! The derive of a net read with `hm`, where a frame whose king crosses the fifth file is read the other way
//! and its pair sum is rebuilt, from the state it last had in that fold (`FinnyCache`) or from nothing.

use attic_state::Color;

use crate::tokens::{FeatureIndex, PerspectiveDelta};

use super::super::cache::{FinnyCache, FoldEntry, TokenList};
use super::super::field::touch_field;
use super::super::moment::touch_moment;
use super::super::pair::touch_pairs_hm;
use super::super::shape::HM_NOPAIRFOLD;
use super::super::{PAIR, SymNetwork};
use super::{Accumulator, LINEAGE_LIMIT, PairSum, accumulate, position_of};

impl Accumulator {
    /// [`Self::derive_into_cached`] for a net read with `hm`.
    ///
    /// Each frame is read in its own fold, mirrored when its own king is on the sixth to ninth file, and a
    /// move can change that for one frame and not the other. A frame whose fold holds still is derived as
    /// ever, except that the rows it takes out and puts in are the reflected ones if it is folded. A frame
    /// whose own king crossed the line between the fifth file and the sixth is read the other way now, which
    /// changes every board token of it, so it is built again from the tokens on the board after the move:
    /// forty rows of the embedding, the same of the moment and the field, and its pair sum. That is about one
    /// derive in twenty-five in a search, and every other derive is the incremental update it was.
    ///
    /// The pair sum is the costly part, a row for each of the 780 pairs, and it is not built from nothing
    /// unless it has to be. `cache` holds the state each frame was last in under each fold; the frame's pair
    /// sum is that state's, moved by the tokens the boards differ in, which is a dozen or so where a sum from
    /// nothing is forty. The state the frame leaves is kept for its return, and the state it enters is kept
    /// too, so that a sibling move crossing the same way starts from it. A frame is summed from nothing when
    /// there is no state for the fold, when the boards differ in so many tokens that the moves would read more
    /// rows than the sum does, or when the state has been moved by more than [`LINEAGE_LIMIT`] tokens.
    ///
    /// Under [`HM_NOPAIRFOLD`] the pair table is read at the tokens as they stand, so a frame's pair sum does
    /// not depend on its fold: both frames' are moved by the move's tokens as a net without `hm` moves them,
    /// a crossing rebuilds the embedding, the moment and the field and nothing of the table, and `cache` is
    /// not read.
    ///
    /// The set of tokens `active` is the board as each frame numbers it, never reflected; the reflection is
    /// applied where the rows are read. A split accumulator keeps the board in its lists by owner instead, and a
    /// crossing reads it from them.
    pub(super) fn derive_hm(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        halves: &[&PerspectiveDelta; Color::COUNT],
        cache: &mut FinnyCache,
    ) {
        use crate::tokens::{folds_for_king, is_own_king, mirror_row};

        // The fold of each frame after the move: an own king among the tokens it gains says where it
        // stands now, and a frame that gains none keeps the fold it had.
        let mut rebuild = [false; Color::COUNT];
        for (i, half) in halves.iter().enumerate() {
            dst.folded[i] = src.folded[i];
            if let Some(&king) = half.added().iter().find(|&&token| is_own_king(token)) {
                dst.folded[i] = folds_for_king(king);
            }
            rebuild[i] = dst.folded[i] != src.folded[i];
        }

        // The power sums, the moment and the field of the frames that hold their fold, from the parent in one
        // pass with the rows reflected if the frame is folded. A frame that rebuilds is written below.
        for (i, half) in halves.iter().enumerate() {
            dst.copy_sums_from(src, i);
            if rebuild[i] {
                continue;
            }
            dst.lineage[i] =
                src.lineage[i].saturating_add((half.removed().len() + half.added().len()) as u32);
            if !src.folded[i] {
                accumulate(
                    &src.sums[i],
                    &mut dst.sums[i],
                    &net.embed,
                    half.removed(),
                    half.added(),
                );
                continue;
            }
            let (mut removed, mut added) = ([0 as FeatureIndex; 2], [0 as FeatureIndex; 2]);
            for (slot, &token) in removed.iter_mut().zip(half.removed()) {
                *slot = mirror_row(token);
            }
            for (slot, &token) in added.iter_mut().zip(half.added()) {
                *slot = mirror_row(token);
            }
            accumulate(
                &src.sums[i],
                &mut dst.sums[i],
                &net.embed,
                &removed[..half.removed().len()],
                &added[..half.added().len()],
            );
        }

        // The tokens, the pair sums and the moment and field of the frames that hold their fold, token by
        // token as in the unfolded derive: each removal leaves `active` before its pairs are taken out, and
        // each addition enters it after its pairs are put in. A pair table read unfolded does not care what
        // fold a frame is in, so under `HM_NOPAIRFOLD` both frames' pair sums are moved here, crossed or not.
        let keep = [!rebuild[0], !rebuild[1]];
        let (pair_fold, pair_keep) = match HM_NOPAIRFOLD {
            true => ([false; Color::COUNT], [true; Color::COUNT]),
            false => (src.folded, keep),
        };
        let (black, white) = (halves[0], halves[1]);
        let (b, w) = (Color::Black.index(), Color::White.index());
        // A split accumulator's lists index the split tables; checked once here, not at each touch.
        #[cfg(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ))]
        let table = dst.split.is_some().then(|| split_table(net));
        // A split accumulator keeps its tokens in the lists and no `active` beside them.
        #[cfg(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ))]
        let lists = table.is_some();
        #[cfg(not(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        )))]
        let lists = false;
        for (&token, &other) in black.removed().iter().zip(white.removed()) {
            if !lists {
                for (i, token) in [(b, token), (w, other)] {
                    let at = position_of(&dst.active[i], token)
                        .expect("a removed token was not in the accumulator it is removed from");
                    dst.active[i].swap_remove(at);
                }
            }
            #[cfg(all(
                feature = "sym_hm",
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "f16c"
            ))]
            if let (Some(split), Some(table)) = (dst.split.as_mut(), table) {
                split.remove(token);
                touch_split(
                    &mut dst.pair,
                    table,
                    token,
                    split,
                    -1.0,
                    pair_fold,
                    pair_keep,
                );
            } else {
                touch_pairs_hm(
                    &mut dst.pair,
                    net,
                    token,
                    &dst.active[b],
                    -1.0,
                    pair_fold,
                    pair_keep,
                );
            }
            #[cfg(not(all(
                feature = "sym_hm",
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "f16c"
            )))]
            touch_pairs_hm(
                &mut dst.pair,
                net,
                token,
                &dst.active[b],
                -1.0,
                pair_fold,
                pair_keep,
            );
            for (i, token) in [(b, token), (w, other)] {
                if keep[i] {
                    let row = if src.folded[i] {
                        mirror_row(token)
                    } else {
                        token
                    };
                    touch_moment(&mut dst.moment[i], net, row, -1.0);
                    touch_field(&mut dst.field[i], net, row, -1.0);
                }
            }
        }
        for (&token, &other) in black.added().iter().zip(white.added()) {
            #[cfg(all(
                feature = "sym_hm",
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "f16c"
            ))]
            if let (Some(split), Some(table)) = (dst.split.as_mut(), table) {
                touch_split(
                    &mut dst.pair,
                    table,
                    token,
                    split,
                    1.0,
                    pair_fold,
                    pair_keep,
                );
                split.push(token);
            } else {
                touch_pairs_hm(
                    &mut dst.pair,
                    net,
                    token,
                    &dst.active[b],
                    1.0,
                    pair_fold,
                    pair_keep,
                );
            }
            #[cfg(not(all(
                feature = "sym_hm",
                target_arch = "x86_64",
                target_feature = "avx2",
                target_feature = "f16c"
            )))]
            touch_pairs_hm(
                &mut dst.pair,
                net,
                token,
                &dst.active[b],
                1.0,
                pair_fold,
                pair_keep,
            );
            for (i, token) in [(b, token), (w, other)] {
                if keep[i] {
                    let row = if src.folded[i] {
                        mirror_row(token)
                    } else {
                        token
                    };
                    touch_moment(&mut dst.moment[i], net, row, 1.0);
                    touch_field(&mut dst.field[i], net, row, 1.0);
                }
                if !lists {
                    dst.active[i].push(token);
                }
            }
        }

        // A frame whose fold changed is built again from the board it now reads.
        if rebuild.contains(&true) && !HM_NOPAIRFOLD {
            cache.for_net(net);
        }
        for (i, _) in rebuild.iter().enumerate().filter(|(_, crossed)| **crossed) {
            dst.moment[i].fill(0.0);
            dst.field[i].fill(0.0);
            // The board the frame now reads, in the black frame's numbering and then as the frame numbers it
            // (`TokenList::black` turns a list either way, `other_frame` being its own inverse).
            let now = dst.black_tokens(i);
            dst.sum_frame(net, i, TokenList::black(now.as_slice(), i).as_slice());
            // Its pair sum was moved by the move above, as the unfolded table it is read in is.
            if HM_NOPAIRFOLD {
                continue;
            }

            // The state the frame leaves, in the fold it leaves, for when its king comes back.
            cache.folds[i][usize::from(src.folded[i])] = Some(FoldEntry {
                tokens: src.black_tokens(i),
                pair: src.pair[i]
                    .as_slice()
                    .try_into()
                    .expect("a pair sum is PAIR long"),
                lineage: src.lineage[i],
            });
            // The pair sum it enters, read in the black frame's numbering (`touch_pairs_hm` reads the table in
            // it), and the state it now has kept for a sibling that crosses the same way.
            let entering = cache.folds[i][usize::from(dst.folded[i])];
            let built = Self::pair_from(net, i, dst.folded, entering.as_ref(), &now, cache);
            dst.pair[i].copy_from_slice(&built.pair);
            dst.lineage[i] = built.lineage;
            cache.folds[i][usize::from(dst.folded[i])] = Some(built);
        }
    }

    /// Frame `i`'s tokens in the black frame's numbering: from `active`, or from the lists by owner of a split
    /// accumulator, which keeps no `active`.
    fn black_tokens(&self, i: usize) -> TokenList {
        #[cfg(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ))]
        if let Some(split) = &self.split {
            return split.black_tokens();
        }
        TokenList::black(&self.active[i], i)
    }

    /// Frame `i`'s pair sum over `now` (the black frame's numbering) in the folds `folded`: from `entry`, the
    /// state the frame last had in the fold it is in, moved by the tokens the two differ in, or from nothing.
    ///
    /// Each token that `entry` has and `now` does not leaves the list before its rows are taken out, and each
    /// one `now` has and `entry` does not has its rows put in before it joins, as a derive does, so the list
    /// at every touch is the other tokens present. From nothing is the same thing from an empty list, a token
    /// at a time against the ones before it, which is the order [`Accumulator::refresh`] gives: the bits are a
    /// refresh's.
    fn pair_from(
        net: &SymNetwork,
        i: usize,
        folded: [bool; Color::COUNT],
        entry: Option<&FoldEntry>,
        now: &TokenList,
        #[cfg_attr(not(test), allow(unused_variables))] cache: &mut FinnyCache,
    ) -> FoldEntry {
        use super::super::TOKENS;

        const WORDS: usize = TOKENS.div_ceil(64);
        let mut update = [false; Color::COUNT];
        update[i] = true;
        let mut sums = [vec![0.0; PAIR], vec![0.0; PAIR]];

        // What the boards differ in, through a set of `entry`'s tokens: what is left of it after `now`'s are
        // taken out is what left, and what of `now` was not in it is what came.
        let mut changes = None;
        if let Some(entry) = entry.filter(|e| e.lineage < LINEAGE_LIMIT) {
            let mut had = [0u64; WORDS];
            for &t in entry.tokens.as_slice() {
                had[t as usize / 64] |= 1 << (t % 64);
            }
            let mut came = TokenList::new();
            for &t in now.as_slice() {
                let (word, bit) = (t as usize / 64, 1u64 << (t % 64));
                if had[word] & bit != 0 {
                    had[word] &= !bit;
                } else {
                    came.push(t);
                }
            }
            let mut went = TokenList::new();
            for &t in entry.tokens.as_slice() {
                if had[t as usize / 64] & (1 << (t % 64)) != 0 {
                    went.push(t);
                }
            }
            // A touch reads a row for each other token present, so the moves read about `(went + came) · n`
            // rows and a sum from nothing `n (n − 1) / 2`.
            let n = now.len();
            let moves = went.len() + came.len();
            let lineage = entry.lineage.saturating_add(moves as u32);
            if 2 * moves < n.saturating_sub(1) && lineage <= LINEAGE_LIMIT {
                changes = Some((entry, went, came, lineage));
            }
        }

        // A split table is read through lists by owner, kept beside `list` as a derive keeps them.
        #[cfg(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        ))]
        let split_net = net.pair.half().is_some_and(|half| half.is_split());
        #[cfg(not(all(
            feature = "sym_hm",
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c"
        )))]
        let split_net = false;
        let (list, lineage) = match changes {
            Some((entry, went, came, lineage)) if split_net => {
                sums[i].copy_from_slice(&entry.pair);
                Self::split_moves(
                    net,
                    &mut sums,
                    entry.tokens,
                    &went,
                    &came,
                    folded,
                    update,
                    lineage,
                )
            }
            None if split_net => Self::split_moves(
                net,
                &mut sums,
                TokenList::new(),
                &TokenList::new(),
                now,
                folded,
                update,
                0,
            ),
            Some((entry, went, came, lineage)) => {
                sums[i].copy_from_slice(&entry.pair);
                let mut list = entry.tokens;
                for &t in went.as_slice() {
                    list.remove(t);
                    touch_pairs_hm(&mut sums, net, t, list.as_slice(), -1.0, folded, update);
                }
                for &t in came.as_slice() {
                    touch_pairs_hm(&mut sums, net, t, list.as_slice(), 1.0, folded, update);
                    list.push(t);
                }
                #[cfg(test)]
                {
                    cache.from_entry += 1;
                }
                (list, lineage)
            }
            None => {
                let mut list = TokenList::new();
                for &t in now.as_slice() {
                    touch_pairs_hm(&mut sums, net, t, list.as_slice(), 1.0, folded, update);
                    list.push(t);
                }
                #[cfg(test)]
                {
                    cache.from_nothing += 1;
                }
                (list, 0)
            }
        };
        #[cfg(test)]
        if split_net {
            if lineage == 0 {
                cache.from_nothing += 1;
            } else {
                cache.from_entry += 1;
            }
        }
        FoldEntry {
            tokens: list,
            pair: sums[i]
                .as_slice()
                .try_into()
                .expect("a pair sum is PAIR long"),
            lineage,
        }
    }

    /// [`Self::pair_from`]'s moves for a split table: `list` taken to `list − went + came` with lists by owner
    /// beside it, each token's pairs out before it leaves and in before it joins.
    #[cfg(all(
        feature = "sym_hm",
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "f16c"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn split_moves(
        net: &SymNetwork,
        sums: &mut [Vec<PairSum>; Color::COUNT],
        mut list: TokenList,
        went: &TokenList,
        came: &TokenList,
        folded: [bool; Color::COUNT],
        update: [bool; Color::COUNT],
        lineage: u32,
    ) -> (TokenList, u32) {
        // A fold entry for the board as it is: its sum is the frame's, and there is nothing to touch.
        if went.len() == 0 && came.len() == 0 {
            return (list, lineage);
        }
        let table = split_table(net);
        let mut split = super::super::halfpp::Split::from_tokens(list.as_slice());
        for &t in went.as_slice() {
            list.remove(t);
            split.remove(t);
            touch_split(sums, table, t, &split, -1.0, folded, update);
        }
        for &t in came.as_slice() {
            touch_split(sums, table, t, &split, 1.0, folded, update);
            list.push(t);
            split.push(t);
        }
        (list, lineage)
    }

    #[cfg(not(all(
        feature = "sym_hm",
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "f16c"
    )))]
    #[allow(clippy::too_many_arguments)]
    fn split_moves(
        _net: &SymNetwork,
        _sums: &mut [Vec<PairSum>; Color::COUNT],
        _list: TokenList,
        _went: &TokenList,
        _came: &TokenList,
        _folded: [bool; Color::COUNT],
        _update: [bool; Color::COUNT],
        _lineage: u32,
    ) -> (TokenList, u32) {
        unreachable!("a split table is read only by an hm build with AVX2")
    }
}

/// `net`'s pair table as a split accumulator reads it.
///
/// # Panics
/// Panics if the table was not built for `HalfMode::Split`: the accumulator's lists would index it past its
/// end. Checked in release as in debug.
#[cfg(all(
    feature = "sym_hm",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c"
))]
#[inline]
fn split_table(net: &SymNetwork) -> super::super::halfpp::SplitTable<'_> {
    net.pair
        .half()
        .and_then(|half| half.as_split())
        .expect("a split accumulator touched a pair table that is not split")
}

/// A touch of `token`'s pairs through the accumulator's lists by owner (`halfpp::Split`), into the frames
/// `update` names: what `touch_pairs_hm` does, with the others already sorted and turned to offsets.
#[cfg(all(
    feature = "sym_hm",
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "f16c"
))]
#[inline]
fn touch_split(
    sums: &mut [Vec<PairSum>; Color::COUNT],
    table: super::super::halfpp::SplitTable<'_>,
    token: FeatureIndex,
    split: &super::super::halfpp::Split,
    sign: PairSum,
    folded: [bool; Color::COUNT],
    update: [bool; Color::COUNT],
) {
    table.touch(sums, token, split, sign, folded, update);
}
