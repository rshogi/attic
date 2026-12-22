//! The accumulator the search threads through the tree, and what a derive needs.

use attic_state::{Color, Position};

#[cfg(not(feature = "sym_token"))]
use crate::features::{FeatureIndex, MoveDelta, active_features, active_features_into};
#[cfg(feature = "sym_token")]
use crate::tokens::{
    FeatureIndex, MAX_ACTIVE_FEATURES, MoveDelta, PerspectiveDelta, active_features,
};

use super::cache::FinnyCache;
#[cfg(feature = "sym_token")]
use super::field::touch_field;
#[cfg(feature = "sym_token")]
use super::moment::touch_moment;
#[cfg(feature = "sym_token")]
use super::pair::{touch_pairs, touch_pairs_hm};
#[cfg(feature = "sym_token")]
use super::shape::HM;
use super::{DIM, FIELD_LEN, MOMENT_LEN, ORDER, PAIR, POWER_LEN, SymNetwork};

/// What the pair sums are accumulated in. `f64`, which is not what the table is
/// stored in (halves) or the forward pass computes in (`f32`): see the note on
/// [`Accumulator`].
pub(super) type PairSum = f64;

/// What the second moment's sums are accumulated in.
pub(super) type MomentSum = f64;

/// What the square field's sums are accumulated in.
pub(super) type FieldSum = f64;

/// The accumulator the search threads through the tree.
///
/// Holds each perspective's power sums, and in the token shapes the tokens they
/// were built from.
///
/// ## Why the sums update incrementally and the polynomials do not
///
/// `p_k[c] = Σ_i v_i[c]^k` is a sum over tokens, so a token leaving subtracts
/// its own `k`-th powers and a token arriving adds them — the other
/// thirty-eight are untouched. The elementary symmetric polynomials that
/// [`elementary_from_power`] derives are *not* sums over tokens and cannot be
/// updated this way, which is exactly why the accumulator stores `p` and the
/// evaluation converts. That conversion is `ORDER · DIM` multiply-adds once
/// per evaluation rather than per token, and it is the whole reason Newton's
/// identities are in the forward at all.
///
/// ## How a derive gets from one position to the next
///
/// The search hands every derive the accumulator of the position's parent and
/// the `MoveDelta` of the move between them, and that names the (at most) two
/// features that leave and the two that arrive without looking at the board.
/// Every shape applies it to the parent's sums. The KP and HalfKP shapes used to
/// scan the new position and diff its list against one they held instead, which
/// found the same four or so features and cost a scan and two sorts per node,
/// more than the rest of the derive put together.
///
/// The one move a delta cannot describe is HalfKP's own-king move: every
/// feature of that half is crossed with the king's square, so all forty change.
/// That half is rebuilt from the position after the move, which is forty rows
/// where a diff of the two lists would have been seventy-six.
///
/// ## The token shapes' set of tokens
///
/// In the token shapes `active` is kept up to date by the same delta, so that
/// anything that needs the other tokens present — a pair table pairs each
/// changed token with them — has the set it needs at the point it needs it: a
/// derive takes each removed token out of `active` *before* it subtracts the
/// token's row, and puts each added one in *after* it adds the row.
///
/// ## The pair table
///
/// A pair table is the one sum here that is over *pairs* of tokens, so a token
/// that arrives adds one row for every token already present and one that
/// leaves subtracts the same rows. That is why `active` is kept, and why the
/// order above matters: a capture takes the victim out, then the lifted piece,
/// and the lifted piece's rows against the victim are gone with the victim's.
///
/// Both frames' pair sums are moved by one call, from the black frame's tokens:
/// a row of the table holds both frames' channels for a pair (`pair_table.rs`).
///
/// Each of those is a floating-point sum taken out of a larger one, which is
/// where `f32` drifts, so the pair sum is accumulated in `f64`. A token's rows,
/// at most thirty-nine, are added up in `f32` first and go into it as one total
/// (`touch_pairs`), so the `f64` sum takes one rounding per token touched. The
/// search seeds the root with [`Accumulator::refresh`] every iteration, which is
/// what keeps the drift to a few plies' worth; see `tests/sym_network.rs` for how
/// much that is on a trained net.
#[derive(Debug, Clone)]
pub struct Accumulator {
    /// `[perspective][POWER_LEN]`, indexed by [`Color::index`]; within one
    /// perspective `[order][channel]`.
    sums: [Vec<f32>; Color::COUNT],
    /// `[perspective][PAIR]`: the sum over the pair table of every pair of
    /// tokens present. Empty for a shape without one.
    pair: [Vec<PairSum>; Color::COUNT],
    /// `[perspective][MOMENT_LEN]`: the upper triangle of `Σ v vᵀ` over the
    /// tokens present. Empty for a shape without a second moment.
    moment: [Vec<MomentSum>; Color::COUNT],
    /// `[perspective][FIELD_LEN]`: the sum of the present tokens' rows of the
    /// field, `[square][channel]`. Empty for a shape without a field.
    field: [Vec<FieldSum>; Color::COUNT],
    /// The tokens present in each half, which a table over pairs of tokens is
    /// read against. The KP and HalfKP shapes have no such table and keep no
    /// list: the delta names what changes, and a half that is rebuilt is
    /// rebuilt from the position.
    #[cfg(feature = "sym_token")]
    active: [Vec<FeatureIndex>; Color::COUNT],
    /// Whether each frame is read mirrored (`hm`): its own king is on the sixth to ninth file. The sums above
    /// are those of the tokens `active` holds *after* this reflection, and `active` itself is kept as the
    /// frame numbers its tokens, unreflected, so that a frame that has to be built again (its king crossed the
    /// fifth file) is built from what is on the board. Always `false` in a build without `hm`.
    #[cfg(feature = "sym_token")]
    folded: [bool; Color::COUNT],
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl Accumulator {
    pub fn new() -> Self {
        Accumulator {
            sums: [vec![0.0; POWER_LEN], vec![0.0; POWER_LEN]],
            pair: [vec![0.0; PAIR], vec![0.0; PAIR]],
            moment: [vec![0.0; MOMENT_LEN], vec![0.0; MOMENT_LEN]],
            field: [vec![0.0; FIELD_LEN], vec![0.0; FIELD_LEN]],
            #[cfg(feature = "sym_token")]
            active: [
                Vec::with_capacity(MAX_ACTIVE_FEATURES),
                Vec::with_capacity(MAX_ACTIVE_FEATURES),
            ],
            #[cfg(feature = "sym_token")]
            folded: [false; Color::COUNT],
        }
    }

    /// Rebuild both perspectives from scratch.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king.
    pub fn refresh(&mut self, net: &SymNetwork, pos: &Position) {
        for color in [Color::Black, Color::White] {
            let i = color.index();
            let features = active_features(pos, color);
            #[cfg(feature = "sym_token")]
            {
                self.folded[i] = HM && crate::tokens::folds(&features);
                self.pair[i].fill(0.0);
                self.moment[i].fill(0.0);
                self.field[i].fill(0.0);
                self.sum_frame(net, i, &features);
                self.active[i] = features;
            }
            #[cfg(not(feature = "sym_token"))]
            {
                accumulate(&ZERO_SUMS, &mut self.sums[i], &net.embed, &[], &features);
                self.pair[i].fill(0.0);
                self.moment[i].fill(0.0);
                self.field[i].fill(0.0);
            }
        }
        // Every pair once, each token against the ones before it, both frames at
        // once from the black frame's list.
        #[cfg(feature = "sym_token")]
        {
            let black = std::mem::take(&mut self.active[Color::Black.index()]);
            let folded = self.folded;
            for at in 0..black.len() {
                touch_pairs_hm(
                    &mut self.pair,
                    net,
                    black[at],
                    &black[..at],
                    1.0,
                    folded,
                    [true, true],
                );
            }
            self.active[Color::Black.index()] = black;
        }
    }

    /// The power sums, the second moment and the square field of frame `i` built from `tokens`, as that
    /// frame numbers them and unreflected: the frame's fold (`self.folded[i]`) is applied here, so that every
    /// caller states what is on the board and this decides which rows that is. The pair sum is not touched;
    /// it is over pairs and is the callers' to build, in the order they need.
    #[cfg(feature = "sym_token")]
    fn sum_frame(&mut self, net: &SymNetwork, i: usize, tokens: &[FeatureIndex]) {
        let mut buffer = [0 as FeatureIndex; MAX_ACTIVE_FEATURES];
        let rows: &[FeatureIndex] = if self.folded[i] {
            for (slot, &token) in buffer.iter_mut().zip(tokens) {
                *slot = crate::tokens::mirror_row(token);
            }
            &buffer[..tokens.len()]
        } else {
            tokens
        };
        accumulate(&ZERO_SUMS, &mut self.sums[i], &net.embed, &[], rows);
        for &row in rows {
            touch_moment(&mut self.moment[i], net, row, 1.0);
            touch_field(&mut self.field[i], net, row, 1.0);
        }
    }

    /// The power sums for one perspective, `[order][channel]`.
    pub fn perspective(&self, color: Color) -> &[f32] {
        &self.sums[color.index()]
    }

    /// The pair table's sum for one perspective, `[channel]`; empty without one.
    ///
    /// Accumulated in `f64` and handed over rounded to `f32`, which is what the
    /// forward pass computes in; see [`Accumulator`].
    pub fn pair(&self, color: Color) -> [f32; PAIR] {
        std::array::from_fn(|channel| self.pair[color.index()][channel] as f32)
    }

    /// The second moment's upper triangle for one perspective, `[entry]`; empty
    /// without one. Rounded to `f32` from the `f64` it is accumulated in.
    pub fn moment(&self, color: Color) -> [f32; MOMENT_LEN] {
        std::array::from_fn(|entry| self.moment[color.index()][entry] as f32)
    }

    /// The square field's sum for one perspective, `[square][channel]` flattened;
    /// empty without one. Rounded to `f32` from the `f64` it is accumulated in.
    pub fn field(&self, color: Color) -> [f32; FIELD_LEN] {
        std::array::from_fn(|at| self.field[color.index()][at] as f32)
    }

    /// Which frames are read mirrored; the tests state what the fold did from this.
    #[cfg(all(test, feature = "sym_hm"))]
    pub(super) fn folded_for_test(&self) -> [bool; Color::COUNT] {
        self.folded
    }

    /// The tokens present in one perspective, in no particular order.
    #[cfg(all(test, feature = "sym_token"))]
    pub(super) fn tokens(&self, color: Color) -> &[FeatureIndex] {
        &self.active[color.index()]
    }
}

/// KP and HalfKP: by the move's delta, from the parent's accumulator, with a
/// half rebuilt where the delta has none.
#[cfg(not(feature = "sym_token"))]
impl Accumulator {
    /// Derive the accumulator for the position after `mv` from `self`, the one
    /// before it.
    ///
    /// `pos` is the pre-move position and is left byte-for-byte unchanged: the
    /// do/undo happens inside, because a half that is rebuilt is rebuilt from
    /// the position after the move. Mirrors the NNUE accumulator's contract so
    /// that the search treats the two the same way.
    ///
    /// # Panics
    /// Panics if `pos` is missing either king, before or after `mv`.
    pub fn update_after_move(
        &self,
        net: &SymNetwork,
        pos: &mut Position,
        mv: attic_state::Move,
    ) -> Accumulator {
        let delta = MoveDelta::from_move(pos, mv);
        let undo = pos.do_move(mv);
        let mut next = Accumulator::new();
        // The one call site that has no cache to borrow from — the root, once
        // per iteration. The tree goes through `derive_into_cached`.
        let mut cache = FinnyCache::default();
        Self::derive_into_cached(self, &mut next, net, pos, &delta, &mut cache);
        pos.undo_move(mv, undo);
        next
    }

    /// Write into `dst` the accumulator of the position after the move `delta`
    /// describes, from `src`, which has to be the accumulator of the position the
    /// move was made from.
    ///
    /// Each half of `dst` is written from `src` in one pass, the parent's sums
    /// read, the move's rows taken out and put in, and the result stored: there is
    /// no copy of the parent first. Whatever `dst` held is overwritten.
    ///
    /// The delta is NNUE's, and the features it names are the ones the scan of a
    /// position would list: both read `features.rs`, which numbers K+P and HalfKP
    /// for every shape that uses them (its tests hold `MoveDelta::from_move` to
    /// the scan on every legal move of a spread of positions). A KP half always
    /// has one, two removed and two added at most. A HalfKP half has none when
    /// its own king moved, because every feature in it is crossed with that
    /// king's square: that half is summed again from the forty features of
    /// `post_pos`, through `cache`'s list so that the rebuild does not allocate.
    /// That is the only time `post_pos` and `cache` are read.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        post_pos: &Position,
        delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        for color in [Color::Black, Color::White] {
            let i = color.index();
            match delta.half(color) {
                Some(half) => accumulate(
                    &src.sums[i],
                    &mut dst.sums[i],
                    &net.embed,
                    half.removed(),
                    half.added(),
                ),
                None => {
                    active_features_into(post_pos, color, &mut cache.features);
                    accumulate(
                        &ZERO_SUMS,
                        &mut dst.sums[i],
                        &net.embed,
                        &[],
                        &cache.features,
                    );
                },
            }
        }
    }

    /// Incremental-only derive for lazy accumulator materialization when both
    /// halves have deltas (`delta.is_both_incremental()`).
    #[inline]
    pub fn derive_incremental(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        delta: &MoveDelta,
    ) {
        for color in [Color::Black, Color::White] {
            let i = color.index();
            let half = delta
                .half(color)
                .expect("derive_incremental requires incremental halves");
            accumulate(
                &src.sums[i],
                &mut dst.sums[i],
                &net.embed,
                half.removed(),
                half.added(),
            );
        }
    }
}

// The KP and HalfKP spaces have no pair table, second moment or square field
// (Manaka's shape grammar refuses them there), so the power sums are all a
// derive writes: the other three are empty in both accumulators.
#[cfg(not(feature = "sym_token"))]
const _: () = assert!(
    PAIR == 0 && MOMENT_LEN == 0 && FIELD_LEN == 0,
    "a KP or HalfKP shape carries nothing but its power sums"
);

/// The token shapes: by the move's delta, from the parent's accumulator.
#[cfg(feature = "sym_token")]
impl Accumulator {
    /// Derive the accumulator for the position after `mv` from `self`, the one
    /// before it.
    ///
    /// `pos` is the pre-move position and is not changed; it is `&mut` for the
    /// signature the other shapes have, where the move is done and undone
    /// inside.
    pub fn update_after_move(
        &self,
        net: &SymNetwork,
        pos: &mut Position,
        mv: attic_state::Move,
    ) -> Accumulator {
        let delta = MoveDelta::from_move(pos, mv);
        let mut next = Accumulator::new();
        Self::derive_into_cached(self, &mut next, net, pos, &delta, &mut FinnyCache);
        next
    }

    /// Write into `dst` the accumulator of the position after the move `delta`
    /// describes, from `src`, which has to be the accumulator of the position the
    /// move was made from. Whatever `dst` held is overwritten.
    ///
    /// The position and the cache go unread: a token's row does not depend on
    /// any other piece, so the delta is everything, and there is no bucket whose
    /// rebuild a cache could hold.
    ///
    /// The power sums are written from `src` in one pass, with no copy of the
    /// parent's first. The pair, moment and field sums and the set of tokens are
    /// copied and then changed, token by token: each removal leaves `active`
    /// before its row is subtracted and each addition enters it after its row is
    /// added, so at the moment a token's row is touched `active` is the set of
    /// *other* tokens present — what a table over pairs of tokens must read to
    /// subtract or add the right rows.
    ///
    /// # Panics
    /// Panics if a removed token is not present, which means `src` was not the
    /// accumulator of the position the move was made from.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        _post_pos: &Position,
        delta: &MoveDelta,
        _cache: &mut FinnyCache,
    ) {
        let halves = [Color::Black, Color::White]
            .map(|color| delta.half(color).expect("a token delta is never a rebuild"));
        if HM {
            Self::derive_hm(src, dst, net, &halves);
            return;
        }
        for (i, half) in halves.iter().enumerate() {
            // The power sums depend on nothing but the rows being taken out and put
            // in, and in what order, so they go in one pass ahead of the tables that
            // read `active`.
            accumulate(
                &src.sums[i],
                &mut dst.sums[i],
                &net.embed,
                half.removed(),
                half.added(),
            );
            dst.pair[i].copy_from_slice(&src.pair[i]);
            dst.moment[i].copy_from_slice(&src.moment[i]);
            dst.field[i].copy_from_slice(&src.field[i]);
            dst.active[i].clone_from(&src.active[i]);
        }
        let [black, white] = halves;
        dst.touch_tokens(net, black, white);
    }

    /// Incremental-only derive for lazy accumulator materialization.
    #[inline]
    pub fn derive_incremental(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        delta: &MoveDelta,
    ) {
        let halves = [Color::Black, Color::White]
            .map(|color| delta.half(color).expect("a token delta is never a rebuild"));
        if HM {
            Self::derive_hm(src, dst, net, &halves);
            return;
        }
        for (i, half) in halves.iter().enumerate() {
            accumulate(
                &src.sums[i],
                &mut dst.sums[i],
                &net.embed,
                half.removed(),
                half.added(),
            );
            dst.pair[i].copy_from_slice(&src.pair[i]);
            dst.moment[i].copy_from_slice(&src.moment[i]);
            dst.field[i].copy_from_slice(&src.field[i]);
            dst.active[i].clone_from(&src.active[i]);
        }
        let [black, white] = halves;
        dst.touch_tokens(net, black, white);
    }

    /// [`Self::derive_into_cached`] for a net read with `hm`.
    ///
    /// Each frame is read in its own fold, mirrored when its own king is on the sixth to ninth file, and a
    /// move can change that for one frame and not the other. A frame whose fold holds still is derived as
    /// ever, except that the rows it takes out and puts in are the reflected ones if it is folded. A frame
    /// whose own king crossed the line between the fifth file and the sixth is read the other way now, which
    /// changes every board token of it, so it is built again from the tokens on the board after the move:
    /// forty rows of the embedding, the same of the moment and the field, and its pair sum over the 780 pairs.
    /// That is a little over one derive in forty (`1.3%` of the frames' derives in play), and every other
    /// derive is the incremental update it was.
    ///
    /// The set of tokens `active` is the board as each frame numbers it, never reflected; the reflection is
    /// applied where the rows are read.
    fn derive_hm(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &SymNetwork,
        halves: &[&PerspectiveDelta; Color::COUNT],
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
            dst.pair[i].copy_from_slice(&src.pair[i]);
            dst.moment[i].copy_from_slice(&src.moment[i]);
            dst.field[i].copy_from_slice(&src.field[i]);
            dst.active[i].clone_from(&src.active[i]);
            if rebuild[i] {
                continue;
            }
            let fold = |token: FeatureIndex| {
                if src.folded[i] {
                    mirror_row(token)
                } else {
                    token
                }
            };
            let (mut removed, mut added) = ([0 as FeatureIndex; 2], [0 as FeatureIndex; 2]);
            for (slot, &token) in removed.iter_mut().zip(half.removed()) {
                *slot = fold(token);
            }
            for (slot, &token) in added.iter_mut().zip(half.added()) {
                *slot = fold(token);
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
        // each addition enters it after its pairs are put in.
        let keep = [!rebuild[0], !rebuild[1]];
        let (black, white) = (halves[0], halves[1]);
        let (b, w) = (Color::Black.index(), Color::White.index());
        for (&token, &other) in black.removed().iter().zip(white.removed()) {
            for (i, token) in [(b, token), (w, other)] {
                let at = position_of(&dst.active[i], token)
                    .expect("a removed token was not in the accumulator it is removed from");
                dst.active[i].swap_remove(at);
            }
            touch_pairs_hm(
                &mut dst.pair,
                net,
                token,
                &dst.active[b],
                -1.0,
                src.folded,
                keep,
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
            touch_pairs_hm(
                &mut dst.pair,
                net,
                token,
                &dst.active[b],
                1.0,
                src.folded,
                keep,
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
                dst.active[i].push(token);
            }
        }

        // A frame whose fold changed is built again from the board it now reads.
        for i in 0..Color::COUNT {
            if !rebuild[i] {
                continue;
            }
            dst.pair[i].fill(0.0);
            dst.moment[i].fill(0.0);
            dst.field[i].fill(0.0);
            let tokens = std::mem::take(&mut dst.active[i]);
            dst.sum_frame(net, i, &tokens);
            dst.active[i] = tokens;
            // This frame's pair sum, over every pair once and the black frame's list read in this frame's
            // numbering: the black list when this is the black frame, and the white list turned back to it
            // when it is the white (`touch_pairs_hm` reads the table in the black frame's numbering).
            let black_list = Self::black_list_of(&dst.active, i);
            let mut update = [false; Color::COUNT];
            update[i] = true;
            for at in 0..black_list.len() {
                touch_pairs_hm(
                    &mut dst.pair,
                    net,
                    black_list[at],
                    &black_list[..at],
                    1.0,
                    dst.folded,
                    update,
                );
            }
        }
    }

    /// The tokens of the black frame, unreflected, given the lists of both: frame `i`'s own list when `i` is the
    /// black frame, and the white list read through `other_frame` when it is the white. A frame that rebuilds
    /// its pair sum reads the table in the black frame's numbering whichever frame it is.
    fn black_list_of(active: &[Vec<FeatureIndex>; Color::COUNT], i: usize) -> Vec<FeatureIndex> {
        match i {
            0 => active[0].clone(),
            _ => active[1]
                .iter()
                .map(|&token| crate::tokens::other_frame(token))
                .collect(),
        }
    }

    /// The pair, moment and field sums and the sets of tokens of both halves,
    /// taken from what they hold to the position after the move. The power sums
    /// are not touched.
    ///
    /// The two halves name the same pieces in the same order, each as its own
    /// frame numbers them (`tokens::other_frame`), so the pair sums of both are
    /// moved by one call per token, from the black frame's tokens.
    fn touch_tokens(
        &mut self,
        net: &SymNetwork,
        black: &PerspectiveDelta,
        white: &PerspectiveDelta,
    ) {
        let (b, w) = (Color::Black.index(), Color::White.index());
        for (&token, &other) in black.removed().iter().zip(white.removed()) {
            for (i, token) in [(b, token), (w, other)] {
                let at = position_of(&self.active[i], token)
                    .expect("a removed token was not in the accumulator it is removed from");
                self.active[i].swap_remove(at);
            }
            touch_pairs(&mut self.pair, net, token, &self.active[b], -1.0);
            for (i, token) in [(b, token), (w, other)] {
                touch_moment(&mut self.moment[i], net, token, -1.0);
                touch_field(&mut self.field[i], net, token, -1.0);
            }
        }
        for (&token, &other) in black.added().iter().zip(white.added()) {
            touch_pairs(&mut self.pair, net, token, &self.active[b], 1.0);
            for (i, token) in [(b, token), (w, other)] {
                touch_moment(&mut self.moment[i], net, token, 1.0);
                touch_field(&mut self.field[i], net, token, 1.0);
                self.active[i].push(token);
            }
        }
    }
}

/// Where `token` is in `list`, the first place it is: what `iter().position` finds,
/// eight entries at a time. A position has each token once, so there is no second
/// place to be told apart from.
#[cfg(feature = "sym_token")]
#[inline]
fn position_of(list: &[FeatureIndex], token: FeatureIndex) -> Option<usize> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { position_of_avx2(list, token) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { position_of_wasm(list, token) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        list.iter().position(|&present| present == token)
    }
}

#[cfg(all(
    feature = "sym_token",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
#[target_feature(enable = "simd128")]
unsafe fn position_of_wasm(list: &[FeatureIndex], token: FeatureIndex) -> Option<usize> {
    use std::arch::wasm32::*;

    let needle = u32x4_splat(token);
    let mut at = 0;
    while at + 4 <= list.len() {
        // SAFETY: `at + 4 <= list.len()`.
        let chunk = unsafe { v128_load(list.as_ptr().add(at).cast()) };
        let mask = i32x4_bitmask(u32x4_eq(chunk, needle));
        if mask != 0 {
            return Some(at + mask.trailing_zeros() as usize);
        }
        at += 4;
    }
    for (offset, &present) in list[at..].iter().enumerate() {
        if present == token {
            return Some(at + offset);
        }
    }
    None
}

/// [`position_of`] on AVX2: a compare of eight entries and a mask for each whole
/// group, then the entries after the last whole group one at a time.
///
/// # Safety
/// The running CPU must support AVX2. The `cfg` that compiles this in names it,
/// and the build is for the host CPU, so it does.
#[cfg(all(feature = "sym_token", target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn position_of_avx2(list: &[FeatureIndex], token: FeatureIndex) -> Option<usize> {
    use std::arch::x86_64::*;

    let needle = _mm256_set1_epi32(token as i32);
    let mut at = 0;
    while at + 8 <= list.len() {
        // SAFETY: `at + 8 <= list.len()`; the load is unaligned.
        let group = unsafe { _mm256_loadu_si256(list.as_ptr().add(at).cast()) };
        let hits = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(group, needle)));
        if hits != 0 {
            return Some(at + hits.trailing_zeros() as usize);
        }
        at += 8;
    }
    list[at..]
        .iter()
        .position(|&present| present == token)
        .map(|place| at + place)
}

/// What a half's power sums start from when they are built rather than derived.
static ZERO_SUMS: [f32; POWER_LEN] = [0.0; POWER_LEN];

/// Write into `dst` the power sums `src` holds with the powers of the `removed`
/// features' rows taken out and the `added` ones put in, in that order.
///
/// `src` and `dst` are separate, so a derive reads its parent's sums and writes
/// its own in the same pass and never copies the parent's first; a rebuild
/// passes [`ZERO_SUMS`] as `src`.
///
/// The subtraction is not exact: `add` then `sub` of the same row restores the
/// sum only up to f32 rounding. Every shape composes these deltas from the
/// parent's accumulator at every node (a HalfKP half whose king moved starts
/// again from zero), and the search seeds the root with a fresh
/// [`Accumulator::refresh`] at the start of every search, which is what bounds
/// the drift to a search's depth.
///
/// Eight channels at a time, each group's sums read once from `src`, taken
/// through every feature in turn and written once to `dst`, where doing a
/// feature at a time reads and writes all of the sums for each. A channel sees
/// what it always saw — for each feature in order, `sums_k += sign · v^k` and
/// then the power raised by one more multiplication by `v`, `k` from one to
/// `ORDER` — so the sums are the same bits as copying `src` and updating it in
/// place.
fn accumulate(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: the `cfg` above is the build enabling AVX2 for the CPU it runs on.
        unsafe { accumulate_avx2(src, dst, embed, removed, added) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is enabled on this wasm32 build.
        unsafe { accumulate_wasm(src, dst, embed, removed, added) }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        accumulate_groups(src, dst, embed, removed, added);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
const TILE_WASM: usize = {
    let groups = DIM / 4;
    let mut tile = if 8 / ORDER > 0 { 8 / ORDER } else { 1 };
    while !groups.is_multiple_of(tile) {
        tile -= 1;
    }
    tile
};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn accumulate_wasm(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    use std::arch::wasm32::*;

    const LANES: usize = 4;
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    for &feature in removed.iter().chain(added) {
        assert!(
            (feature as usize + 1) * DIM <= embed.len(),
            "a feature is a row of the embedding"
        );
    }
    for tile in (0..DIM / LANES).step_by(TILE_WASM) {
        let at = tile * LANES;
        let mut sums = [[f32x4_splat(0.0); ORDER]; TILE_WASM];
        for (t, group) in sums.iter_mut().enumerate() {
            for (k, slot) in group.iter_mut().enumerate() {
                // SAFETY: `k * DIM + at + t * 4 + 4 <= ORDER * DIM`.
                *slot = unsafe { v128_load(src.as_ptr().add(k * DIM + at + t * LANES).cast()) };
            }
        }
        for (features, subtract) in [(removed, true), (added, false)] {
            for &feature in features {
                // SAFETY: `(feature + 1) * DIM <= embed.len()` asserted above.
                let row = unsafe { embed.as_ptr().add(feature as usize * DIM + at) };
                for (t, group) in sums.iter_mut().enumerate() {
                    // SAFETY: `at + (t + 1) * 4 <= DIM`.
                    let value = unsafe { v128_load(row.add(t * LANES).cast()) };
                    let mut power = value;
                    for (k, slot) in group.iter_mut().enumerate() {
                        *slot = if subtract {
                            f32x4_sub(*slot, power)
                        } else {
                            f32x4_add(*slot, power)
                        };
                        if k + 1 < ORDER {
                            power = f32x4_mul(power, value);
                        }
                    }
                }
            }
        }
        for (t, group) in sums.iter().enumerate() {
            for (k, &slot) in group.iter().enumerate() {
                // SAFETY: `k * DIM + at + t * 4 + 4 <= ORDER * DIM`.
                unsafe { v128_store(dst.as_mut_ptr().add(k * DIM + at + t * LANES).cast(), slot) };
            }
        }
    }
}

/// How many groups of eight channels [`accumulate_avx2`] carries through the
/// features at once: as many as keep their `ORDER` sums, and the row being added, in
/// the sixteen registers, and a whole number of them to a row. Eight for the first
/// order, whose sums are one register a group, and fewer for the higher ones.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const TILE: usize = {
    let groups = DIM / 8;
    let mut tile = if 8 / ORDER > 0 { 8 / ORDER } else { 1 };
    while !groups.is_multiple_of(tile) {
        tile -= 1;
    }
    tile
};

/// [`accumulate_groups`] with a tile of groups taken through the features together,
/// so that a feature's row is found once for the tile where the group at a time
/// finds it again for every group, and the vector instructions are the whole of the
/// loop's body.
///
/// A channel sees what it always saw — for each feature in order, `sums_k += sign ·
/// v^k` and then the power raised by one more multiplication by `v`, `k` from one to
/// `ORDER` — and channels do not read each other, so the sums are the same bits.
///
/// # Safety
/// The running CPU must support AVX2. The `cfg` that compiles this in names it,
/// and the build is for the host CPU, so it does.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    use std::arch::x86_64::*;

    const LANES: usize = 8;
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    // Every row read is `feature · DIM` in, `DIM` long; the check is once per
    // feature and not once per group.
    for &feature in removed.iter().chain(added) {
        assert!(
            (feature as usize + 1) * DIM <= embed.len(),
            "a feature is a row of the embedding"
        );
    }
    for tile in (0..DIM / LANES).step_by(TILE) {
        let at = tile * LANES;
        // `sums[t][k]`: group `t` of the tile, order `k + 1`.
        let mut sums = [[_mm256_setzero_ps(); ORDER]; TILE];
        for (t, group) in sums.iter_mut().enumerate() {
            for (k, slot) in group.iter_mut().enumerate() {
                // SAFETY: `k · DIM + at + t · 8 + 8 <= ORDER · DIM`, which is what
                // `src` holds (asserted above); the load is unaligned.
                *slot = unsafe { _mm256_loadu_ps(src.as_ptr().add(k * DIM + at + t * LANES)) };
            }
        }
        for (features, subtract) in [(removed, true), (added, false)] {
            for &feature in features {
                // SAFETY: the row is `DIM` floats from `feature · DIM`, inside
                // `embed` (asserted above); `at + TILE · 8 <= DIM`.
                let row = unsafe { embed.as_ptr().add(feature as usize * DIM + at) };
                for (t, group) in sums.iter_mut().enumerate() {
                    // SAFETY: as above; the load is unaligned.
                    let value = unsafe { _mm256_loadu_ps(row.add(t * LANES)) };
                    let mut power = value;
                    for (k, slot) in group.iter_mut().enumerate() {
                        *slot = if subtract {
                            _mm256_sub_ps(*slot, power)
                        } else {
                            _mm256_add_ps(*slot, power)
                        };
                        if k + 1 < ORDER {
                            power = _mm256_mul_ps(power, value);
                        }
                    }
                }
            }
        }
        for (t, group) in sums.iter().enumerate() {
            for (k, &slot) in group.iter().enumerate() {
                // SAFETY: as for the loads from `src`, on `dst`.
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(k * DIM + at + t * LANES), slot) };
            }
        }
    }
}

/// [`accumulate`], a group of eight channels at a time; see there. What the AVX2
/// form is held to.
#[allow(dead_code)]
fn accumulate_groups(
    src: &[f32],
    dst: &mut [f32],
    embed: &[f32],
    removed: &[FeatureIndex],
    added: &[FeatureIndex],
) {
    const LANES: usize = 8;
    const _: () = assert!(
        DIM.is_multiple_of(LANES),
        "channels come in whole groups of eight"
    );
    assert_eq!(src.len(), ORDER * DIM);
    assert_eq!(dst.len(), ORDER * DIM);
    let row = |feature: FeatureIndex, at: usize| -> [f32; LANES] {
        let base = feature as usize * DIM + at;
        embed[base..base + LANES]
            .try_into()
            .expect("a group of eight")
    };
    for at in (0..DIM).step_by(LANES) {
        let mut group = [[0.0f32; LANES]; ORDER];
        for (k, sum) in group.iter_mut().enumerate() {
            sum.copy_from_slice(&src[k * DIM + at..k * DIM + at + LANES]);
        }
        for (features, sign) in [(removed, -1.0f32), (added, 1.0f32)] {
            for &feature in features {
                let value = row(feature, at);
                let mut power = value;
                for sum in &mut group {
                    for lane in 0..LANES {
                        sum[lane] += sign * power[lane];
                    }
                    for lane in 0..LANES {
                        power[lane] *= value[lane];
                    }
                }
            }
        }
        for (k, sum) in group.iter().enumerate() {
            dst[k * DIM + at..k * DIM + at + LANES].copy_from_slice(sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One feature at a time over the whole row, with the order as the inner loop:
    /// the form the grouped pass replaced, kept to hold it to the same bits.
    fn one_at_a_time(sums: &mut [f32], embed: &[f32], feature: FeatureIndex, sign: f32) {
        let row = &embed[feature as usize * DIM..(feature as usize + 1) * DIM];
        for (channel, &value) in row.iter().enumerate() {
            let mut power = value;
            for k in 0..ORDER {
                sums[k * DIM + channel] += sign * power;
                power *= value;
            }
        }
    }

    #[cfg(feature = "sym_token")]
    #[test]
    fn the_position_of_a_token_is_where_iter_position_finds_it() {
        let mut state = 3u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as FeatureIndex % 2400
        };
        for len in 0..=48usize {
            for _ in 0..50 {
                let mut list: Vec<FeatureIndex> = Vec::new();
                while list.len() < len {
                    let t = next();
                    if !list.contains(&t) {
                        list.push(t);
                    }
                }
                for token in list.iter().copied().chain([next(), 0, 2399]) {
                    assert_eq!(
                        position_of(&list, token),
                        list.iter().position(|&p| p == token),
                        "len {len} token {token}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_batch_of_features_is_the_features_one_at_a_time_to_the_last_bit() {
        // A table of values of the size the embeddings have, spread either side of
        // zero; a feature is a row of it.
        let tokens = 64;
        let mut state = 11u64;
        let embed: Vec<f32> = (0..tokens * DIM)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 1.2
            })
            .collect();
        let mut pick = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as usize % tokens) as FeatureIndex
        };
        for round in 0..200 {
            let removed: Vec<FeatureIndex> = (0..round % 3).map(|_| pick()).collect();
            let added: Vec<FeatureIndex> = (0..round % 5).map(|_| pick()).collect();
            let start = vec![0.25f32; ORDER * DIM];
            let mut want = start.clone();
            // Whatever the destination held is overwritten, not added to.
            let mut got = vec![f32::NAN; ORDER * DIM];
            for &feature in &removed {
                one_at_a_time(&mut want, &embed, feature, -1.0);
            }
            for &feature in &added {
                one_at_a_time(&mut want, &embed, feature, 1.0);
            }
            accumulate(&start, &mut got, &embed, &removed, &added);
            let mut grouped = vec![f32::NAN; ORDER * DIM];
            accumulate_groups(&start, &mut grouped, &embed, &removed, &added);
            for (at, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "round {round} entry {at}");
                assert_eq!(
                    grouped[at].to_bits(),
                    w.to_bits(),
                    "grouped, round {round} entry {at}"
                );
            }
        }
    }
}
