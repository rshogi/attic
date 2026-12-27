//! Threat32's accumulator, kept incrementally along the search path.
//!
//! The reference rebuilds everything at every evaluation; [`super::eval`] still does,
//! and stays the oracle. This module reaches the same two `i16` sums by difference.
//! A state holds its sums and a [`Snapshot`] of the position they were built for (the
//! piece on every square and both hands), and nothing else: no row lists. A child is
//! derived from an ancestor (its parent, or one several plies up when the search
//! deferred the plies between) and its own position: the two snapshots name the squares
//! that changed, and [`super::dirty`] lists exactly the rows those squares bring in and
//! take out, which one pass of [`super::simd::update`] applies to a copy of the
//! ancestor's sums.
//!
//! The sums wrap, as the reference's do, and wrapping addition is associative and
//! commutative, so a derived sum is bit for bit a rebuilt one whatever the order of the
//! rows. 進行度の枠を整数差分で確定できない場合は、元の順序で再計算する。
//!
//! A perspective is rebuilt instead when its own king has moved (every transformer row
//! is keyed by that square, and the auxiliary rows by its mirror side), the parent is
//! not a valid state (fresh, or one the reference evaluates to zero), or too much
//! changed for the difference to be worth listing. The search passes a cache
//! ([`super::finny`]) that turns most such rebuilds into a difference from the last sum
//! built with the king on the same square.
//!
//! A rebuild lists every row, and the auxiliary list has no cap: a position can hold far
//! more attacks than Sirius's 128 (`k8/9/1+P+P+P+P+P+P2/.../1GGGG+R+R2/8K b 2B 1` has
//! 170), but every non-king piece reaches at most eight occupied squares (a dragon or
//! horse: four ray ends and four steps) and there are at most [`NON_KING`] of them, so
//! [`MAX_ATTACKS`] = 304 holds all.

use attic_state::Position;

use super::dirty::{Dirty, Fail, MAX_CHANGED, attacks_by_code};
use super::eval::{primary_index, score};
use super::finny::Finny;
use super::model::{AUX_ROWS, Model, SQ_NB, WIDTH};
use super::simd::{self, Delta};
use super::snapshot::{Snapshot, board_bona, king_bona, kings_of, own_king};

/// Non-king pieces the reference's piece list has room for (`PIECE_NUMBER_KING`).
pub(super) const NON_KING: usize = 38;
/// Transformer rows a perspective has: every non-king piece and the two kings.
pub(super) const MAX_PRIMARY: usize = NON_KING + 2;
/// Attacks a position can have: eight occupied squares reached by each non-king piece.
pub(super) const MAX_ATTACKS: usize = NON_KING * 8;

/// What a state's sums stand for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Status {
    /// Never filled: evaluate from the position.
    Empty,
    /// A position the reference evaluates to zero (a king missing, more than 38
    /// non-king pieces, an auxiliary row out of range).
    Invalid,
    /// The sums, snapshot and progress of the position it was built for.
    Valid,
}

/// The accumulator's contents. Boxed by [`super::Accumulator`]; about 4.2 KiB.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(super) struct State {
    /// Black's sum, then White's.
    pub(super) accs: [[i16; WIDTH]; 2],
    pub(super) status: Status,
    /// The [`Model::id`] the sums were built from.
    pub(super) model_id: u64,
    /// Each perspective's own king square: Black's, then White's (not inverted).
    pub(super) kings: [usize; 2],
    // 枠の選択にだけ使う。境界に近い場合は元の単精度和。
    pub(super) units: [i32; 2],
    pub(super) progress: f32,
    /// The position the sums were built for.
    pub(super) snapshot: Snapshot,
}

/// How a derive reached each perspective, for the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Stats {
    /// The perspective was rebuilt (through the cache when there is one).
    pub(super) rebuilt: [bool; 2],
    /// Transformer rows subtracted or added.
    pub(super) primary: [usize; 2],
    /// Auxiliary rows subtracted or added.
    pub(super) attacks: [usize; 2],
}

/// Every row of a position, both perspectives, in no particular order.
pub(super) struct Rows {
    pub(super) primary: [[u32; MAX_PRIMARY]; 2],
    pub(super) attacks: [[u32; MAX_ATTACKS]; 2],
    primaries: usize,
    attack_count: usize,
}

impl Rows {
    /// Lists every row of the position `snapshot` with the kings on `kings`. `None` where an auxiliary row is out of range. The snapshot
    /// must hold at most [`NON_KING`] non-king pieces.
    pub(super) fn of(model: &Model, snapshot: &Snapshot, kings: [usize; 2]) -> Option<Rows> {
        let mut rows = Rows {
            primary: [[0; MAX_PRIMARY]; 2],
            attacks: [[0; MAX_ATTACKS]; 2],
            primaries: 0,
            attack_count: 0,
        };
        let own = [own_king(kings, 0), own_king(kings, 1)];
        let mut n = 0;
        let mut push = |rows: &mut Rows, bona: [usize; 2]| {
            for p in 0..2 {
                rows.primary[p][n] = primary_index(own[p], bona[p]) as u32;
            }
            n += 1;
        };
        for sq in snapshot.non_king.squares() {
            let sq = usize::from(sq.index());
            let code = snapshot.codes[sq];
            push(
                &mut rows,
                [board_bona(code, sq, 0), board_bona(code, sq, 1)],
            );
        }
        for (c, hand) in snapshot.hands.iter().enumerate() {
            for &(kind, f, e) in &super::eval::HAND_INDEX {
                let (fb, fw) = if c == 0 { (f, e) } else { (e, f) };
                for i in 0..usize::from(hand.count(kind)) {
                    push(&mut rows, [usize::from(fb) + i, usize::from(fw) + i]);
                }
            }
        }
        for (c, &k) in kings.iter().enumerate() {
            push(&mut rows, [king_bona(c, k, 0), king_bona(c, k, 1)]);
        }
        rows.primaries = n;

        let black_shift = if kings[0] > 44 { 16 } else { 0 };
        let white_shift = if kings[1] < 36 { 16 } else { 0 };
        let (occupied, pieces) = (snapshot.occupied, snapshot.non_king);
        let mut a = 0;
        // Every king is skipped on both ends, as the reference skips each one.
        for origin in pieces.squares() {
            let s = usize::from(origin.index());
            let attacker_code = usize::from(snapshot.codes[s]);
            let class = model.attack_class[attacker_code] as usize;
            let rel_row = (class * SQ_NB + s) * SQ_NB;
            let reach = attacks_by_code(snapshot.codes[s], origin, occupied);
            for destination in (reach & pieces).squares() {
                let t = usize::from(destination.index());
                let relation = model.relations[rel_row + t];
                let base = (attacker_code * 32 + usize::from(snapshot.codes[t])) * 2;
                let b =
                    i64::from(model.bases[base]) + i64::from((relation >> black_shift) & 0xffff);
                let w = i64::from(model.bases[base + 1])
                    - i64::from((relation >> white_shift) & 0xffff);
                let range = 0..AUX_ROWS as i64;
                if !range.contains(&b) || !range.contains(&w) {
                    return None;
                }
                rows.attacks[0][a] = b as u32;
                rows.attacks[1][a] = w as u32;
                a += 1;
            }
        }
        rows.attack_count = a;
        Some(rows)
    }

    /// Perspective `p`'s transformer rows.
    #[inline]
    pub(super) fn primary(&self, p: usize) -> &[u32] {
        &self.primary[p][..self.primaries]
    }

    /// Perspective `p`'s auxiliary rows.
    #[inline]
    pub(super) fn attacks(&self, p: usize) -> &[u32] {
        &self.attacks[p][..self.attack_count]
    }

    /// Perspective `p`'s sum from the bias.
    pub(super) fn rebuild(&self, model: &Model, acc: &mut [i16; WIDTH], p: usize) {
        let bias: &[i16; WIDTH] = model.bias.as_slice().try_into().expect("the bias");
        let rows = Delta {
            add_primary: self.primary(p),
            add_aux: self.attacks(p),
            ..Delta::default()
        };
        unsafe { simd::update_unchecked(acc, bias, model, &rows) }; // sorted_rows in-bounds
    }
}

impl State {
    pub(super) const EMPTY: State = State {
        status: Status::Empty,
        model_id: 0,
        kings: [0; 2],
        units: [0; 2],
        progress: 0.0,
        accs: [[0; WIDTH]; 2],
        snapshot: Snapshot::EMPTY,
    };

    /// Reads `pos` into the snapshot and kings (not the sums, nor the progress).
    /// `false` where the reference evaluates to zero before it reads an attack: a king
    /// missing, or more than [`NON_KING`] non-king pieces.
    fn observe(&mut self, model: &Model, pos: &Position) -> bool {
        let Some(kings) = kings_of(pos) else {
            return false;
        };
        if self.snapshot.observe(pos) > NON_KING {
            return false;
        }
        self.kings = kings;
        self.model_id = model.id;
        true
    }

    #[cold]
    fn set_progress(&mut self, model: &Model, src: Option<(&Self, attic_state::Bitboard)>) {
        if !model.units.is_empty() {
            let old = src.and_then(|(s, ch)| {
                let k = [s.kings[0] == self.kings[0], s.kings[1] == self.kings[1]];
                (k[0] || k[1]).then_some((&s.snapshot, s.units, ch, k))
            });
            self.units = self.snapshot.units(model, self.kings, old);
            self.progress = self
                .snapshot
                .progress_from_units(model, self.kings, self.units);
            return;
        }
        self.progress = self.snapshot.progress(model, self.kings);
    }

    /// Builds everything for `pos` from scratch.
    pub(super) fn refresh(&mut self, model: &Model, pos: &Position) {
        self.status = Status::Invalid;
        if !self.observe(model, pos) {
            return;
        }
        let Some(rows) = Rows::of(model, &self.snapshot, self.kings) else {
            return;
        };
        self.set_progress(model, None);
        for p in 0..2 {
            rows.rebuild(model, &mut self.accs[p], p);
        }
        self.status = Status::Valid;
    }

    /// Writes `post_pos`'s state into `dst`, by difference from `src` where it can.
    /// `src` is not touched.
    pub(super) fn derive(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
    ) -> Stats {
        State::derive_with(src, dst, model, post_pos, None)
    }

    /// [`Self::derive`], a perspective whose own king moved (or whose parent is not
    /// valid) going through `cache` when there is one instead of being rebuilt from
    /// the bias. The sums come out the same either way.
    ///
    /// Whether `post_pos` is valid (every auxiliary row in range) is settled first.
    /// When `src` is valid and neither king changed the half of the board that picks
    /// its perspective's relation bits, every attack `post_pos` shares with `src`
    /// names the rows it named there, which were in range, so checking the attacks the
    /// difference adds settles it. Otherwise every attack is listed and checked.
    pub(super) fn derive_with(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
        mut cache: Option<&mut Finny>,
    ) -> Stats {
        let mut stats = Stats::default();
        dst.status = Status::Invalid;
        if !dst.observe(model, post_pos) {
            return stats;
        }
        let board = post_pos.board();
        let usable = src.status == Status::Valid && src.model_id == model.id;
        let mut keep = [0, 1].map(|p| usable && src.kings[p] == dst.kings[p]);
        let mut checked = false;
        if usable && shifts(src.kings) == shifts(dst.kings) {
            let mut dirty = Dirty::new();
            match dirty.between(
                model,
                board,
                &src.snapshot,
                &dst.snapshot,
                src.kings,
                dst.kings,
                keep,
                MAX_CHANGED,
            ) {
                Ok(changed) => {
                    // Side 0 aux rows were prefetched during `between`; prefetch
                    // side 0 primary rows now, then stagger side 1 right before update(0).
                    if keep[0] {
                        simd::prefetch_primary(model, &dirty.delta(0));
                    }
                    if keep[0] && keep[1] && !model.units.is_empty() {
                        dst.units = dst.snapshot.units_both_keep(
                            model,
                            dst.kings,
                            &src.snapshot,
                            src.units,
                            changed,
                        );
                        dst.progress = dst
                            .snapshot
                            .progress_from_units(model, dst.kings, dst.units);
                    } else {
                        dst.set_progress(model, Some((src, changed)));
                    }
                    if keep[1] {
                        simd::prefetch(model, &dirty.delta(1));
                    }
                    for p in (0..2).filter(|&p| keep[p]) {
                        let delta = dirty.delta(p);
                        unsafe {
                            simd::update_unchecked(&mut dst.accs[p], &src.accs[p], model, &delta)
                        };
                        (stats.primary[p], stats.attacks[p]) = dirty.counts(p);
                    }
                    checked = true;
                }
                Err(Fail::Invalid) => return stats,
                Err(Fail::Overflow) => keep = [false; 2],
            }
        } else {
            keep = [false; 2];
        }

        let mut rows = None;
        if !checked {
            match Rows::of(model, &dst.snapshot, dst.kings) {
                Some(all) => rows = Some(all),
                None => return stats,
            }
            dst.set_progress(model, None);
        }
        for p in (0..2).filter(|&p| !keep[p]) {
            stats.rebuilt[p] = true;
            if let Some(cache) = cache.as_deref_mut()
                && cache.reach(model, board, dst, p)
            {
                cache.store(dst, p);
                continue;
            }
            let all = rows.get_or_insert_with(|| {
                Rows::of(model, &dst.snapshot, dst.kings).expect("a valid position's rows")
            });
            all.rebuild(model, &mut dst.accs[p], p);
            if let Some(cache) = cache.as_deref_mut() {
                cache.store(dst, p);
            }
        }
        dst.status = Status::Valid;
        stats
    }

    /// The evaluation of `pos`, which must be the position this state was built for
    /// (or that position with the turn passed: the sums do not depend on the side to
    /// move, which is read from `pos`).
    pub(super) fn evaluate(&self, model: &Model, pos: &Position) -> i32 {
        match self.status {
            Status::Valid if self.model_id == model.id => {
                score(model, &self.accs, self.progress, pos.side_to_move()).1
            }
            Status::Invalid => 0,
            Status::Valid | Status::Empty => super::eval::evaluate_position(model, pos),
        }
    }
}

/// Which half of each relation the auxiliary rows read, by king squares: Black's
/// king on files 6 to 9, White's on files 1 to 4.
#[inline]
fn shifts(kings: [usize; 2]) -> [bool; 2] {
    [kings[0] > 44, kings[1] < 36]
}

/// Every row of `pos`, each perspective's sorted, or `None` where the reference
/// evaluates to zero: what the sums of a state built for `pos` are made of.
#[cfg(test)]
pub(super) fn sorted_rows(model: &Model, pos: &Position) -> Option<[(Vec<u32>, Vec<u32>); 2]> {
    let kings = kings_of(pos)?;
    let mut snapshot = Snapshot::EMPTY;
    if snapshot.observe(pos) > NON_KING {
        return None;
    }
    let rows = Rows::of(model, &snapshot, kings)?;
    Some([0, 1].map(|p| {
        let (mut primary, mut attacks) = (rows.primary(p).to_vec(), rows.attacks(p).to_vec());
        primary.sort_unstable();
        attacks.sort_unstable();
        (primary, attacks)
    }))
}
