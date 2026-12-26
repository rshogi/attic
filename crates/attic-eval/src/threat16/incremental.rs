//! Incremental accumulator state, full rebuild oracle, and position-to-position derivation.

use attic_state::{Bitboard, Position};

use crate::scale::fv_scale;

use super::SCORE_LIMIT;
use super::finny::Finny;
use super::model::{AlignedRow, Model};
use super::pieces::{PieceChanges, ProgressState, changed_pieces, entering_bucket, piece_features};
use super::simd;
use super::snapshot::{Snapshot, kings_of};
use super::threat::{ThreatChanges, ThreatScratch, changed_threats, threat_features};

/// Maximum changed squares for which a differential update is preferred over a full rebuild.
const MAX_DIFF_CHANGED: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Empty,
    Invalid,
    Valid,
}

/// Per-ply accumulator state: both perspectives' `i16[1024]` sums, snapshot, and progress.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct State {
    pub accs: [AlignedRow; 2],
    pub status: Status,
    pub model_id: u64,
    pub kings: [usize; 2],
    pub progress: ProgressState,
    pub snapshot: Snapshot,
}

impl State {
    pub const EMPTY: Self = Self {
        accs: [AlignedRow::ZERO, AlignedRow::ZERO],
        status: Status::Empty,
        model_id: 0,
        kings: [0; 2],
        progress: ProgressState {
            units: 0,
            bucket: 0,
        },
        snapshot: Snapshot::EMPTY,
    };

    /// Full scratch rebuild of both perspectives and progress/bucket from `pos`.
    pub fn refresh(&mut self, model: &Model, pos: &Position) {
        self.status = Status::Invalid;
        let Some(kings) = kings_of(pos) else {
            return;
        };
        self.snapshot.record(pos, false);
        self.kings = kings;
        self.model_id = model.id;

        let pf = piece_features(pos, &self.snapshot, kings, model);
        self.snapshot.ek_state = pf.ek_state;
        self.progress = pf.progress;

        let mut threats = ThreatScratch::new();
        threat_features(&self.snapshot, kings, &mut threats);

        for side in 0..2 {
            simd::apply_rows(
                model,
                &model.bias,
                &mut self.accs[side],
                &pf.rows[side][..pf.counts[side]],
                &[],
                threats.slice(side),
                &[],
            );
        }
        self.status = Status::Valid;
    }

    /// Derives `dst` for `post_pos` from `src` (or `cache`'s 16-way directory / per-side cache),
    /// falling back to partial single-side recovery or a full rebuild when needed.
    pub fn derive_with(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
        cache: Option<&mut Finny>,
    ) {
        Self::derive_with_diff(src, dst, model, post_pos, cache, None);
    }

    pub(super) fn derive_with_diff(
        src: &State,
        dst: &mut State,
        model: &Model,
        post_pos: &Position,
        mut cache: Option<&mut Finny>,
        pre_diff: Option<(Bitboard, u32)>,
    ) {
        dst.status = Status::Invalid;
        let Some(kings) = kings_of(post_pos) else {
            return;
        };
        let cur_codes = post_pos.board().threat_codes();
        dst.kings = kings;
        dst.model_id = model.id;

        // 1. Evaluate parent candidate `src` directly against `cur_codes` (no snapshot copy yet).
        let mut best_dist = MAX_DIFF_CHANGED + 1;
        let mut best_changed = Bitboard::EMPTY;
        let src_same_kings = pre_diff.is_some()
            || (src.status == Status::Valid && src.model_id == model.id && src.kings == kings);
        if let Some((diff, d)) = pre_diff {
            if d < best_dist {
                best_dist = d;
                best_changed = diff;
            }
        } else if src_same_kings {
            let diff = src.snapshot.changed_codes(cur_codes);
            let d = diff.popcount();
            if d < best_dist {
                best_dist = d;
                best_changed = diff;
            }
        }

        // 2. If parent is absent or >2 squares away, consult the 16-way king-pair directory
        //    without cloning `State`.
        let mut saved_idx: Option<usize> = None;
        if best_dist > 2
            && let Some(c) = cache.as_deref_mut()
            && let Some(idx) = c.nearest_saved_idx(model.id, post_pos, kings)
        {
            let diff = c.saved_at(idx).snapshot.changed_codes(cur_codes);
            let d = diff.popcount();
            if d < best_dist {
                best_dist = d;
                best_changed = diff;
                saved_idx = Some(idx);
            }
        }

        dst.snapshot.record(post_pos, false);

        if saved_idx.is_some() || (src_same_kings && best_dist <= MAX_DIFF_CHANGED) {
            let base: &State = if let Some(idx) = saved_idx {
                cache.as_deref().unwrap().saved_at(idx)
            } else {
                src
            };

            // Exact board + hand hit (e.g., null move or transposition).
            if best_changed.is_empty() && base.snapshot.hands == dst.snapshot.hands {
                dst.accs = base.accs;
                dst.snapshot.ek_state = base.snapshot.ek_state;
                dst.progress = base.progress;
                if let Some(ek_b) = entering_bucket(kings, post_pos.side_to_move()) {
                    dst.progress.bucket = ek_b;
                    dst.progress.units = 0;
                }
                dst.status = Status::Valid;
                return;
            }

            let mut pieces = [PieceChanges::uninit(), PieceChanges::uninit()];
            let mut threats = [ThreatChanges::new(), ThreatChanges::new()];
            let mut progress = base.progress;
            let ek = changed_pieces::<false>(
                post_pos,
                &base.snapshot,
                &dst.snapshot,
                kings,
                best_changed,
                model,
                &mut pieces,
                &mut progress,
            );
            for p in &pieces {
                simd::prefetch_narrow(model, p.added_slice());
                simd::prefetch_narrow(model, p.removed_slice());
            }
            changed_threats(
                post_pos,
                &base.snapshot,
                dst.snapshot.occupied,
                dst.snapshot.non_king,
                &dst.snapshot.codes,
                kings,
                best_changed,
                &mut threats,
            );
            for t in &threats {
                simd::prefetch_threats(model, t.added_slice());
                simd::prefetch_threats(model, t.removed_slice());
            }
            for side in 0..2 {
                simd::apply_rows(
                    model,
                    &base.accs[side],
                    &mut dst.accs[side],
                    pieces[side].added_slice(),
                    pieces[side].removed_slice(),
                    threats[side].added_slice(),
                    threats[side].removed_slice(),
                );
            }
            dst.snapshot.ek_state = ek;
            dst.progress = progress;
            dst.status = Status::Valid;
            if saved_idx.is_some()
                && let Some(c) = cache.as_deref_mut()
            {
                c.store_saved(model.id, post_pos, dst);
            }
            return;
        }

        // 3. No close both-kings ancestor: rebuild per side using partial single-king recovery
        //    (from `src` or `cache.last[side][king]`) whenever available, else full scratch.
        let pf = piece_features(post_pos, &dst.snapshot, kings, model);
        dst.snapshot.ek_state = pf.ek_state;
        dst.progress = pf.progress;

        let mut full_threats: Option<ThreatScratch> = None;

        for side in 0..2 {
            let mut best_side_dist = MAX_DIFF_CHANGED + 1;
            let mut best_side_changed = Bitboard::EMPTY;
            let mut from_src = false;
            let mut from_last = false;

            if src.status == Status::Valid
                && src.model_id == model.id
                && src.kings[side] == kings[side]
            {
                let diff = src.snapshot.changed(&dst.snapshot);
                let d = diff.popcount();
                if d < best_side_dist {
                    best_side_dist = d;
                    best_side_changed = diff;
                    from_src = true;
                }
            }

            if best_side_dist > 2
                && let Some(c) = cache.as_deref_mut()
                && let Some(e) = c.last_side(model.id, side, kings[side])
            {
                let diff = e.snapshot.changed(&dst.snapshot);
                let d = diff.popcount();
                if d < best_side_dist {
                    best_side_changed = diff;
                    from_src = false;
                    from_last = true;
                }
            }

            if from_src || from_last {
                let (base_acc, base_snap) = if from_src {
                    (&src.accs[side], &src.snapshot)
                } else {
                    let e = cache
                        .as_deref_mut()
                        .unwrap()
                        .last_side(model.id, side, kings[side])
                        .unwrap();
                    (&e.acc, &e.snapshot)
                };
                let mut pieces = [PieceChanges::uninit(), PieceChanges::uninit()];
                let mut threats = [ThreatChanges::new(), ThreatChanges::new()];
                let mut unused = ProgressState::default();
                changed_pieces::<true>(
                    post_pos,
                    base_snap,
                    &dst.snapshot,
                    kings,
                    best_side_changed,
                    model,
                    &mut pieces,
                    &mut unused,
                );
                changed_threats(
                    post_pos,
                    base_snap,
                    dst.snapshot.occupied,
                    dst.snapshot.non_king,
                    &dst.snapshot.codes,
                    kings,
                    best_side_changed,
                    &mut threats,
                );
                simd::apply_rows(
                    model,
                    base_acc,
                    &mut dst.accs[side],
                    pieces[side].added_slice(),
                    pieces[side].removed_slice(),
                    threats[side].added_slice(),
                    threats[side].removed_slice(),
                );
                continue;
            }

            let t_rows = full_threats.get_or_insert_with(|| {
                let mut buf = ThreatScratch::new();
                threat_features(&dst.snapshot, kings, &mut buf);
                buf
            });
            simd::apply_rows(
                model,
                &model.bias,
                &mut dst.accs[side],
                &pf.rows[side][..pf.counts[side]],
                &[],
                t_rows.slice(side),
                &[],
            );
        }

        dst.status = Status::Valid;
        if let Some(c) = cache {
            c.store_saved(model.id, post_pos, dst);
            c.store_side(model.id, dst, 0);
            c.store_side(model.id, dst, 1);
        }
    }

    /// Evaluates `pos` through this materialized accumulator state.
    #[inline]
    pub fn evaluate(&self, model: &Model, pos: &Position) -> i32 {
        match self.status {
            Status::Valid if self.model_id == model.id => {
                let bucket =
                    entering_bucket(self.kings, pos.side_to_move()).unwrap_or(self.progress.bucket);
                let stm = pos.side_to_move().index();
                let raw = simd::forward(
                    model,
                    bucket,
                    &self.accs[stm],
                    &self.accs[1 - stm],
                    fv_scale(),
                );
                raw.clamp(-SCORE_LIMIT, SCORE_LIMIT)
            }
            Status::Invalid => 0,
            Status::Valid | Status::Empty => evaluate_position(model, pos),
        }
    }
}

/// Full scratch evaluation oracle (exact scalar reference forward when called via `evaluate_scalar`).
pub fn evaluate_position(model: &Model, pos: &Position) -> i32 {
    let mut st = State::EMPTY;
    st.refresh(model, pos);
    st.evaluate(model, pos)
}

/// Full scratch evaluation using the pure scalar forward pass (oracle for SIMD parity tests).
pub fn evaluate_position_scalar(model: &Model, pos: &Position) -> i32 {
    let mut st = State::EMPTY;
    st.refresh(model, pos);
    if st.status != Status::Valid {
        return 0;
    }
    let bucket = entering_bucket(st.kings, pos.side_to_move()).unwrap_or(st.progress.bucket);
    let stm = pos.side_to_move().index();
    let raw = simd::scalar::reference_forward(
        &model.heads[bucket],
        &st.accs[stm],
        &st.accs[1 - stm],
        fv_scale(),
    );
    raw.clamp(-SCORE_LIMIT, SCORE_LIMIT)
}

/// Bucket index chosen for `pos`, or `None` if a king is missing.
pub fn bucket_of(model: &Model, pos: &Position) -> Option<usize> {
    let kings = kings_of(pos)?;
    if let Some(ek) = entering_bucket(kings, pos.side_to_move()) {
        return Some(ek);
    }
    let mut snap = Snapshot::EMPTY;
    snap.record(pos, false);
    let pf = piece_features(pos, &snap, kings, model);
    Some(pf.progress.bucket)
}
