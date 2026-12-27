//! The search's lazily maintained accumulator stack: queueing a move's delta on
//! the way down, and materializing a node's accumulator only when it evaluates.

use super::*;

impl QSearch<'_> {
    /// The current node's live accumulator.
    #[inline]
    pub(super) fn acc(&self) -> &Accumulator {
        &self.acc_stack[self.acc_depth]
    }

    /// Materialize any pending lazy accumulator deltas (or deferred per-perspective
    /// Finny king-move refreshes) up to `self.acc_depth`. Under the threat shape the slot
    /// then still carries an ancestor's threat rows, or none, and is brought to those of
    /// `pos`, the live position (or it with the turn passed). A node cut off before its
    /// evaluation therefore scans no attacks.
    #[cfg(not(any(feature = "lazy_diff_acc", feature = "p2nnue", feature = "aonly")))]
    #[inline]
    pub(super) fn ensure_accumulator(&mut self, pos: &Position) {
        #[cfg(not(feature = "sfnn_threat"))]
        let _ = pos;
        #[cfg(feature = "sym")]
        {
            let target = self.acc_depth;
            let mut d = usize::from(self.acc_nearest_valid[target][0]);
            if d == target {
                return;
            }
            let net = self.net;
            while d < target {
                let delta = &self.acc_deltas[d + 1];
                let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
                Accumulator::derive_incremental(&parent_slots[d], &mut child_slots[0], net, delta);
                d += 1;
                self.acc_nearest_valid[d] = [d as u16; Color::COUNT];
            }
        }
        #[cfg(not(any(feature = "hce", feature = "sym")))]
        {
            let target = self.acc_depth;
            let valid = self.acc_nearest_valid[target];
            #[cfg(not(feature = "sfnn_threat"))]
            if valid == [target as u16; Color::COUNT] {
                return;
            }
            let net = self.net;
            for color in [Color::Black, Color::White] {
                let i = color.index();
                let mut d = usize::from(valid[i]);
                while d < target {
                    let delta = &self.acc_deltas[d + 1];
                    let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
                    Accumulator::derive_incremental_perspective(
                        &parent_slots[d],
                        &mut child_slots[0],
                        net,
                        delta,
                        color,
                    );
                    d += 1;
                    self.acc_nearest_valid[d][i] = d as u16;
                }
            }
            #[cfg(feature = "sfnn_threat")]
            self.acc_stack[target].sync_threats(net, pos);
        }
    }

    /// Materialize the current node's accumulator, which `pos` (the live
    /// position, or it with the turn passed) stands for: derived straight from
    /// its nearest materialized ancestor (see [`Self::acc_nearest_valid`]),
    /// however many plies up that is.
    #[cfg(feature = "lazy_diff_acc")]
    #[inline]
    pub(super) fn ensure_accumulator(&mut self, pos: &Position) {
        let target = self.acc_depth;
        let src = usize::from(self.acc_nearest_valid[target]);
        if src < target {
            let (parent_slots, child_slots) = self.acc_stack.split_at_mut(target);
            Accumulator::derive_into_cached(
                &parent_slots[src],
                &mut child_slots[0],
                self.net,
                pos,
                &MoveDelta::EMPTY,
                &mut self.finny,
            );
            self.acc_nearest_valid[target] = target as u16;
        }
    }

    /// Materialize the accumulators the current node's evaluation reads. Every
    /// slot on the path carries its progress sum (see
    /// [`Self::push_accumulator`]); each accumulator is caught up from the
    /// nearest ancestor holding it, by the moves queued since, or rebuilt from
    /// the Finny table. `pos` is the live position (or it with the turn passed).
    #[cfg(feature = "p2nnue")]
    #[inline]
    pub(super) fn ensure_accumulator(&mut self, pos: &Position) {
        let d = self.acc_depth;
        Accumulator::materialize(
            &mut self.acc_stack[..=d],
            &self.acc_deltas[..=d],
            self.net,
            pos,
            &mut self.finny,
        );
    }

    /// Materialize the current node's accumulator. Each slot knows which of its
    /// parts it holds, so this replays the queued moves from the nearest slot
    /// that has them, or rescans `pos`, the live position (or it with the turn
    /// passed).
    #[cfg(feature = "aonly")]
    #[inline]
    pub(super) fn ensure_accumulator(&mut self, pos: &Position) {
        let d = self.acc_depth;
        #[cfg(test)]
        if self.force_refresh {
            self.acc_stack[d].refresh(self.net, pos);
            return;
        }
        Accumulator::materialize(
            &mut self.acc_stack[..=d],
            &self.acc_deltas[..=d],
            self.net,
            pos,
        );
    }

    /// Full-refresh the root accumulator into slot `0` and reset the do/undo
    /// depth. Every deeper node derives incrementally from here.
    #[inline]
    pub(super) fn seed_accumulator(&mut self, pos: &Position) {
        let net = self.net;
        self.reset_accumulator_depth();
        self.acc_stack[0].refresh(net, pos);
    }

    /// Return to the root slot `0`, which must hold the root's accumulator.
    #[inline]
    pub(super) fn reset_accumulator_depth(&mut self) {
        self.acc_depth = 0;
        #[cfg(not(any(feature = "lazy_diff_acc", feature = "p2nnue", feature = "aonly")))]
        {
            self.acc_nearest_valid[0] = [0; Color::COUNT];
        }
        #[cfg(feature = "lazy_diff_acc")]
        {
            self.acc_nearest_valid[0] = 0;
        }
    }

    /// Record or derive the child accumulator and advance the depth, mirroring
    /// a `do_move`. When both halves are incremental (non-king moves, ~94% of
    /// moves) the delta is queued lazily and only applied if [`Self::static_eval`] is
    /// actually reached (skipping HalfKA work on TT cutoffs, checks, etc.).
    /// A king move refreshes only the moving king's half, the other staying queued.
    /// threat32 and HalfKPE9 defer every child the same way (see
    /// [`Self::acc_nearest_valid`]).
    #[inline]
    pub(super) fn push_accumulator(&mut self, post_pos: &Position, delta: &MoveDelta) {
        // Child TT prefetch already fired before `do_move` in `prefetch_child`.

        // The child reads four correction slots in `correction_value`, after
        // its TT probe and evaluation. Their keys are known now, so the hints
        // go out here, with that much work to hide the miss behind.
        let us = post_pos.side_to_move();
        let shared = &self.histories.shared;
        shared.correction_prefetch(post_pos.pawn_key(), us);
        shared.correction_prefetch(post_pos.minor_piece_key(), us);
        shared.correction_prefetch(post_pos.non_pawn_key(Color::White), us);
        shared.correction_prefetch(post_pos.non_pawn_key(Color::Black), us);

        // threat32 and HalfKPE9 derive nothing here: the child inherits its parent's nearest
        // materialized ancestor and is derived from it only if it evaluates
        // (`ensure_accumulator`). Their derive reads the position, not the delta.
        #[cfg(feature = "lazy_diff_acc")]
        {
            let _ = delta;
            let next = self.acc_depth + 1;
            self.acc_nearest_valid[next] = self.acc_nearest_valid[self.acc_depth];
            self.acc_visits[next] = 0;
            self.acc_depth = next;
        }

        // p2nnue carries only the progress sum here, which follows the path and
        // cannot be recovered later; the accumulators wait for the node to
        // evaluate (`ensure_accumulator`).
        #[cfg(feature = "p2nnue")]
        {
            let d = self.acc_depth;
            let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
            Accumulator::push_lazy(
                &parent_slots[d],
                &mut child_slots[0],
                self.net,
                post_pos,
                delta,
            );
            self.acc_deltas[d + 1] = *delta;
            self.acc_depth = d + 1;
        }

        // aonly records the child's king squares and queues the move; the slot
        // is filled when the node evaluates (`ensure_accumulator`).
        #[cfg(feature = "aonly")]
        {
            let next = self.acc_depth + 1;
            Accumulator::push_lazy(&mut self.acc_stack[next], post_pos);
            self.acc_deltas[next] = *delta;
            self.acc_depth = next;
        }

        #[cfg(not(any(feature = "lazy_diff_acc", feature = "p2nnue", feature = "aonly")))]
        {
            #[cfg(not(any(feature = "hce", feature = "sym")))]
            {
                // The checking build queues nothing: every half is rebuilt.
                let rebuilds = |color| {
                    cfg!(all(
                        any(feature = "sfnn_threat", feature = "sfnn_txd"),
                        feature = "threat_force_refresh"
                    )) || delta.half(color).is_none()
                };
                let d = self.acc_depth;
                let next = d + 1;
                self.acc_deltas[next] = *delta;
                let parent_valid = self.acc_nearest_valid[d];
                let next_u16 = next as u16;
                let mut child_valid = parent_valid;
                if rebuilds(Color::Black) {
                    self.acc_stack[next].refresh_perspective_cached(
                        self.net,
                        post_pos,
                        Color::Black,
                        &mut self.finny,
                    );
                    child_valid[0] = next_u16;
                }
                if rebuilds(Color::White) {
                    self.acc_stack[next].refresh_perspective_cached(
                        self.net,
                        post_pos,
                        Color::White,
                        &mut self.finny,
                    );
                    child_valid[1] = next_u16;
                }
                self.acc_nearest_valid[next] = child_valid;
                self.acc_depth = next;
            }
            #[cfg(feature = "sym")]
            {
                let d = self.acc_depth;
                let next = d + 1;
                if delta.is_both_incremental() {
                    self.acc_deltas[next] = *delta;
                    self.acc_nearest_valid[next] = self.acc_nearest_valid[d];
                    self.acc_depth = next;
                } else {
                    self.ensure_accumulator(post_pos);
                    let net = self.net;
                    let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
                    Accumulator::derive_into_cached(
                        &parent_slots[d],
                        &mut child_slots[0],
                        net,
                        post_pos,
                        delta,
                        &mut self.finny,
                    );
                    self.acc_depth = next;
                    self.acc_nearest_valid[next] = [next as u16; Color::COUNT];
                }
            }
            #[cfg(feature = "hce")]
            {
                let net = self.net;
                let d = self.acc_depth;
                let (parent_slots, child_slots) = self.acc_stack.split_at_mut(d + 1);
                Accumulator::derive_into_cached(
                    &parent_slots[d],
                    &mut child_slots[0],
                    net,
                    post_pos,
                    delta,
                    &mut self.finny,
                );
                let next = d + 1;
                self.acc_depth = next;
                self.acc_nearest_valid[next] = [next as u16; Color::COUNT];
            }
        }
    }

    /// Restores an unevaluated parent only when the loop will continue to another sibling.
    #[inline]
    pub(super) fn restore_pending_if(&mut self, pos: &Position, needed: bool) {
        if needed {
            self.restore_pending(pos);
        }
    }

    // 巻き戻した親がまだ未評価なら、2番目の評価済みの子から逆算する。
    // 子や祖先を上書きせず、以降の兄弟に近い更新元を用意する。
    #[inline]
    pub(super) fn restore_pending(&mut self, _pos: &Position) {
        #[cfg(feature = "lazy_diff_acc")]
        {
            let d = self.acc_depth;
            if self.acc_nearest_valid[d] as usize == d
                && (self.acc_nearest_valid[d - 1] as usize) < d - 1
                && self.acc_stack[d].can_restore(_pos, self.net)
            {
                self.acc_visits[d - 1] += 1;
                if self.acc_visits[d - 1] == 2 {
                    let (parents, children) = self.acc_stack.split_at_mut(d);
                    Accumulator::derive_into_cached(
                        &children[0],
                        &mut parents[d - 1],
                        self.net,
                        _pos,
                        &MoveDelta::EMPTY,
                        &mut self.finny,
                    );
                    self.acc_nearest_valid[d - 1] = (d - 1) as u16;
                }
            }
        }
    }

    /// Prefetch the child TT entry and continuation-correction tables before `do_move`.
    #[inline(always)]
    pub(super) fn prefetch_child(
        &self,
        pos: &Position,
        mv: attic_state::Move,
        s: usize,
        moved: attic_state::Piece,
    ) {
        #[cfg(not(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"))]
        self.tt
            .prefetch(pos.key_after(mv), pos.side_to_move().flip().index() as u8);
        #[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
        {
            let next_shuffle = if mv.is_drop()
                || pos.board().get(mv.to_sq()).is_some()
                || (moved.kind == attic_state::PieceKind::Pawn
                    && (!moved.promoted || mv.is_promote()))
            {
                0
            } else {
                (pos.threat32_shuffle() + 1).min(attic_state::THREAT32_SHUFFLE_MAX)
            };
            let idx_key =
                pos.key_after(mv) ^ (attic_state::threat32_shuffle_salt(next_shuffle) as u64);
            self.tt
                .prefetch(idx_key, pos.side_to_move().flip().index() as u8);
        }
        self.prefetch_cont_corr(s, moved, mv.to_sq());
    }

    /// Pop the child accumulator, mirroring an `undo_move`.
    /// 未計算の親は必要に応じて巻き戻した局面から復元済み。
    #[inline]
    pub(super) fn pop_accumulator(&mut self) {
        self.acc_depth -= 1;
    }
}

#[cfg(all(test, feature = "sfnn_threat"))]
#[path = "accumulator_threat_tests.rs"]
mod threat_tests;

#[cfg(all(test, feature = "aonly"))]
#[path = "../aonly_incremental_tests.rs"]
mod aonly_tests;

#[cfg(all(test, feature = "nnue_halfkpe9"))]
#[path = "../halfkpe9_lazy_acc_tests.rs"]
mod halfkpe9_tests;

#[cfg(all(test, feature = "lazy_diff_acc"))]
#[path = "../lazy_diff_acc_tests.rs"]
mod lazy_diff_acc_tests;
