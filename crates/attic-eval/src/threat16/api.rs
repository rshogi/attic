//! Search-facing accumulator, cache, and no-op move delta types for the merged-threat
//! 1024x16x64 evaluator.
//!
//! Uses the same deferred position-diff accumulator interface as `threat32` and `HalfKPE9`:
//! `do_move` records only the nearest materialized ancestor, and `derive_into_cached` computes
//! the accumulator on demand when a node evaluates.

use attic_state::{Color, Move, Position};

use super::Threat16Network;
use super::finny::Finny;
use super::incremental::{State, Status};
use super::snapshot::kings_of;

#[derive(Debug)]
pub struct Accumulator {
    state: Box<State>,
}

impl Clone for Accumulator {
    fn clone(&self) -> Self {
        if self.state.status == Status::Empty {
            Self::new()
        } else {
            Self {
                state: self.state.clone(),
            }
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl Accumulator {
    pub fn new() -> Self {
        let mut uninit = Box::<State>::new_uninit();
        let ptr = uninit.as_mut_ptr();
        // SAFETY: Every reader checks `status == Status::Valid` before touching `accs`, `kings`,
        // `progress`, or `snapshot`; `refresh` and `derive_with` fully initialize them before
        // setting `Status::Valid`.
        let state = unsafe {
            std::ptr::addr_of_mut!((*ptr).status).write(Status::Empty);
            std::ptr::addr_of_mut!((*ptr).model_id).write(0);
            uninit.assume_init()
        };
        Self { state }
    }

    pub(super) fn state(&self) -> &State {
        &self.state
    }

    pub fn refresh(&mut self, net: &Threat16Network, pos: &Position) {
        self.state.refresh(&net.model, pos);
    }

    pub fn update_after_move(&self, net: &Threat16Network, pos: &mut Position, mv: Move) -> Self {
        let undo = pos.do_move(mv);
        let mut next = Accumulator::new();
        State::derive_with(&self.state, &mut next.state, &net.model, pos, None);
        pos.undo_move(mv, undo);
        next
    }

    /// Derives `dst` for `post_pos` from `src`, also checking any residual same-ply state in
    /// `dst` and the 16-way king-pair directory + per-side cache inside `cache`.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &Threat16Network,
        post_pos: &Position,
        _delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        let mut source = src.state.as_ref();
        let mut pre_diff: Option<(attic_state::Bitboard, u32)> = None;
        if dst.state.status == Status::Valid
            && dst.state.model_id == net.model.id
            && let Some(kings) = kings_of(post_pos)
            && dst.state.kings == kings
        {
            let cur_codes = post_pos.board().threat_codes();
            let (src_diff, d) = if src.state.status == Status::Valid
                && src.state.model_id == net.model.id
                && src.state.kings == kings
            {
                let diff = source.snapshot.changed_codes(cur_codes);
                let pop = diff.popcount();
                (Some((diff, pop)), pop)
            } else {
                (None, 7)
            };
            pre_diff = src_diff;
            if d > 2 {
                let dst_diff = dst.state.snapshot.changed_codes(cur_codes);
                let dst_d = dst_diff.popcount();
                if dst_d < d.min(7) {
                    if dst_d == 0
                        && dst.state.snapshot.hands
                            == [*post_pos.hand(Color::Black), *post_pos.hand(Color::White)]
                    {
                        if let Some(ek_b) =
                            super::pieces::entering_bucket(kings, post_pos.side_to_move())
                        {
                            dst.state.progress.bucket = ek_b;
                            dst.state.progress.units = 0;
                        }
                        return;
                    }
                    let old = cache.1.get_or_insert_with(|| Box::new(State::EMPTY));
                    std::mem::swap(old, &mut dst.state);
                    source = old;
                    pre_diff = Some((dst_diff, dst_d));
                }
            }
        }
        State::derive_with_diff(
            source,
            &mut dst.state,
            &net.model,
            post_pos,
            Some(&mut cache.0),
            pre_diff,
        );
    }

    /// Whether this child accumulator can be used to restore an unevaluated parent at `pos`.
    pub fn can_restore(&self, pos: &Position, net: &Threat16Network) -> bool {
        self.state.model_id == net.model.id
            && self.state.status == Status::Valid
            && Some(self.state.kings) == kings_of(pos)
    }

    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &Threat16Network,
        _delta: &MoveDelta,
    ) {
        unreachable!("threat16 never queues a lazy accumulator delta");
    }
}

#[derive(Clone, Default)]
pub struct FinnyCache(Finny, Option<Box<State>>);

impl std::fmt::Debug for FinnyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FinnyCache").finish_non_exhaustive()
    }
}

impl FinnyCache {
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PerspectiveDelta;

impl PerspectiveDelta {
    pub fn removed(&self) -> &[u32] {
        &[]
    }

    pub fn added(&self) -> &[u32] {
        &[]
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MoveDelta;

impl MoveDelta {
    pub const EMPTY: Self = Self;

    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        false
    }

    #[inline]
    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }

    #[inline]
    pub fn from_move(_pos: &Position, _mv: Move) -> Self {
        Self
    }
}
