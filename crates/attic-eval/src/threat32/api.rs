//! What the search carries down the tree: Threat32's accumulator, derived by difference
//! from an ancestor's (see [`super::incremental`]).
//!
//! There is no queued delta. [`MoveDelta`] carries nothing and is never "both
//! incremental": the derive reads the position, not the move. The search instead
//! defers the whole derive: a `do_move` only remembers the nearest ancestor whose
//! accumulator is materialized, and a node that reaches its evaluation builds its own
//! with [`Accumulator::derive_into_cached`] from that ancestor's and the live position,
//! however many plies up the ancestor is. Nodes cut before they evaluate never derive.
//! The sums are bit for bit a rebuild's whichever ancestor they come from. A null move
//! touches no accumulator: the sums do not depend on the side to move, which the
//! evaluation reads from the live position.

use attic_state::{Color, Move, Position};

use super::Threat32Network;
use super::finny::Finny;
use super::incremental::{State, Status};
use super::snapshot::{Snapshot, kings_of};

/// The per-ply accumulator: both perspectives' sums with a snapshot of the position
/// they stand for. Boxed (about 4.2 KiB), so building or returning one puts little on
/// the stack.
#[derive(Debug, Clone)]
pub struct Accumulator {
    state: Box<State>,
}

impl Default for Accumulator {
    fn default() -> Self {
        Accumulator::new()
    }
}

impl Accumulator {
    /// An accumulator that stands for no position yet; evaluating through it reads the
    /// position from scratch.
    pub fn new() -> Self {
        let mut uninit = Box::<State>::new_uninit();
        let p = uninit.as_mut_ptr();
        // SAFETY: `accs` (`[[i16; WIDTH]; 2]`) has all bit patterns valid and is never
        // read while `status == Status::Empty`; every other field is written below.
        let state = unsafe {
            std::ptr::addr_of_mut!((*p).status).write(Status::Empty);
            std::ptr::addr_of_mut!((*p).model_id).write(0);
            std::ptr::addr_of_mut!((*p).kings).write([0; 2]);
            std::ptr::addr_of_mut!((*p).units).write([0; 2]);
            std::ptr::addr_of_mut!((*p).progress).write(0.0);
            std::ptr::addr_of_mut!((*p).snapshot).write(Snapshot::EMPTY);
            uninit.assume_init()
        };
        Accumulator { state }
    }

    pub(super) fn state(&self) -> &State {
        &self.state
    }

    /// Rebuilds both perspectives from `pos`.
    pub fn refresh(&mut self, net: &Threat32Network, pos: &Position) {
        self.state.refresh(&net.model, pos);
    }

    /// The accumulator after `mv`, derived from `self` (the accumulator of `pos`).
    /// `pos` is moved and moved back, and comes back unchanged; `self` is not touched.
    pub fn update_after_move(&self, net: &Threat32Network, pos: &mut Position, mv: Move) -> Self {
        let undo = pos.do_move(mv);
        let mut next = Accumulator::new();
        State::derive(&self.state, &mut next.state, &net.model, pos);
        pos.undo_move(mv, undo);
        next
    }

    /// Writes the accumulator of `post_pos` into `dst`, by difference from `src` (the
    /// parent's, or any ancestor's: the derive reads the difference of the two
    /// positions, not a move). `src` is not touched. A perspective
    /// whose own king moved can use the cache.
    /// 同じ深さの保存盤が近ければ、そこからの差分を優先する。
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &Threat32Network,
        post_pos: &Position,
        _delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        // 同じ深さに残った盤面・16x16玉ペアDirectoryも候補にする。玉位置・モデルの再照合を必須とする。
        // 通常の親が近いときは追加の比較を避ける。
        let mut source = src.state.as_ref();
        let mut src_dist = u32::MAX;
        let mut pre_changed = attic_state::Bitboard::EMPTY;
        let mut has_changed = false;
        if let Some(kings) = kings_of(post_pos) {
            let cur_codes = post_pos.board().threat_codes();
            let src_same = src.state.status == Status::Valid
                && src.state.model_id == net.model.id
                && src.state.kings == kings;
            let mut best_d = if src_same {
                let c = source.snapshot.changed_codes(cur_codes);
                pre_changed = c;
                has_changed = true;
                let d = c.popcount();
                src_dist = d;
                d
            } else {
                u32::MAX
            };
            if best_d > 2 {
                if dst.state.status == Status::Valid
                    && dst.state.model_id == net.model.id
                    && dst.state.kings == kings
                {
                    let dst_c = dst.state.snapshot.changed_codes(cur_codes);
                    let dst_d = dst_c.popcount();
                    if dst_d < best_d.min(11) {
                        if dst_d == 0
                            && dst.state.snapshot.hands
                                == [*post_pos.hand(Color::Black), *post_pos.hand(Color::White)]
                        {
                            return;
                        }
                        // 4KiBの合計をコピーせず、所有する箱を交換する。
                        let old = cache.1.get_or_insert_with(|| Box::new(State::EMPTY));
                        std::mem::swap(old, &mut dst.state);
                        source = old;
                        pre_changed = dst_c;
                        has_changed = true;
                        best_d = dst_d;
                    }
                }
                if best_d > 2
                    && let Some(idx) = cache.0.nearest_saved_idx(net.model.id, post_pos, kings)
                {
                    let saved = cache.0.saved_at(idx);
                    let dir_c = saved.snapshot.changed_codes(cur_codes);
                    let dir_d = dir_c.popcount();
                    if dir_d < best_d.min(11) {
                        if dir_d == 0
                            && saved.snapshot.hands
                                == [*post_pos.hand(Color::Black), *post_pos.hand(Color::White)]
                        {
                            *dst.state = saved.clone();
                            return;
                        }
                        let _ = State::derive_with(
                            saved,
                            &mut dst.state,
                            &net.model,
                            post_pos,
                            None,
                            Some(&dir_c),
                        );
                        if dst.state.status == Status::Valid {
                            cache.0.store_saved(net.model.id, post_pos, &dst.state);
                        }
                        return;
                    }
                }
            }
        }
        let stats = State::derive_with(
            source,
            &mut dst.state,
            &net.model,
            post_pos,
            Some(&mut cache.0),
            has_changed.then_some(&pre_changed),
        );
        if dst.state.status == Status::Valid
            && (stats.rebuilt[0] || stats.rebuilt[1] || src_dist > 4)
        {
            cache.0.store_saved(net.model.id, post_pos, &dst.state);
        }
    }

    /// 親の玉位置と一致する子の累積値だけ逆更新に使う。
    pub fn can_restore(&self, pos: &Position, net: &Threat32Network) -> bool {
        self.state.model_id == net.model.id
            && self.state.status == Status::Valid
            && Some(self.state.kings) == kings_of(pos)
    }

    /// The queued-delta derive. Never reached: [`MoveDelta::is_both_incremental`] is
    /// always `false`, so the search derives through [`Self::derive_into_cached`].
    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &Threat32Network,
        _delta: &MoveDelta,
    ) {
        unreachable!("Threat32 never queues a lazy accumulator delta");
    }
}

/// The search worker's cache of rebuilt perspectives, one per (perspective, own king
/// square): a perspective whose own king moved is reached from the cached one by
/// difference instead of being rebuilt from the bias (see [`super::finny`]). Empty
/// until the first such derive, then about 350 KiB.
#[derive(Clone, Default)]
pub struct FinnyCache(Finny, Option<Box<State>>);

impl std::fmt::Debug for FinnyCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FinnyCache").finish_non_exhaustive()
    }
}

impl FinnyCache {
    pub fn new() -> Self {
        FinnyCache::default()
    }
}

/// The add/sub feature delta a move induces. The derive reads the post-move position
/// instead, so it carries none.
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

/// As [`PerspectiveDelta`], for both sides at once.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoveDelta;

impl MoveDelta {
    /// Empty sentinel delta.
    pub const EMPTY: MoveDelta = MoveDelta;

    /// Always `false`: no delta is queued; the derive reads the position.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        false
    }

    /// Always `None`: the derive reads the difference of two positions.
    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }

    /// Reads neither the position nor the move.
    pub fn from_move(_pos: &Position, _mv: Move) -> MoveDelta {
        MoveDelta
    }
}
