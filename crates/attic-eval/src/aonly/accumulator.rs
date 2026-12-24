//! The per-ply accumulator of the search, brought up to date only when a node evaluates.
//!
//! A move changes one or two atoms, whichever piece moves, so [`MoveDelta`] is the whole
//! difference between two plies. [`Accumulator::push_lazy`] only notes the king squares and
//! marks the sums stale; [`Accumulator::materialize`] replays the moves queued since the
//! nearest ancestor that has them. The plies between are filled in on the way, so the
//! siblings of the node start from its parent.
//!
//! The progress sum of a perspective is over a table row picked by that side's own king, so
//! it is replayed on its own: as far back as the king has stood still, and summed afresh
//! from the position when the king moved. Every edge on the way back is looked at. A king
//! that left and came back stands where the ancestor's stood, but the plies between were
//! summed for another square and are not on this one's chain.

use attic_state::{Color, Move, Position};

use super::network::{AOnlyNetwork, PERSPECTIVES, kings_of};
use super::schema::{AtomList, BaseFeatureDelta, move_delta, position_atoms};
use super::{BUCKETS, Column, KING_NONE};

/// Both perspectives' sums for one ply. The side to move is not part of it.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub struct Accumulator {
    ft: [Column; Color::COUNT],
    psqt: [[i32; BUCKETS]; Color::COUNT],
    progress: [i64; Color::COUNT],
    kings: [u8; Color::COUNT],
    /// Whether `ft` and `psqt` are those of the position.
    ft_ok: bool,
    /// Whether each side's `progress` is.
    progress_ok: [bool; Color::COUNT],
    /// `false` only for a position no game reaches (see [`position_atoms`]), which has no
    /// sums and evaluates to zero.
    valid: bool,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl Accumulator {
    /// An accumulator that stands for no position yet.
    pub fn new() -> Self {
        Self {
            ft: [Column::ZERO; Color::COUNT],
            psqt: [[0; BUCKETS]; Color::COUNT],
            progress: [0; Color::COUNT],
            kings: [KING_NONE; Color::COUNT],
            ft_ok: false,
            progress_ok: [false; Color::COUNT],
            valid: true,
        }
    }

    /// Rebuilds everything from `pos`.
    pub fn refresh(&mut self, net: &AOnlyNetwork, pos: &Position) {
        self.kings = kings_of(pos);
        self.ft_ok = true;
        self.progress_ok = [true; Color::COUNT];
        let atoms = position_atoms(pos);
        self.valid = atoms.is_ok();
        let Ok(atoms) = atoms else {
            return;
        };
        for (p, side) in PERSPECTIVES.into_iter().enumerate() {
            net.refresh_side(&atoms, side, &mut self.ft[p], &mut self.psqt[p]);
            self.progress[p] = net.progress_sum(&atoms, side, self.kings[p]);
        }
    }

    /// The accumulator after `mv`, from `self`, that of `pos`, with every sum filled in.
    /// `pos` is moved and moved back, and comes back unchanged; `self` is not touched.
    pub fn update_after_move(&self, net: &AOnlyNetwork, pos: &mut Position, mv: Move) -> Self {
        let delta = MoveDelta::from_move(pos, mv);
        let mut stack = [self.clone(), Self::new()];
        let undo = pos.do_move(mv);
        Self::push_lazy(&mut stack[1], pos);
        Self::materialize(&mut stack, &[MoveDelta::EMPTY, delta], net, pos);
        pos.undo_move(mv, undo);
        let [_, child] = stack;
        child
    }

    /// Makes `child` stand for `post_pos`, the position after a move, with every sum stale.
    #[inline]
    pub fn push_lazy(child: &mut Accumulator, post_pos: &Position) {
        child.kings = kings_of(post_pos);
        child.ft_ok = false;
        child.progress_ok = [false; Color::COUNT];
        child.valid = true;
    }

    /// Whether every sum is up to date, as an evaluation needs.
    #[inline]
    pub fn is_materialized(&self) -> bool {
        self.ft_ok && self.progress_ok == [true; Color::COUNT]
    }

    /// Fills in the sums of the last slot of `stack`, which stands for `pos` (or `pos` with
    /// the turn passed). `deltas[i]` is the move from `stack[i - 1]` to `stack[i]`
    /// (`deltas[0]` is unused).
    ///
    /// # Panics
    /// Panics if `stack` is empty or `deltas` is shorter.
    #[inline]
    pub fn materialize(
        stack: &mut [Accumulator],
        deltas: &[MoveDelta],
        net: &AOnlyNetwork,
        pos: &Position,
    ) {
        if !stack.last().expect("a slot to fill in").is_materialized() {
            materialize_slow(stack, &deltas[..stack.len()], net, pos);
        }
    }

    #[inline]
    pub(super) fn evaluate(&self, net: &AOnlyNetwork, side_to_move: Color) -> i32 {
        debug_assert!(self.is_materialized(), "evaluating a stale accumulator");
        if !self.valid {
            return 0;
        }
        let us = side_to_move.index();
        net.forward(
            [&self.ft[us], &self.ft[1 - us]],
            [&self.psqt[us], &self.psqt[1 - us]],
            self.progress[0] + self.progress[1],
        )
    }
}

fn materialize_slow(
    stack: &mut [Accumulator],
    deltas: &[MoveDelta],
    net: &AOnlyNetwork,
    pos: &Position,
) {
    let top = stack.len() - 1;
    debug_assert_eq!(stack[top].kings, kings_of(pos), "another position's slot");
    let Some(source) = source_of(stack, deltas, |acc| acc.ft_ok, |_, _| true) else {
        stack[top].refresh(net, pos);
        return;
    };
    for (ply, delta) in deltas.iter().enumerate().skip(source + 1) {
        let (parent, child) = edge(stack, ply);
        for (p, side) in PERSPECTIVES.into_iter().enumerate() {
            net.apply_delta(
                &delta.0,
                side,
                (&parent.ft[p], &parent.psqt[p]),
                (&mut child.ft[p], &mut child.psqt[p]),
            );
        }
        child.ft_ok = true;
    }

    // Read from the position at most once, for whichever sides need it.
    let mut atoms: Option<AtomList> = None;
    for (p, side) in PERSPECTIVES.into_iter().enumerate() {
        let source = source_of(
            stack,
            deltas,
            |acc| acc.progress_ok[p],
            |parent, child| parent.kings[p] == child.kings[p],
        );
        if let Some(source) = source {
            for (ply, delta) in deltas.iter().enumerate().skip(source + 1) {
                let (parent, child) = edge(stack, ply);
                child.progress[p] =
                    parent.progress[p] + net.progress_step(&delta.0, side, child.kings[p]);
                child.progress_ok[p] = true;
            }
            continue;
        }
        if atoms.is_none() {
            let Ok(list) = position_atoms(pos) else {
                stack[top].refresh(net, pos);
                return;
            };
            atoms = Some(list);
        }
        // Only the top slot: the plies below stand for other positions.
        let child = &mut stack[top];
        child.progress[p] = net.progress_sum(atoms.as_deref().unwrap_or(&[]), side, child.kings[p]);
        child.progress_ok[p] = true;
    }
}

/// The nearest slot at or below the top of `stack` that `ready` accepts, if the moves from
/// there on can all be replayed: `follows(parent, child)` for each, and a delta that is the
/// whole difference. `None` when the top has to be read from its position.
#[inline]
fn source_of(
    stack: &[Accumulator],
    deltas: &[MoveDelta],
    ready: impl Fn(&Accumulator) -> bool,
    follows: impl Fn(&Accumulator, &Accumulator) -> bool,
) -> Option<usize> {
    let mut ply = stack.len() - 1;
    while !ready(&stack[ply]) {
        let parent = ply.checked_sub(1)?;
        if !deltas[ply].0.is_incremental() || !follows(&stack[parent], &stack[ply]) {
            return None;
        }
        ply = parent;
    }
    stack[ply].valid.then_some(ply)
}

/// The slots on either side of the move into `ply`.
#[inline]
fn edge(stack: &mut [Accumulator], ply: usize) -> (&Accumulator, &mut Accumulator) {
    let (parents, children) = stack.split_at_mut(ply);
    (&parents[ply - 1], &mut children[0])
}

/// The search's cache of rebuilt perspectives. Nothing here is ever rebuilt for a king
/// move, so it is empty.
#[derive(Clone, Copy, Debug, Default)]
pub struct FinnyCache;

impl FinnyCache {
    pub fn new() -> Self {
        Self
    }
}

/// The atoms a move changes, read from the position before it.
#[derive(Clone, Copy, Debug)]
pub struct MoveDelta(pub(crate) BaseFeatureDelta);

impl MoveDelta {
    /// Empty sentinel delta.
    pub const EMPTY: MoveDelta = MoveDelta(BaseFeatureDelta::EMPTY);

    /// The atoms `mv` changes, from `pos`, the position **before** it.
    #[inline]
    pub fn from_move(pos: &Position, mv: Move) -> MoveDelta {
        MoveDelta(move_delta(pos, mv))
    }

    /// Always `true`: no move rebuilds a perspective.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        true
    }

    /// Always `None`: the atoms belong to neither perspective.
    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }
}

/// One perspective's share of a [`MoveDelta`], which has none.
#[derive(Clone, Copy, Debug, Default)]
pub struct PerspectiveDelta;

#[cfg(test)]
impl Accumulator {
    /// The sums an evaluation reads, for comparing two ways to reach them. `None` for a
    /// position no game reaches, whose sums mean nothing.
    pub(super) fn sums(&self) -> Option<impl PartialEq + '_> {
        self.valid
            .then_some((&self.ft, &self.psqt, &self.progress, &self.kings))
    }
}
