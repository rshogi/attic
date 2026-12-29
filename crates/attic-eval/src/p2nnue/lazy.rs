//! Lazy materialization of the search's accumulator stack.
//!
//! [`Accumulator::derive_into_cached`] makes a child's accumulators the moment the
//! move is made. A search prunes many children before they evaluate (a table
//! cutoff, a mate found, a futile capture), and that work is wasted. So the search
//! splits it in two:
//!
//! * [`Accumulator::push_lazy`], at every move: what a node carries along its path
//!   and cannot recover later, i.e. the piece slots and the progress sum (moved by
//!   the move's pieces, or recomputed whole after a king move, exactly as the eager
//!   derive does), and what follows from the sum (bucket, λ, frames). The three
//!   accumulators are marked stale.
//! * [`Accumulator::materialize`], when a node evaluates: the accumulators its λ
//!   reads, from the nearest ancestor on the path that holds each.
//!
//! An accumulator is a wrapping sum of the rows of the pieces present, in a frame,
//! so it is a function of the position and the frame alone. Between an ancestor and
//! the node, the moves' removed and added items telescope to the difference of the
//! two piece sets, so applying all of them in the node's frame to the ancestor's
//! sum gives the node's sum, whichever frames the plies between had, as long as the
//! ancestor's frame is the node's. Otherwise the perspective is rebuilt from the
//! worker's Finny table, as the eager derive does after a king move. The threat
//! sums are diffed between the ancestor's edge list and the node's, which depends
//! on the two positions only. Every value is therefore the eager derive's, bit for
//! bit.

use attic_state::{Color, Position};

mod kernels;
#[cfg(test)]
mod tests;
mod threats;

use super::P2Network;
use super::accumulator::{
    Accumulator, FinnyCache, Frame, KB16, MoveDelta, opn_slot, packed, refresh_entry, rows_into,
    slot,
};
use super::net::{BUCKETS, FT};
pub(super) use kernels::prefetch;
pub(super) use threats::ThreatScratch;
use threats::{threat_plan, threat_sum};

/// How many plies up a transformer catch-up looks for its source before it falls
/// back to the Finny table. Each ply moves at most two items out and two in.
const MAX_CATCH_UP: usize = 8;
const MAX_ROWS: usize = 2 * MAX_CATCH_UP;

impl Accumulator {
    /// Make `dst` the light state of `post_pos`, the position after the move
    /// `delta` describes, from `src`, its parent's: the piece slots, the progress
    /// sum and what follows from it. The accumulators are left stale for
    /// [`Self::materialize`].
    #[inline]
    pub fn push_lazy(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &P2Network,
        post_pos: &Position,
        delta: &MoveDelta,
    ) {
        dst.el = src.el;
        dst.el.apply(delta);
        let prog = if delta.king_moved.is_some() {
            net.progress.full(post_pos, &dst.el)
        } else {
            net.progress.step(post_pos, src.prog, delta)
        };
        dst.set_prog(prog, post_pos);
        dst.main_ok = false;
        dst.threat_ok = false;
        dst.kh_ok = false;
        dst.opn_ok = false;
    }

    /// Bring the accumulators the evaluation of the last slot of `stack` reads up
    /// to `pos`, the position it stands for (or that position with the turn
    /// passed). `stack[0]` must be complete; `deltas[i]` is the move from
    /// `stack[i - 1]` to `stack[i]` (`deltas[0]` is unused).
    #[inline]
    pub fn materialize(
        stack: &mut [Accumulator],
        deltas: &[MoveDelta],
        net: &P2Network,
        pos: &Position,
        cache: &mut FinnyCache,
    ) {
        let cur = stack.last().expect("the stack holds the root");
        let need_main = cur.lam < 256 && !(cur.main_ok && cur.threat_ok);
        let need_opn = cur.lam > 0 && !cur.opn_ok;
        if need_main || need_opn {
            materialize_slow(stack, deltas, net, pos, cache);
        }
    }

    /// The progress sum, bucket and λ this accumulator carries, for tests that
    /// compare two ways of reaching a node.
    #[doc(hidden)]
    pub fn progress_state(&self) -> (f32, usize, i32) {
        (self.prog, self.bucket as usize, i32::from(self.lam))
    }

    /// Whether the accumulators an evaluation at λ `lam` reads are all here.
    #[doc(hidden)]
    pub fn is_materialized_for(&self, lam: i32) -> bool {
        (lam == 256 || (self.main_ok && self.threat_ok)) && (lam == 0 || self.opn_ok)
    }
}

/// The deepest of `anc[len - cap..]` that `ok` accepts.
#[inline]
fn nearest(anc: &[Accumulator], cap: usize, ok: impl Fn(&Accumulator) -> bool) -> Option<usize> {
    let lo = anc.len().saturating_sub(cap);
    (lo..anc.len()).rev().find(|&i| ok(&anc[i]))
}

/// Make the accumulators `cur` lacks. The work is ordered for the memory
/// system: the transformer rows the main catch-up reads are listed and
/// requested; the board is scanned for the threat edges and KH features (all
/// arithmetic, during which those rows arrive) and the threat rows are listed
/// and requested; then the transformer is summed (while the threat rows
/// arrive), and last the threat sums.
#[inline(never)]
fn materialize_slow(
    stack: &mut [Accumulator],
    deltas: &[MoveDelta],
    net: &P2Network,
    pos: &Position,
    cache: &mut FinnyCache,
) {
    let d = stack.len() - 1;
    let (anc, cur) = stack.split_at_mut(d);
    let cur = &mut cur[0];
    if cur.lam < 256 {
        let main = (!cur.main_ok).then(|| MainPlan::new(cur, anc, deltas, net));
        let threat = (!cur.threat_ok).then(|| threat_plan(cur, anc, net, pos, &mut cache.threat));
        if let Some(plan) = main {
            main_from(cur, anc, &plan, net, pos, cache);
        }
        if let Some(plan) = threat {
            threat_sum(cur, anc, &plan, net, &mut cache.threat);
        }
    }
    if cur.lam > 0 && !cur.opn_ok {
        let src = nearest(anc, MAX_CATCH_UP, |a| a.opn_ok).map(|i| (&anc[i], &deltas[i + 1..=d]));
        opn_from(cur, src, net, pos, cache);
    }
}

/// The rows a catch-up adds and subtracts. A row both added and subtracted on
/// the way (a piece that moved twice, a recapture, a captured piece dropped
/// again) cancels out of a wrapping sum, so it is dropped from both lists.
#[derive(Clone, Copy)]
struct RowDelta {
    add: [u32; MAX_ROWS],
    sub: [u32; MAX_ROWS],
    na: usize,
    ns: usize,
}

impl RowDelta {
    #[inline(always)]
    fn push(&mut self, r: usize, adding: bool) {
        let r = r as u32;
        let (same, sn, other, on) = if adding {
            (&mut self.add, &mut self.na, &mut self.sub, &mut self.ns)
        } else {
            (&mut self.sub, &mut self.ns, &mut self.add, &mut self.na)
        };
        if let Some(i) = other[..*on].iter().position(|&x| x == r) {
            *on -= 1;
            other[i] = other[*on];
        } else {
            same[*sn] = r;
            *sn += 1;
        }
    }

    /// The rows of the moves `ds` in `persp`'s frame `f`, `base` the first row of
    /// the frame's king bucket.
    #[inline(always)]
    fn of_moves(ds: &[MoveDelta], persp: Color, f: Frame, base: usize) -> Self {
        debug_assert!(ds.len() <= MAX_CATCH_UP);
        let mut rd = RowDelta {
            add: [0; MAX_ROWS],
            sub: [0; MAX_ROWS],
            na: 0,
            ns: 0,
        };
        for delta in ds {
            for it in delta.removed.iter().flatten() {
                rd.push(base + packed(*it, persp, f.mirror), false);
            }
            for it in delta.added.iter().flatten() {
                rd.push(base + packed(*it, persp, f.mirror), true);
            }
        }
        rd
    }

    #[inline(always)]
    fn add(&self) -> &[u32] {
        &self.add[..self.na]
    }

    #[inline(always)]
    fn sub(&self) -> &[u32] {
        &self.sub[..self.ns]
    }
}

/// What [`main_from`] will do for each perspective: catch up from `anc[src]` by
/// the rows listed, or (`None`) refresh from the Finny table.
struct MainPlan {
    src: usize,
    rows: [Option<RowDelta>; 2],
}

impl MainPlan {
    /// List the rows and request their first lines (and their PSQT lines).
    #[inline(always)]
    fn new(cur: &Accumulator, anc: &[Accumulator], deltas: &[MoveDelta], net: &P2Network) -> Self {
        let d = anc.len();
        let mut plan = MainPlan {
            src: 0,
            rows: [None, None],
        };
        let Some(i) = nearest(anc, MAX_CATCH_UP, |a| a.main_ok) else {
            return plan;
        };
        plan.src = i;
        let a = &anc[i];
        let ds = &deltas[i + 1..=d];
        for persp in [Color::Black, Color::White] {
            let p = persp.index();
            let f = cur.frames[p];
            if a.frames[p] == f {
                let rd = RowDelta::of_moves(ds, persp, f, f.main_base());
                for &r in rd.add().iter().chain(rd.sub()) {
                    let r = r as usize;
                    let ft = net.tables.ft_w_view.as_ptr().wrapping_add(r * FT);
                    for k in 0..kernels::FT_HEAD_LINES {
                        prefetch(ft.wrapping_add(k * 32));
                    }
                    prefetch(net.tables.psqt_w_view.as_ptr().wrapping_add(r * BUCKETS));
                }
                plan.rows[p] = Some(rd);
            }
        }
        plan
    }
}

/// The main transformer and PSQT of `cur`, as `plan` says.
#[inline(always)]
fn main_from(
    cur: &mut Accumulator,
    anc: &[Accumulator],
    plan: &MainPlan,
    net: &P2Network,
    pos: &Position,
    cache: &mut FinnyCache,
) {
    for persp in [Color::Black, Color::White] {
        let p = persp.index();
        match &plan.rows[p] {
            Some(rd) => {
                let a = &anc[plan.src];
                kernels::ft_rows_into(
                    &mut cur.ft[p],
                    &a.ft[p],
                    &net.tables.ft_w_view,
                    rd.add(),
                    rd.sub(),
                );
                kernels::psqt_rows_into(
                    &mut cur.psqt[p],
                    &a.psqt[p],
                    &net.tables.psqt_w_view,
                    rd.add(),
                    rd.sub(),
                );
            }
            None => {
                let f = cur.frames[p];
                let e = &mut cache.main[slot(persp, f)];
                refresh_entry(
                    e,
                    &mut cur.ft[p],
                    pos,
                    persp,
                    f,
                    &net.ft_b,
                    Some(&net.psqt_b),
                    |r| net.ft_row(r),
                    |r| net.psqt_row(r),
                );
                cur.psqt[p] = e.psqt;
            }
        }
    }
    cur.main_ok = true;
}

/// The opening transformer of `cur`, from `src` where its rows are `cur`'s (the
/// same mirror and the same of the 16 king buckets), else from the Finny table.
fn opn_from(
    cur: &mut Accumulator,
    src: Option<(&Accumulator, &[MoveDelta])>,
    net: &P2Network,
    pos: &Position,
    cache: &mut FinnyCache,
) {
    for persp in [Color::Black, Color::White] {
        let p = persp.index();
        let f = cur.frames[p];
        match src {
            Some((a, ds))
                if a.frames[p].mirror == f.mirror
                    && KB16[a.frames[p].kb as usize] == KB16[f.kb as usize] =>
            {
                debug_assert!(ds.len() <= MAX_CATCH_UP);
                let mut add: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
                let mut sub: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
                let (mut na, mut ns) = (0, 0);
                for delta in ds {
                    for it in delta.removed.iter().flatten() {
                        sub[ns] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        ns += 1;
                    }
                    for it in delta.added.iter().flatten() {
                        add[na] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        na += 1;
                    }
                }
                rows_into(&mut cur.opn[p], &a.opn[p], &add[..na], &sub[..ns]);
            }
            _ => {
                let e = &mut cache.opn[opn_slot(persp, f)];
                let base = f.opn_base();
                let kbm = f.main_base();
                refresh_entry(
                    e,
                    &mut cur.opn[p],
                    pos,
                    persp,
                    f,
                    &net.opn_b,
                    None,
                    |r| net.opn_row(r - kbm + base),
                    |_| &[],
                );
            }
        }
    }
    cur.opn_ok = true;
}
