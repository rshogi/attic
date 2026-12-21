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

use super::accumulator::{
    Accumulator, FinnyCache, KB16, MoveDelta, add_threat_row, opn_slot, packed, refresh_entry,
    rows_into, slot,
};
use super::threat::{self, THREAT_OUT};
use super::{P2Network, add_kh_row, kh};

/// How many plies up a transformer catch-up looks for its source before it falls
/// back to the Finny table. Each ply moves at most two items out and two in.
const MAX_CATCH_UP: usize = 8;
const MAX_ROWS: usize = 2 * MAX_CATCH_UP;
/// How many plies up a threat diff looks for its source before it sums the rows
/// whole.
const MAX_THREAT_SEARCH: usize = 16;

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
        if !cur.main_ok {
            let src =
                nearest(anc, MAX_CATCH_UP, |a| a.main_ok).map(|i| (&anc[i], &deltas[i + 1..=d]));
            main_from(cur, src, net, pos, cache);
        }
        if !cur.threat_ok {
            let src = nearest(anc, MAX_THREAT_SEARCH, |a| a.threat_ok).map(|i| &anc[i]);
            threat_from(cur, src, net, pos);
        }
    }
    if cur.lam > 0 && !cur.opn_ok {
        let src = nearest(anc, MAX_CATCH_UP, |a| a.opn_ok).map(|i| (&anc[i], &deltas[i + 1..=d]));
        opn_from(cur, src, net, pos, cache);
    }
}

/// The main transformer and PSQT of `cur`, from `src` (an ancestor and the moves
/// since) where its frame is `cur`'s, else from the Finny table.
fn main_from(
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
            Some((a, ds)) if a.frames[p] == f => {
                debug_assert!(ds.len() <= MAX_CATCH_UP);
                let mut add: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
                let mut sub: [&[i16]; MAX_ROWS] = [&[]; MAX_ROWS];
                let (mut na, mut ns) = (0, 0);
                let mut psqt = a.psqt[p];
                for delta in ds {
                    for it in delta.removed.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        sub[ns] = net.ft_row(r);
                        ns += 1;
                        for (d, &w) in psqt.iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_sub(w);
                        }
                    }
                    for it in delta.added.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        add[na] = net.ft_row(r);
                        na += 1;
                        for (d, &w) in psqt.iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_add(w);
                        }
                    }
                }
                rows_into(&mut cur.ft[p], &a.ft[p], &add[..na], &sub[..ns]);
                cur.psqt[p] = psqt;
            }
            _ => {
                let e = &mut cache.main[slot(persp, f)];
                refresh_entry(
                    e,
                    pos,
                    persp,
                    f,
                    &net.ft_b,
                    Some(&net.psqt_b),
                    |r| net.ft_row(r),
                    |r| net.psqt_row(r),
                );
                cur.ft[p] = e.acc;
                cur.psqt[p] = e.psqt;
            }
        }
    }
    cur.main_ok = true;
}

/// The threat sums of `cur`: its edge list, diffed against `src`'s where the table
/// and the mirror agree, else summed whole; and the same with the KH rows added,
/// whose features come from the same attack sets as the edges.
fn threat_from(cur: &mut Accumulator, src: Option<&Accumulator>, net: &P2Network, pos: &Position) {
    let mut feats = [[0u16; kh::MAX_FEATURES]; 2];
    let mut count = [0usize; 2];
    net.kh
        .features_and_edges(pos, &mut feats, &mut count, &mut cur.edges);
    let group = net.bucket_group[cur.bucket as usize];
    cur.threat_group = group;
    let edges = cur.edges.as_slice();
    for persp in [Color::Black, Color::White] {
        let p = persp.index();
        let mirror = cur.frames[p].mirror;
        let acc = &mut cur.threat[p];
        match src {
            Some(a) if a.threat_group == group && a.frames[p].mirror == mirror => {
                *acc = a.threat[p];
                threat::diff(a.edges.as_slice(), edges, |e, sign| {
                    add_threat_row(
                        acc,
                        net.threat_row(group, threat::row(e, persp, mirror)),
                        sign,
                    )
                });
            }
            _ => {
                *acc = [0; THREAT_OUT];
                for &e in edges {
                    add_threat_row(acc, net.threat_row(group, threat::row(e, persp, mirror)), 1);
                }
            }
        }
        cur.kh_thr[p] = cur.threat[p];
        for &f in &feats[p][..count[p]] {
            add_kh_row(&mut cur.kh_thr[p], net.kh.row(f));
        }
    }
    cur.threat_ok = true;
    cur.kh_ok = true;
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
                    pos,
                    persp,
                    f,
                    &net.opn_b,
                    None,
                    |r| net.opn_row(r - kbm + base),
                    |_| &[],
                );
                cur.opn[p] = e.acc;
            }
        }
    }
    cur.opn_ok = true;
}
