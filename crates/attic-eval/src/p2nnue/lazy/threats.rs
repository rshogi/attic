//! The threat half of a materialization: where each perspective's sum starts, the
//! rows that change from there, and the sum.

use attic_state::{Color, Position};

use super::super::accumulator::Accumulator;
use super::super::threat::{self, BoardAttacks, MAX_EDGES, RowMap, THREAT_DIM, THREAT_OUT};
use super::super::{P2Network, kh};
use super::kernels::{self, prefetch};
use super::nearest;

/// How many plies up a threat diff looks for its source before it sums the rows
/// whole.
const MAX_THREAT_SEARCH: usize = 16;

/// Scratch for the lazy threat sums, kept with the worker rather than on the
/// stack: the attack sets, both perspectives' row lists, and the threat cache.
pub(in super::super) struct ThreatScratch {
    add: [[u32; MAX_EDGES]; 2],
    sub: [[u32; MAX_EDGES]; 2],
    eadd: [[threat::Edge; MAX_EDGES]; 2],
    esub: [[threat::Edge; MAX_EDGES]; 2],
    ba: BoardAttacks,
    cache: Box<[ThreatEntry; THREAT_SLOTS]>,
}

/// A threat cache entry: the threat sum of one perspective, mirror and table
/// over an edge list, a source to diff against for a node whose ancestors have
/// no threat sum in its table and frame (the threat counterpart of the Finny
/// table).
struct ThreatEntry {
    valid: bool,
    group: u8,
    acc: [i16; THREAT_OUT],
    edges: threat::EdgeList,
}

/// Cache slots: perspective x mirror x 8 tables (by the table's number mod 8,
/// checked against `group`).
const THREAT_SLOTS: usize = 2 * 2 * 8;

#[inline(always)]
fn threat_slot(p: usize, mirror: bool, group: u8) -> usize {
    (p * 2 + mirror as usize) * 8 + (group & 7) as usize
}

impl ThreatScratch {
    pub(in super::super) fn new() -> Box<Self> {
        Box::new(ThreatScratch {
            add: [[0; MAX_EDGES]; 2],
            sub: [[0; MAX_EDGES]; 2],
            eadd: [[0; MAX_EDGES]; 2],
            esub: [[0; MAX_EDGES]; 2],
            ba: BoardAttacks::new(),
            cache: Box::new(std::array::from_fn(|_| ThreatEntry {
                valid: false,
                group: 0,
                acc: [0; THREAT_OUT],
                edges: threat::EdgeList::new(),
            })),
        })
    }
}

/// Where a perspective's threat sum starts from.
#[derive(Clone, Copy)]
enum ThreatSrc {
    /// The ancestor `anc[i]`.
    Anc(usize),
    /// The cache entry, which the result then replaces.
    Cache,
    /// Zero (an empty cache entry, which the result then fills).
    Zero,
}

/// What [`threat_sum`] sums: per perspective, the ancestor it diffs against
/// (`None`: from zero) and how many rows it adds and subtracts (listed in the
/// scratch), and the KH features.
pub(super) struct ThreatPlan {
    src: [ThreatSrc; 2],
    n: [(usize, usize); 2],
    feats: [[u16; kh::MAX_FEATURES]; 2],
    count: [usize; 2],
}

/// The threat half of [`materialize_slow`]'s first stage: `cur`'s edge list and
/// KH features, from one scan of the board, and the threat rows each
/// perspective's sum reads, diffed against the edge list of the nearest ancestor
/// in `anc` with the same table and the perspective's mirror, else against the
/// threat cache's entry for them, else whole. Each row is requested as it is
/// found. A threat sum is the wrapping sum of the rows of an edge list in a
/// table and frame, so any source in the same table and frame gives the same
/// value.
#[inline(always)]
pub(super) fn threat_plan(
    cur: &mut Accumulator,
    anc: &[Accumulator],
    net: &P2Network,
    pos: &Position,
    scratch: &mut ThreatScratch,
) -> ThreatPlan {
    let mut plan = ThreatPlan {
        src: [ThreatSrc::Zero; 2],
        n: [(0, 0); 2],
        feats: [[0u16; kh::MAX_FEATURES]; 2],
        count: [0; 2],
    };
    net.kh.features_and_edges_with(
        pos,
        &mut plan.feats,
        &mut plan.count,
        &mut cur.edges,
        &mut scratch.ba,
    );
    let group = net.bucket_group[cur.bucket as usize];
    cur.threat_group = group;
    let table = threat_table(net, group);
    let edges = cur.edges.as_slice();
    // Where each perspective starts from.
    for p in 0..2 {
        let mirror = cur.frames[p].mirror;
        let s = nearest(anc, MAX_THREAT_SEARCH, |a| {
            a.threat_ok && a.threat_group == group && a.frames[p].mirror == mirror
        });
        let entry = &scratch.cache[threat_slot(p, mirror, group)];
        plan.src[p] = match s {
            Some(i) => ThreatSrc::Anc(i),
            None if entry.valid && entry.group == group => ThreatSrc::Cache,
            None => ThreatSrc::Zero,
        };
    }
    // The edges each perspective adds and removes; both perspectives usually
    // start from the same ancestor, and then share one diff.
    let shared =
        matches!((plan.src[0], plan.src[1]), (ThreatSrc::Anc(a), ThreatSrc::Anc(b)) if a == b);
    let mut en = [(0, 0); 2];
    for p in 0..2 {
        if p == 1 && shared {
            en[1] = en[0];
            continue;
        }
        let old = match plan.src[p] {
            ThreatSrc::Anc(i) => anc[i].edges.as_slice(),
            ThreatSrc::Cache => scratch.cache[threat_slot(p, cur.frames[p].mirror, group)]
                .edges
                .as_slice(),
            ThreatSrc::Zero => &[],
        };
        let k = if shared { 0 } else { p };
        en[p] = threat::diff_into(old, edges, &mut scratch.eadd[k], &mut scratch.esub[k]);
    }
    // Their rows, each requested as it is found.
    for persp in [Color::Black, Color::White] {
        let p = persp.index();
        let map = RowMap::new(persp, cur.frames[p].mirror);
        let k = if shared { 0 } else { p };
        let (na, ns) = en[p];
        let rows = |from: &[u32], to: &mut [u32; MAX_EDGES]| {
            for (r, &e) in to.iter_mut().zip(from) {
                let x = map.row(e);
                if kernels::PREFETCH_THREAT_ROWS {
                    prefetch(table.as_ptr().wrapping_add(x * THREAT_OUT));
                }
                *r = x as u32;
            }
        };
        rows(&scratch.eadd[k][..na], &mut scratch.add[p]);
        rows(&scratch.esub[k][..ns], &mut scratch.sub[p]);
        plan.n[p] = (na, ns);
    }
    plan
}

/// The rows of threat table `group`.
#[inline(always)]
fn threat_table(net: &P2Network, group: u8) -> &[i8] {
    let span = THREAT_DIM * THREAT_OUT;
    &net.tables.threat_w_view[group as usize * span..(group as usize + 1) * span]
}

/// The threat sums of `cur` as `plan` lists them, and the same with the KH rows
/// added.
#[inline(always)]
pub(super) fn threat_sum(
    cur: &mut Accumulator,
    anc: &[Accumulator],
    plan: &ThreatPlan,
    net: &P2Network,
    scratch: &mut ThreatScratch,
) {
    const ZERO: [i16; THREAT_OUT] = [0; THREAT_OUT];
    let group = cur.threat_group;
    let table = threat_table(net, group);
    for p in 0..2 {
        let slot = threat_slot(p, cur.frames[p].mirror, group);
        let base = match plan.src[p] {
            ThreatSrc::Anc(i) => &anc[i].threat[p],
            ThreatSrc::Cache => &scratch.cache[slot].acc,
            ThreatSrc::Zero => &ZERO,
        };
        let (na, ns) = plan.n[p];
        kernels::threat_rows_into(
            &mut cur.threat[p],
            base,
            table,
            &scratch.add[p][..na],
            &scratch.sub[p][..ns],
        );
        if !matches!(plan.src[p], ThreatSrc::Anc(_)) {
            let e = &mut scratch.cache[slot];
            e.valid = true;
            e.group = group;
            e.acc = cur.threat[p];
            e.edges.copy_from(&cur.edges);
        }
        kernels::i16_rows_into(
            &mut cur.kh_thr[p],
            &cur.threat[p],
            net.kh.rows(),
            &plan.feats[p][..plan.count[p]],
        );
    }
    cur.threat_ok = true;
    cur.kh_ok = true;
}
