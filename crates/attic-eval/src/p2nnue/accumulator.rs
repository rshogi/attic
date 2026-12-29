//! The accumulators a node carries, and how a child's are made from its parent's.
//!
//! A node holds three: the main network's transformer sums (and PSQT), the threat
//! sums, and the opening network's transformer sums. Each is only worth making
//! where the evaluation will read it: the opening network alone decides a position
//! whose progress puts it below `OPN_ProgHi` (λ = 256), the main network alone one
//! above it (λ = 0). So a child computes the parts its own λ needs and marks the
//! rest stale; a descendant that needs a stale part rebuilds it from the worker's
//! Finny table (a cached accumulator per king frame, brought up to date by the
//! squares and hand counts that differ). Every sum is an `i16` (`i32` for PSQT)
//! wrapping sum over the active rows, so how it was reached does not change its
//! value.
//!
//! The threat sums are made from the position's edge list: a child diffs its list
//! against its parent's and applies the rows that changed, unless the threat table
//! (the layer stack's group) or the perspective's mirror differs, when it rebuilds
//! from the list.
//!
//! [`Accumulator::derive_into_cached`] does all of this at the move. The search
//! defers it to the node's evaluation instead (see `super::lazy`), which gives the
//! same values; this eager form is its reference.

use attic_state::board::{PATTERN_COUNT, pat};
use attic_state::{Bitboard, Color, Move, Piece, PieceKind, Position, Square};

mod rows;

use rows::{add_rows_i16, add_rows_i16_out};
pub(super) use rows::{add_threat_row, rows_into};

use super::P2Network;
use super::features::{
    HAND_KINDS, PIECE_INPUTS, board_packed, for_each_packed, hand_bona, king, king_frame,
};
use super::net::{BUCKETS, FT, OPN_KB, OPN_W};
use super::threat::{self, EdgeList, THREAT_OUT};

/// `HalfKA_hmK16`: the opening network's 16 king buckets. Own king on ranks 7 to 9
/// (from its owner's side) keeps its folded file and rank; anything else is 15.
pub(super) const KB16: [u8; 45] = {
    let mut v = [0u8; 45];
    let mut kb = 0;
    while kb < 45 {
        v[kb] = if kb % 9 >= 6 {
            ((kb / 9) * 3 + (kb % 9 - 6)) as u8
        } else {
            15
        };
        kb += 1;
    }
    v
};

const _: () = assert!(OPN_KB == 16);

/// One perspective's frame: its king bucket and whether it is mirrored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Frame {
    pub(super) kb: u8,
    pub(super) mirror: bool,
}

impl Frame {
    pub(super) fn of(pos: &Position, persp: Color) -> Frame {
        let (kb, mirror) = king_frame(king(pos, persp), persp);
        Frame {
            kb: kb as u8,
            mirror,
        }
    }

    #[inline]
    pub(super) fn main_base(self) -> usize {
        self.kb as usize * PIECE_INPUTS
    }

    #[inline]
    pub(super) fn opn_base(self) -> usize {
        KB16[self.kb as usize] as usize * PIECE_INPUTS
    }
}

#[repr(C, align(64))]
pub struct Accumulator {
    pub(super) ft: [[i16; FT]; 2],
    pub(super) opn: [[i16; OPN_W]; 2],
    pub(super) threat: [[i16; THREAT_OUT]; 2],
    /// `threat` with the position's KH rows added, when `kh_ok` (only the lazy
    /// path sets it; every other writer of `threat` clears it, and the evaluation
    /// then adds the rows itself).
    pub(super) kh_thr: [[i16; THREAT_OUT]; 2],
    pub(super) kh_ok: bool,
    pub(super) psqt: [[i32; BUCKETS]; 2],
    pub(super) edges: EdgeList,
    pub(super) frames: [Frame; 2],
    pub(super) main_ok: bool,
    pub(super) opn_ok: bool,
    pub(super) threat_ok: bool,
    pub(super) threat_group: u8,
    pub(super) prog: f32,
    /// The piece slots the progress sum walks; see [`super::progress::EvalList`].
    pub(super) el: super::progress::EvalList,
    pub(super) bucket: u8,
    pub(super) lam: u16,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// What a move changes: at most two pieces leave and two arrive.
#[derive(Clone, Copy, Debug)]
pub(super) enum Item {
    Board(Piece, Square),
    Hand(PieceKind, Color, u8),
}

#[derive(Clone, Copy, Debug)]
pub struct MoveDelta {
    pub(super) removed: [Option<Item>; 2],
    pub(super) added: [Option<Item>; 2],
    /// The colour whose king moved, if one did.
    pub(super) king_moved: Option<Color>,
}

/// One perspective's add/sub list, for the code that asks for one. This shape
/// keeps its deltas as items rather than as feature indices, so it reports none.
#[derive(Clone, Copy, Debug, Default)]
pub struct PerspectiveDelta;

impl PerspectiveDelta {
    pub fn removed(&self) -> &[u32] {
        &[]
    }

    pub fn added(&self) -> &[u32] {
        &[]
    }
}

impl MoveDelta {
    /// Empty sentinel delta (used to preallocate the search accumulator delta stack).
    pub const EMPTY: MoveDelta = MoveDelta {
        removed: [None, None],
        added: [None, None],
        king_moved: None,
    };

    /// `p2nnue` keeps its own lazy scheme (see [`Accumulator::push_lazy`]), not the
    /// single-HalfKA queue this answers for.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        false
    }

    /// The change `mv` makes to `pos`, read before the move is made.
    pub fn from_move(pos: &Position, mv: Move) -> MoveDelta {
        let mover = pos.side_to_move();
        let to = mv.to_sq();
        if mv.is_drop() {
            let kind = mv.dropped_piece_kind();
            let n = pos.hand(mover).count(kind);
            return MoveDelta {
                removed: [Some(Item::Hand(kind, mover, n)), None],
                added: [Some(Item::Board(Piece::new(kind, mover), to)), None],
                king_moved: None,
            };
        }
        let from = mv.from_sq();
        let before = pos.board().get(from).expect("a move starts on its piece");
        let after = mv.moved_piece_after();
        let king_moved = (before.kind == PieceKind::King).then_some(mover);
        match pos.board().get(to) {
            None => MoveDelta {
                removed: [Some(Item::Board(before, from)), None],
                added: [Some(Item::Board(after, to)), None],
                king_moved,
            },
            Some(cap) => {
                let n = pos.hand(mover).count(cap.kind) + 1;
                MoveDelta {
                    removed: [Some(Item::Board(before, from)), Some(Item::Board(cap, to))],
                    added: [
                        Some(Item::Board(after, to)),
                        Some(Item::Hand(cap.kind, mover, n)),
                    ],
                    king_moved,
                }
            }
        }
    }

    /// The colour whose king the move moved, if one did.
    pub fn king_moved(&self) -> Option<Color> {
        self.king_moved
    }

    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }
}

#[inline]
pub(super) fn packed(item: Item, persp: Color, mirror: bool) -> usize {
    match item {
        Item::Board(p, sq) => board_packed(p, sq.index() as usize, persp, mirror),
        Item::Hand(kind, owner, k) => hand_bona(kind, owner, k, persp) as usize,
    }
}

/// A Finny-table entry: an accumulator for one perspective and king frame, and the
/// pieces it was last brought up to date with (each colour's pieces by attack
/// pattern, which is all a board feature depends on, and the hand counts).
pub(super) struct CacheEntry<const W: usize> {
    pub(super) acc: [i16; W],
    pub(super) psqt: [i32; BUCKETS],
    board: [[Bitboard; PATTERN_COUNT]; 2],
    hands: [[u8; 7]; 2],
    valid: bool,
}

impl<const W: usize> CacheEntry<W> {
    fn new() -> Self {
        CacheEntry {
            acc: [0; W],
            psqt: [0; BUCKETS],
            board: [[Bitboard::EMPTY; PATTERN_COUNT]; 2],
            hands: [[0; 7]; 2],
            valid: false,
        }
    }
}

/// A piece of each attack pattern. The four promoted minors move as gold and
/// share its feature plane, so a pattern and a colour name a board feature.
const PATTERN_PIECE: [(PieceKind, bool); PATTERN_COUNT] = [
    (PieceKind::Pawn, false),
    (PieceKind::Lance, false),
    (PieceKind::Knight, false),
    (PieceKind::Silver, false),
    (PieceKind::Gold, false),
    (PieceKind::Bishop, false),
    (PieceKind::Rook, false),
    (PieceKind::Bishop, true),
    (PieceKind::Rook, true),
    (PieceKind::King, false),
];

const _: () = assert!(
    pat::PAWN == 0
        && pat::LANCE == 1
        && pat::KNIGHT == 2
        && pat::SILVER == 3
        && pat::GOLD == 4
        && pat::BISHOP == 5
        && pat::ROOK == 6
        && pat::HORSE == 7
        && pat::DRAGON == 8
        && pat::KING == 9
);

/// The worker's Finny tables: for each perspective, king bucket and mirror, one
/// for the main transformer and one for the opening one.
pub struct FinnyCache {
    pub(super) main: Box<[CacheEntry<FT>]>,
    pub(super) opn: Box<[CacheEntry<OPN_W>]>,
    /// Scratch for the lazy threat sums.
    pub(super) threat: Box<super::lazy::ThreatScratch>,
}

impl Default for FinnyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyCache {
    pub fn new() -> Self {
        FinnyCache {
            main: (0..2 * 45 * 2).map(|_| CacheEntry::new()).collect(),
            opn: (0..2 * OPN_KB * 2).map(|_| CacheEntry::new()).collect(),
            threat: super::lazy::ThreatScratch::new(),
        }
    }
}

#[inline]
pub(super) fn slot(persp: Color, f: Frame) -> usize {
    (persp.index() * 45 + f.kb as usize) * 2 + f.mirror as usize
}

#[inline]
pub(super) fn opn_slot(persp: Color, f: Frame) -> usize {
    (persp.index() * OPN_KB + KB16[f.kb as usize] as usize) * 2 + f.mirror as usize
}

/// Bring `e` up to `pos`, applying only the rows that changed, and copy the
/// result to `out`. `row` maps a feature to its row.
#[allow(clippy::too_many_arguments)]
pub(super) fn refresh_entry<'n, const W: usize>(
    e: &mut CacheEntry<W>,
    out: &mut [i16; W],
    pos: &Position,
    persp: Color,
    f: Frame,
    bias: &[i16],
    psqt_bias: Option<&[i32; BUCKETS]>,
    row: impl Fn(usize) -> &'n [i16],
    psqt_row: impl Fn(usize) -> &'n [i32],
) {
    if !e.valid {
        e.acc.copy_from_slice(bias);
        e.psqt = psqt_bias.copied().unwrap_or([0; BUCKETS]);
        e.board = [[Bitboard::EMPTY; PATTERN_COUNT]; 2];
        e.hands = [[0; 7]; 2];
        e.valid = true;
    }
    let mut add: [&[i16]; 48] = [&[]; 48];
    let mut sub: [&[i16]; 48] = [&[]; 48];
    let (mut na, mut ns) = (0, 0);
    let flush = |e: &mut CacheEntry<W>,
                 add: &mut [&'n [i16]; 48],
                 sub: &mut [&'n [i16]; 48],
                 na: &mut usize,
                 ns: &mut usize| {
        add_rows_i16(&mut e.acc, &add[..*na], &sub[..*ns]);
        *na = 0;
        *ns = 0;
    };
    let mut psqt_d = [0i32; BUCKETS];
    let with_psqt = psqt_bias.is_some();
    let board = pos.board();
    for color in [Color::Black, Color::White] {
        let c = color.index();
        for (pattern, &(kind, promoted)) in PATTERN_PIECE.iter().enumerate() {
            let now = board.pieces_pattern(color, pattern);
            let was = e.board[c][pattern];
            if now == was {
                continue;
            }
            let piece = Piece {
                kind,
                color,
                promoted,
            };
            for (set, adding) in [(was.and_not(now), false), (now.and_not(was), true)] {
                for sq in set.squares() {
                    let r = f.kb as usize * PIECE_INPUTS
                        + board_packed(piece, sq.index() as usize, persp, f.mirror);
                    if adding {
                        add[na] = row(r);
                        na += 1;
                    } else {
                        sub[ns] = row(r);
                        ns += 1;
                    }
                    if with_psqt {
                        for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                            *d = if adding {
                                d.wrapping_add(w)
                            } else {
                                d.wrapping_sub(w)
                            };
                        }
                    }
                    if na >= 40 || ns >= 40 {
                        flush(e, &mut add, &mut sub, &mut na, &mut ns);
                    }
                }
            }
            e.board[c][pattern] = now;
        }
    }
    for owner in [Color::Black, Color::White] {
        for (ki, &kind) in HAND_KINDS.iter().enumerate() {
            let now = pos.hand(owner).count(kind);
            let was = e.hands[owner.index()][ki];
            if now == was {
                continue;
            }
            let (lo, hi, adding) = if now > was {
                (was, now, true)
            } else {
                (now, was, false)
            };
            for k in lo + 1..=hi {
                let r = f.kb as usize * PIECE_INPUTS + hand_bona(kind, owner, k, persp) as usize;
                if adding {
                    add[na] = row(r);
                    na += 1;
                } else {
                    sub[ns] = row(r);
                    ns += 1;
                }
                if with_psqt {
                    for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                        *d = if adding {
                            d.wrapping_add(w)
                        } else {
                            d.wrapping_sub(w)
                        };
                    }
                }
                if na >= 40 || ns >= 40 {
                    flush(e, &mut add, &mut sub, &mut na, &mut ns);
                }
            }
            e.hands[owner.index()][ki] = now;
        }
    }
    add_rows_i16_out(&mut e.acc, out, &add[..na], &sub[..ns]);
    for (p, d) in e.psqt.iter_mut().zip(psqt_d) {
        *p = p.wrapping_add(d);
    }
}

impl Accumulator {
    pub fn new() -> Self {
        Accumulator {
            ft: [[0; FT]; 2],
            opn: [[0; OPN_W]; 2],
            threat: [[0; THREAT_OUT]; 2],
            kh_thr: [[0; THREAT_OUT]; 2],
            kh_ok: false,
            psqt: [[0; BUCKETS]; 2],
            edges: EdgeList::new(),
            frames: [Frame {
                kb: 0,
                mirror: false,
            }; 2],
            main_ok: false,
            opn_ok: false,
            threat_ok: false,
            threat_group: 0,
            prog: 0.0,
            el: super::progress::EvalList::default(),
            bucket: 0,
            lam: 0,
        }
    }

    /// The position facts every part depends on: progress, bucket, λ and frames.
    /// The position facts every part depends on, from scratch: the piece slots
    /// (the game's, when `pos` is the root the USI layer registered, else the
    /// set-up order), the whole progress sum over them, and what follows from it.
    fn set_position(&mut self, net: &P2Network, pos: &Position) {
        self.el = super::root_list(pos)
            .unwrap_or_else(|| super::progress::EvalList::from_position(pos, None));
        self.prog = net.progress.full(pos, &self.el);
        self.set_prog(self.prog, pos);
    }

    /// Set the progress sum, and the bucket, λ and frames that follow from it.
    pub(super) fn set_prog(&mut self, prog: f32, pos: &Position) {
        self.prog = prog;
        self.bucket = super::progress::bucket(self.prog) as u8;
        self.lam = super::opn_lambda(self.bucket as usize, self.prog) as u16;
        self.frames = [Frame::of(pos, Color::Black), Frame::of(pos, Color::White)];
    }

    /// Rebuild every part from scratch.
    pub fn refresh(&mut self, net: &P2Network, pos: &Position) {
        self.set_position(net, pos);
        self.refresh_main(net, pos);
        self.refresh_threat(net, pos);
        self.refresh_opn(net, pos);
    }

    /// Rebuild what `pos`'s evaluation reads, from scratch.
    pub(super) fn refresh_needed(&mut self, net: &P2Network, pos: &Position) {
        self.set_position(net, pos);
        self.main_ok = false;
        self.threat_ok = false;
        self.kh_ok = false;
        self.opn_ok = false;
        if self.lam < 256 {
            self.refresh_main(net, pos);
            self.refresh_threat(net, pos);
        }
        if self.lam > 0 {
            self.refresh_opn(net, pos);
        }
    }

    fn refresh_main(&mut self, net: &P2Network, pos: &Position) {
        for persp in [Color::Black, Color::White] {
            let f = self.frames[persp.index()];
            let p = persp.index();
            self.ft[p].copy_from_slice(&net.ft_b);
            self.psqt[p] = net.psqt_b;
            let mut rows: [usize; 40] = [0; 40];
            let mut n = 0;
            for_each_packed(pos, persp, f.mirror, |pk| {
                rows[n] = f.main_base() + pk;
                n += 1;
            });
            let mut add: [&[i16]; 40] = [&[]; 40];
            for (slot, &r) in add.iter_mut().zip(&rows[..n]) {
                *slot = net.ft_row(r);
            }
            add_rows_i16(&mut self.ft[p], &add[..n], &[]);
            for &r in &rows[..n] {
                for (d, &w) in self.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                    *d = d.wrapping_add(w);
                }
            }
        }
        self.main_ok = true;
    }

    fn refresh_threat(&mut self, net: &P2Network, pos: &Position) {
        self.edges.build(pos);
        self.threat_group = net.bucket_group[self.bucket as usize];
        for persp in [Color::Black, Color::White] {
            let mirror = self.frames[persp.index()].mirror;
            let acc = &mut self.threat[persp.index()];
            *acc = [0; THREAT_OUT];
            for &e in self.edges.as_slice() {
                add_threat_row(
                    acc,
                    net.threat_row(self.threat_group, threat::row(e, persp, mirror)),
                    1,
                );
            }
        }
        self.threat_ok = true;
        self.kh_ok = false;
    }

    fn refresh_opn(&mut self, net: &P2Network, pos: &Position) {
        for persp in [Color::Black, Color::White] {
            let f = self.frames[persp.index()];
            let p = persp.index();
            self.opn[p].copy_from_slice(&net.opn_b);
            let mut rows: [usize; 40] = [0; 40];
            let mut n = 0;
            for_each_packed(pos, persp, f.mirror, |pk| {
                rows[n] = f.opn_base() + pk;
                n += 1;
            });
            let mut add: [&[i16]; 40] = [&[]; 40];
            for (slot, &r) in add.iter_mut().zip(&rows[..n]) {
                *slot = net.opn_row(r);
            }
            add_rows_i16(&mut self.opn[p], &add[..n], &[]);
        }
        self.opn_ok = true;
    }

    /// The accumulator for the position after `mv`, leaving `pos` as it was.
    pub fn update_after_move(&self, net: &P2Network, pos: &mut Position, mv: Move) -> Accumulator {
        let delta = MoveDelta::from_move(pos, mv);
        let undo = pos.do_move(mv);
        let mut child = Accumulator::new();
        let mut cache = FinnyCache::new();
        Accumulator::derive_into_cached(self, &mut child, net, pos, &delta, &mut cache);
        pos.undo_move(mv, undo);
        child
    }

    /// Compatibility stub for the lazy HalfKA accumulator queue in `attic-search`.
    /// Because [`MoveDelta::is_both_incremental`] is always `false` for `p2nnue`,
    /// this method is never called at runtime.
    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &P2Network,
        _delta: &MoveDelta,
    ) {
        unreachable!("p2nnue derives accumulators via derive_into_cached");
    }

    /// Make `dst` the accumulator of `post_pos`, the position after the move
    /// `delta` describes, from `src`, its parent's.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &P2Network,
        post_pos: &Position,
        delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        // Progress as the reference's search carries it: the parent's sum, moved
        // by the pieces the move changed, unless a king moved.
        dst.el = src.el;
        dst.el.apply(delta);
        let prog = if delta.king_moved.is_some() {
            net.progress.full(post_pos, &dst.el)
        } else {
            net.progress.step(post_pos, src.prog, delta)
        };
        dst.set_prog(prog, post_pos);
        dst.kh_ok = false;
        let need_main = dst.lam < 256;
        let need_opn = dst.lam > 0;

        dst.main_ok = false;
        if need_main {
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let f = dst.frames[p];
                if src.main_ok && delta.king_moved != Some(persp) {
                    dst.psqt[p] = src.psqt[p];
                    let mut add: [&[i16]; 2] = [&[]; 2];
                    let mut sub: [&[i16]; 2] = [&[]; 2];
                    let (mut na, mut ns) = (0, 0);
                    for it in delta.removed.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        sub[ns] = net.ft_row(r);
                        ns += 1;
                        for (d, &w) in dst.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_sub(w);
                        }
                    }
                    for it in delta.added.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        add[na] = net.ft_row(r);
                        na += 1;
                        for (d, &w) in dst.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_add(w);
                        }
                    }
                    rows_into(&mut dst.ft[p], &src.ft[p], &add[..na], &sub[..ns]);
                } else {
                    let e = &mut cache.main[slot(persp, f)];
                    refresh_entry(
                        e,
                        &mut dst.ft[p],
                        post_pos,
                        persp,
                        f,
                        &net.ft_b,
                        Some(&net.psqt_b),
                        |r| net.ft_row(r),
                        |r| net.psqt_row(r),
                    );
                    dst.psqt[p] = e.psqt;
                }
            }
            dst.main_ok = true;

            // Threat.
            dst.edges.build(post_pos);
            let group = net.bucket_group[dst.bucket as usize];
            dst.threat_group = group;
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let mirror = dst.frames[p].mirror;
                if src.threat_ok && src.threat_group == group && src.frames[p].mirror == mirror {
                    dst.threat[p] = src.threat[p];
                    let acc = &mut dst.threat[p];
                    threat::diff(src.edges.as_slice(), dst.edges.as_slice(), |e, sign| {
                        add_threat_row(
                            acc,
                            net.threat_row(group, threat::row(e, persp, mirror)),
                            sign,
                        )
                    });
                } else {
                    let acc = &mut dst.threat[p];
                    *acc = [0; THREAT_OUT];
                    for &e in dst.edges.as_slice() {
                        add_threat_row(
                            acc,
                            net.threat_row(group, threat::row(e, persp, mirror)),
                            1,
                        );
                    }
                }
            }
            dst.threat_ok = true;
        } else {
            dst.threat_ok = false;
        }

        dst.opn_ok = false;
        if need_opn {
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let f = dst.frames[p];
                let sf = src.frames[p];
                let same_rows =
                    sf.mirror == f.mirror && KB16[sf.kb as usize] == KB16[f.kb as usize];
                if src.opn_ok && same_rows {
                    let mut add: [&[i16]; 2] = [&[]; 2];
                    let mut sub: [&[i16]; 2] = [&[]; 2];
                    let (mut na, mut ns) = (0, 0);
                    for it in delta.removed.iter().flatten() {
                        sub[ns] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        ns += 1;
                    }
                    for it in delta.added.iter().flatten() {
                        add[na] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        na += 1;
                    }
                    rows_into(&mut dst.opn[p], &src.opn[p], &add[..na], &sub[..ns]);
                } else {
                    let e = &mut cache.opn[opn_slot(persp, f)];
                    let base = f.opn_base();
                    let kbm = f.main_base();
                    refresh_entry(
                        e,
                        &mut dst.opn[p],
                        post_pos,
                        persp,
                        f,
                        &net.opn_b,
                        None,
                        |r| net.opn_row(r - kbm + base),
                        |_| &[],
                    );
                }
            }
            dst.opn_ok = true;
        }
    }
}

#[allow(dead_code)]
fn _assert_sizes() {
    let _ = std::mem::size_of::<Accumulator>();
}
