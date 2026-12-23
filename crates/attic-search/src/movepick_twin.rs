use std::cell::RefCell;

use attic_state::{Move, Position};

use super::{
    ExtMove, GOOD_CAPTURE_SEE_DIV, GOOD_QUIET_THRESHOLD, Kind, QUIET_SORT_LIMIT,
    partial_insertion_sort, score_capture, score_evasion, score_quiet,
};
use crate::update::WorkerHistories;

/// The twin's multi-`Vec` scratch.
#[derive(Default)]
struct PickerScratch {
    raw_captures: Vec<Move>,
    raw_quiets: Vec<Move>,
    good_captures: Vec<Move>,
    bad_captures: Vec<Move>,
    good_quiets: Vec<Move>,
    bad_quiets: Vec<Move>,
    scored: Vec<ExtMove>,
}

impl PickerScratch {
    fn clear(&mut self) {
        self.raw_captures.clear();
        self.raw_quiets.clear();
        self.good_captures.clear();
        self.bad_captures.clear();
        self.good_quiets.clear();
        self.bad_quiets.clear();
        self.scored.clear();
    }
}

thread_local! {
    static SCRATCH_POOL: RefCell<Vec<PickerScratch>> = const { RefCell::new(Vec::new()) };
}

fn take_scratch() -> PickerScratch {
    let mut scratch = SCRATCH_POOL
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    scratch.clear();
    scratch
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Tt,
    CaptureInit,
    GoodCapture,
    QuietInit,
    GoodQuiet,
    BadCapture,
    BadQuiet,
    Done,
}

pub(super) struct TwinMovePicker {
    kind: Kind,
    tt: Option<Move>,
    depth: i32,
    ply: i32,
    threshold: i32,
    cont_planes: [usize; 6],
    scratch: PickerScratch,
    skip_quiets: bool,
    stage: Stage,
    idx: usize,
}

impl Drop for TwinMovePicker {
    fn drop(&mut self) {
        let scratch = std::mem::take(&mut self.scratch);
        SCRATCH_POOL.with(|pool| pool.borrow_mut().push(scratch));
    }
}

impl TwinMovePicker {
    pub(super) fn new_qsearch(
        pos: &Position,
        tt_move: Option<Move>,
        cont_planes: [usize; 6],
        all: bool,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
        let mut scratch = take_scratch();
        Self::generate_into(pos, in_check, tt, all, &mut scratch.raw_captures);
        Self::from_parts(
            if in_check {
                Kind::Evasion
            } else {
                Kind::QSearch
            },
            tt,
            0,
            0,
            0,
            cont_planes,
            scratch,
        )
    }

    pub(super) fn new_main_search(
        pos: &Position,
        tt_move: Option<Move>,
        depth: i32,
        ply: i32,
        cont_planes: [usize; 6],
        all: bool,
    ) -> Self {
        let in_check = pos.in_check();
        let tt = tt_move.filter(|&m| m.is_ok() && pos.pseudo_legal(m, all) && pos.is_legal(m));
        let mut scratch = take_scratch();
        if in_check {
            Self::generate_into(pos, true, tt, all, &mut scratch.raw_captures);
            return Self::from_parts(Kind::Evasion, tt, depth, ply, 0, cont_planes, scratch);
        }
        Self::generate_into(pos, false, tt, all, &mut scratch.raw_captures);
        let mut tmp: Vec<ExtMove> = Vec::new();
        pos.generate_quiets(all, &mut tmp);
        scratch.raw_quiets.extend(tmp.into_iter().map(|e| e.mv));
        Self::from_parts(Kind::Main, tt, depth, ply, 0, cont_planes, scratch)
    }

    pub(super) fn new_probcut(
        pos: &Position,
        tt_move: Option<Move>,
        threshold: i32,
        all: bool,
    ) -> Self {
        let is_capture = |m: Move| !m.is_drop() && pos.board().get(m.to_sq()).is_some();
        let tt = tt_move
            .filter(|&m| m.is_ok() && is_capture(m) && pos.pseudo_legal(m, all) && pos.is_legal(m));
        let mut scratch = take_scratch();
        Self::generate_into(pos, false, tt, all, &mut scratch.raw_captures);
        Self::from_parts(Kind::ProbCut, tt, 0, 0, threshold, [0; 6], scratch)
    }

    fn generate_into(
        pos: &Position,
        in_check: bool,
        tt: Option<Move>,
        all: bool,
        out: &mut Vec<Move>,
    ) {
        // The twin keeps its raw list as `Move`, so the generators' extra
        // field is dropped at this boundary.
        let mut tmp: Vec<ExtMove> = Vec::new();
        if in_check {
            pos.generate_evasions(all, &mut tmp);
        } else {
            pos.generate_captures(all, &mut tmp);
        }
        for e in tmp {
            if pos.is_legal(e.mv) && Some(e.mv) != tt {
                out.push(e.mv);
            }
        }
    }

    fn from_parts(
        kind: Kind,
        tt: Option<Move>,
        depth: i32,
        ply: i32,
        threshold: i32,
        cont_planes: [usize; 6],
        scratch: PickerScratch,
    ) -> Self {
        TwinMovePicker {
            kind,
            tt,
            depth,
            ply,
            threshold,
            cont_planes,
            scratch,
            skip_quiets: false,
            stage: Stage::Tt,
            idx: 0,
        }
    }

    fn init_captures(&mut self, pos: &Position, hist: &WorkerHistories) {
        self.scratch.scored.clear();
        for i in 0..self.scratch.raw_captures.len() {
            let m = self.scratch.raw_captures[i];
            let value = if self.kind == Kind::Evasion {
                score_evasion(pos, m, hist, self.cont_planes[0])
            } else {
                let threats = if crate::tune::RIJIN_OR_V10 {
                    crate::rijin::threats(pos).all
                } else {
                    attic_state::Bitboard::EMPTY
                };
                score_capture(pos, m, hist, threats)
            };
            self.scratch.scored.push(ExtMove { mv: m, value });
        }
        partial_insertion_sort(&mut self.scratch.scored, i32::MIN);

        match self.kind {
            Kind::Main => {
                for i in 0..self.scratch.scored.len() {
                    let e = self.scratch.scored[i];
                    if pos.see_ge(e.mv, -e.value / GOOD_CAPTURE_SEE_DIV) {
                        self.scratch.good_captures.push(e.mv);
                    } else {
                        self.scratch.bad_captures.push(e.mv);
                    }
                }
            }
            Kind::ProbCut => {
                for i in 0..self.scratch.scored.len() {
                    let e = self.scratch.scored[i];
                    if pos.see_ge(e.mv, self.threshold) {
                        self.scratch.good_captures.push(e.mv);
                    }
                }
            }
            Kind::QSearch | Kind::Evasion => {
                for i in 0..self.scratch.scored.len() {
                    let mv = self.scratch.scored[i].mv;
                    self.scratch.good_captures.push(mv);
                }
            }
        }
    }

    fn init_quiets(&mut self, pos: &Position, hist: &WorkerHistories) {
        self.scratch.scored.clear();
        let check_squares = pos.check_squares();
        for i in 0..self.scratch.raw_quiets.len() {
            let m = self.scratch.raw_quiets[i];
            let value = score_quiet(pos, m, self.ply, hist, self.cont_planes, &check_squares);
            self.scratch.scored.push(ExtMove { mv: m, value });
        }
        partial_insertion_sort(&mut self.scratch.scored, QUIET_SORT_LIMIT * self.depth);
        for i in 0..self.scratch.scored.len() {
            let e = self.scratch.scored[i];
            if e.value > GOOD_QUIET_THRESHOLD {
                self.scratch.good_quiets.push(e.mv);
            } else {
                self.scratch.bad_quiets.push(e.mv);
            }
        }
    }

    pub(super) fn next_move(&mut self, pos: &Position, hist: &WorkerHistories) -> Option<Move> {
        loop {
            match self.stage {
                Stage::Tt => {
                    self.stage = Stage::CaptureInit;
                    if let Some(m) = self.tt {
                        return Some(m);
                    }
                }
                Stage::CaptureInit => {
                    self.init_captures(pos, hist);
                    self.stage = Stage::GoodCapture;
                    self.idx = 0;
                }
                Stage::GoodCapture => {
                    if let Some(&m) = self.scratch.good_captures.get(self.idx) {
                        self.idx += 1;
                        return Some(m);
                    }
                    self.stage = Stage::QuietInit;
                    self.idx = 0;
                }
                Stage::QuietInit => {
                    if self.kind == Kind::Main && !self.skip_quiets {
                        self.init_quiets(pos, hist);
                    }
                    self.stage = Stage::GoodQuiet;
                    self.idx = 0;
                }
                Stage::GoodQuiet => {
                    if self.skip_quiets {
                        self.stage = Stage::BadCapture;
                        self.idx = 0;
                        continue;
                    }
                    while let Some(&m) = self.scratch.good_quiets.get(self.idx) {
                        self.idx += 1;
                        if Some(m) != self.tt && pos.is_legal(m) {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::BadCapture;
                    self.idx = 0;
                }
                Stage::BadCapture => {
                    if let Some(&m) = self.scratch.bad_captures.get(self.idx) {
                        self.idx += 1;
                        return Some(m);
                    }
                    self.stage = Stage::BadQuiet;
                    self.idx = 0;
                }
                Stage::BadQuiet => {
                    if self.skip_quiets {
                        self.stage = Stage::Done;
                        continue;
                    }
                    while let Some(&m) = self.scratch.bad_quiets.get(self.idx) {
                        self.idx += 1;
                        if Some(m) != self.tt && pos.is_legal(m) {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }

    pub(super) fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
    }
}
