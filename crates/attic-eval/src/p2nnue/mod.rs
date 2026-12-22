//! p2shogi v9's evaluation (`p2nnue_halfkahm_1024_15_32_opn_kh`), reproduced
//! exactly.
//!
//! Four files from `EvalDir`:
//!
//! * `nn.bin`, the main network: `HalfKA_hm(Friend)` into a 1024x2 transformer
//!   (stored at `254 * 8`), with PSQT and the threat features (216,720 rows of 64
//!   columns, added to the first 32 columns of each half), eight layer stacks of
//!   `16 <- 1024`, `64 <- 30`, `1 <- 64`, picked by game progress;
//! * `opn.bin`, the opening network: `HalfKA_hmK16` into 2048x2, eight heads of
//!   `16 <- 2048`, `32 <- 30`, `1 <- 32`, which alone decides every position whose
//!   progress is below `OPN_ProgHi` (in buckets 0 and 1);
//! * `kh.bin`, rows added to the threat accumulator from the squares around the
//!   kings and the hanging pieces (see [`kh`]);
//! * `progress.bin`, the game-progress coefficients (see [`progress`]).
//!
//! The output is `raw / eff_fv`, where `eff_fv` follows progress between
//! `FV_SCALE_OPENING` (26) and `FV_SCALE` (28). During a search it is fixed at the
//! root's value for the whole search ([`search_begin`]); outside one each position
//! uses its own.
//!
//! This is the compile-time configuration p2shogi v9 ships, and nothing else:
//! the reference's other architectures, heads and experiments are left out. The
//! defines it was built with change how the reference computes, never what: the
//! lazy threat accumulator, the piecewise catch-up and the sparse first layer are
//! all exact. They are reproduced here by what they compute, and the search uses
//! the same three ideas for speed (see [`lazy`] and [`fc0`]), each of which gives
//! the eager, dense value bit for bit.
//!
//! Ported from `source/eval/p2nnue/` of p2shogi v9.

mod accumulator;
mod fc0;
mod features;
mod forward;
mod kh;
mod lazy;
mod net;
pub mod params;
mod progress;
mod reader;
mod synthetic;
#[cfg(test)]
mod tests;
mod threat;

use std::path::Path;

use attic_state::{Color, Position};

pub use accumulator::{Accumulator, FinnyCache, MoveDelta, PerspectiveDelta};
use fc0::{NNZ_SLACK, transform_nnz_uninit};
use forward::{propagate_main, propagate_opn};
use net::{BUCKETS, FT, HALF, OPN_HALF, OPN_W};
use params::get;
pub use progress::EvalList;
#[doc(hidden)]
pub use synthetic::synthetic_network;
use threat::THREAT_OUT;

use crate::types::NnueError;

/// A loaded p2shogi network: the main network, the opening network, the KH rows and
/// the progress coefficients.
pub struct P2Network {
    tables: net::Tables,
    ft_b: crate::aligned::Aligned64<i16>,
    psqt_b: [i32; BUCKETS],
    bucket_group: [u8; BUCKETS],
    stacks: Vec<net::Stack>,
    opn_b: crate::aligned::Aligned64<i16>,
    opn_heads: Vec<net::OpnHead>,
    kh: kh::Kh,
    progress: progress::Progress,
    arch: String,
}

impl std::fmt::Debug for P2Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("P2Network")
            .field("arch", &self.arch)
            .finish_non_exhaustive()
    }
}

impl P2Network {
    #[inline(always)]
    fn ft_row(&self, r: usize) -> &[i16] {
        &self.tables.ft_w_view[r * FT..(r + 1) * FT]
    }

    #[inline(always)]
    fn psqt_row(&self, r: usize) -> &[i32] {
        &self.tables.psqt_w_view[r * BUCKETS..(r + 1) * BUCKETS]
    }

    #[inline(always)]
    fn opn_row(&self, r: usize) -> &[i16] {
        &self.tables.opn_w_view[r * OPN_W..(r + 1) * OPN_W]
    }

    #[inline(always)]
    fn threat_row(&self, group: u8, r: usize) -> &[i8] {
        let base = (group as usize * threat::THREAT_DIM + r) * THREAT_OUT;
        &self.tables.threat_w_view[base..base + THREAT_OUT]
    }

    /// A deep copy with freshly allocated storage.
    pub fn replicate(&self) -> Self {
        P2Network {
            tables: self.tables.replicate(),
            ft_b: crate::aligned::Aligned64::from_slice(&self.ft_b),
            psqt_b: self.psqt_b,
            bucket_group: self.bucket_group,
            stacks: self
                .stacks
                .iter()
                .map(|s| net::Stack {
                    b0: s.b0,
                    w0: crate::aligned::Aligned64::from_slice(&s.w0),
                    b1: s.b1,
                    w1: crate::aligned::Aligned64::from_slice(&s.w1),
                    b2: s.b2,
                    w2: s.w2,
                    w0_pairs: crate::aligned::Aligned64::from_slice(&s.w0_pairs),
                    w1_pairs: crate::aligned::Aligned64::from_slice(&s.w1_pairs),
                })
                .collect(),
            opn_b: crate::aligned::Aligned64::from_slice(&self.opn_b),
            opn_heads: self
                .opn_heads
                .iter()
                .map(|h| net::OpnHead {
                    b0: h.b0,
                    w0: crate::aligned::Aligned64::from_slice(&h.w0),
                    b1: h.b1,
                    w1: crate::aligned::Aligned64::from_slice(&h.w1),
                    b2: h.b2,
                    w2: h.w2,
                    w0_pairs: crate::aligned::Aligned64::from_slice(&h.w0_pairs),
                    w1_pairs: crate::aligned::Aligned64::from_slice(&h.w1_pairs),
                })
                .collect(),
            kh: self.kh.replicate(),
            progress: self.progress.replicate(),
            arch: self.arch.clone(),
        }
    }

    /// The main network's architecture string, as the file spells it.
    pub fn architecture(&self) -> &str {
        &self.arch
    }
}

/// Load the four files from the directory `nn_bin` is in (`nn_bin` itself, and
/// `opn.bin`, `kh.bin` and `progress.bin` beside it). Any of them missing or
/// malformed fails the load: the reference stops rather than run without one.
pub fn load_network(nn_bin: &Path) -> Result<P2Network, NnueError> {
    let dir = nn_bin.parent().unwrap_or(Path::new("."));
    let l = net::load(nn_bin, &dir.join("opn.bin"))?;
    let kh = kh::Kh::load(&dir.join("kh.bin"))?;
    let progress = progress::Progress::load(&dir.join("progress.bin"))?;
    threat::init();
    Ok(P2Network {
        tables: l.tables,
        ft_b: l.ft_b,
        psqt_b: l.psqt_b,
        bucket_group: l.bucket_group,
        stacks: l.stacks,
        opn_b: l.opn_b,
        opn_heads: l.opn_heads,
        kh,
        progress,
        arch: format!("{} | {}", l.arch, l.opn_arch),
    })
}

/// [`load_network`], with the empty warning list the driver prints before `readyok`.
pub fn load_network_with_warnings(path: &Path) -> Result<(P2Network, Vec<String>), NnueError> {
    Ok((load_network(path)?, Vec::new()))
}

// ---------------------------------------------------------------------------
// The game's piece slots
// ---------------------------------------------------------------------------

/// The piece slots of the position the USI layer last set up, keyed by its
/// position key: YaneuraOu numbers its pieces when it parses the `position`
/// command and moves them with the game, and the order is part of the progress
/// sum's rounding.
static ROOT_LIST: std::sync::Mutex<Option<(u64, EvalList)>> = std::sync::Mutex::new(None);

/// Register the piece slots of the game `setup` followed by `moves` leads to.
pub fn set_game(setup: &Position, moves: &[attic_state::Move]) {
    let mut pos = setup.clone();
    let mut el = EvalList::from_position(&pos, None);
    for &m in moves {
        let d = MoveDelta::from_move(&pos, m);
        el.apply(&d);
        pos.do_move(m);
    }
    *ROOT_LIST.lock().unwrap_or_else(|e| e.into_inner()) = Some((pos.key(), el));
}

fn root_list(pos: &Position) -> Option<EvalList> {
    match *ROOT_LIST.lock().unwrap_or_else(|e| e.into_inner()) {
        Some((key, el)) if key == pos.key() => Some(el),
        _ => None,
    }
}

/// [`evaluate_with`] of an accumulator built from scratch but carrying `acc`'s
/// progress sum: what `acc` must evaluate to if its incremental parts are right.
/// (The sum itself is path-dependent by design; see [`progress`].)
pub fn evaluate_refreshed(net: &P2Network, acc: &Accumulator, pos: &Position) -> i32 {
    let mut full = Accumulator::new();
    full.refresh(net, pos);
    full.set_prog(acc.prog, pos);
    evaluate_with(net, &full, pos)
}

// ---------------------------------------------------------------------------
// Scales
// ---------------------------------------------------------------------------

#[inline]
fn lerp_round(a: i32, b: i32, t: f32) -> i32 {
    let v = a as f32 + t * (b as f32 - a as f32);
    (v + 0.5) as i32
}

#[inline]
fn fv_seg(a: i32, b: i32, x: f32, x0: f32, x1: f32) -> i32 {
    if x1 <= x0 {
        return if x >= x1 { b } else { a };
    }
    let t = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
    lerp_round(a, b, t)
}

/// `FV_SCALE` at a progress sum: `FV_SCALE_OPENING` to `FV_SCALE` over
/// `[PROG_LO, PROG_HI]`, then to `FV_SCALE_ENDGAME` over `[PROG_HI, PROG_END]`
/// (all three `/ 100`). A zero opening or endgame value follows `FV_SCALE`.
pub fn effective_fv_scale(prog: f32) -> i32 {
    let mid = crate::scale::fv_scale();
    let o = get(&params::FV_SCALE_OPENING);
    let e = get(&params::FV_SCALE_ENDGAME);
    let open = if o > 0 { o } else { mid };
    let end = if e > 0 { e } else { mid };
    if open == mid && mid == end {
        return mid;
    }
    let lo = get(&params::FV_SCALE_PROG_LO) as f32 * 0.01;
    let hi = get(&params::FV_SCALE_PROG_HI) as f32 * 0.01;
    let ed = get(&params::FV_SCALE_PROG_END) as f32 * 0.01;
    let eff = if prog <= hi {
        fv_seg(open, mid, prog, lo, hi)
    } else {
        fv_seg(mid, end, prog, hi, ed)
    };
    eff.max(1)
}

/// The progress `t` LMR and capture futility interpolate with: `0` at `PROG_LO`,
/// `1` at `PROG_HI`.
pub fn progress_t(prog: f32) -> f32 {
    let lo = get(&params::FV_SCALE_PROG_LO) as f32 * 0.01;
    let hi = get(&params::FV_SCALE_PROG_HI) as f32 * 0.01;
    if hi <= lo {
        return if prog >= hi { 1.0 } else { 0.0 };
    }
    ((prog - lo) / (hi - lo)).clamp(0.0, 1.0)
}

/// The bucket centres `FV_SCALE_PER_NODE` evaluates the interpolation at:
/// `logit((b + 0.5) / 8)`.
const BUCKET_CENTRES: [f32; 8] = [
    -2.708_050_2,
    -1.466_337_1,
    -0.794_929_9,
    -0.251_314_4,
    0.251_314_4,
    0.794_929_9,
    1.466_337_1,
    2.708_050_2,
];

fn per_node_fv(bucket: usize) -> i32 {
    let b = get(&params::FV_SCALE_B[bucket]);
    if b > 0 {
        b
    } else {
        effective_fv_scale(BUCKET_CENTRES[bucket])
    }
}

/// The scale an evaluation of a position with this progress and bucket divides by.
#[inline]
fn eff_fv(prog: f32, bucket: usize) -> i32 {
    if params::FV_SCALE_PER_NODE.load(std::sync::atomic::Ordering::Relaxed) {
        return per_node_fv(bucket);
    }
    let root = params::ROOT_EFF_FV_LOCAL.with(std::cell::Cell::get);
    if root > 0 {
        root
    } else {
        effective_fv_scale(prog)
    }
}

/// What the search's root fixes for one `go`: the scale every evaluation divides
/// by, and the LMR table coefficient.
#[derive(Clone, Copy, Debug)]
pub struct RootSettings {
    pub eff_fv: i32,
    /// The coefficient the LMR table is built with, interpolated by progress
    /// between the opening one (2763) and the middle-game one (2762).
    pub lmr_coeff: i32,
}

/// The opening LMR table coefficient (`SPSA_LMR_TABLE_COEFF_OPENING`).
pub const LMR_COEFF_OPENING: i32 = 2763;
/// The middle-game one (`SPSA_LMR_TABLE_COEFF`).
pub const LMR_COEFF: i32 = 2762;

/// The result of the previous search, for `P2_SENTE_TABLE_SWITCH_CP`: whether it
/// is valid, the root's colour and ply, and its displayed score (mates as
/// `±1,000,000`).
static PREV_ROOT: std::sync::Mutex<Option<(Color, u16, i32)>> = std::sync::Mutex::new(None);

/// What a displayed mate score is recorded as.
pub const PREV_MATE_CP: i32 = 1_000_000;

/// Record the root result of the search that just ended (`p2_note_root_result`):
/// `cp` is the displayed score, `None` when there was none to record.
pub fn note_root_result(root: &Position, cp: Option<i32>) {
    *PREV_ROOT.lock().expect("not poisoned") = cp.map(|cp| (root.side_to_move(), root.ply(), cp));
}

/// Forget it (`isready`).
pub fn root_result_reset() {
    *PREV_ROOT.lock().expect("not poisoned") = None;
}

/// Fix what the search that starts at `root` holds constant (`p2_search_begin`):
/// the bucket-offset table, by the root's colour (and, for White, by how the
/// previous search of the same game ended), and the scale.
pub fn search_begin(net: &P2Network, root: &Position) -> RootSettings {
    let rc = root.side_to_move();
    let mut sente = rc == Color::Black;
    let switch = get(&params::SENTE_TABLE_SWITCH_CP);
    if switch > 0
        && rc == Color::White
        && let Some((pc, pply, pcp)) = *PREV_ROOT.lock().expect("not poisoned")
    {
        let dply = i32::from(root.ply()) - i32::from(pply);
        if pc == rc && (dply == 2 || dply == 0) && pcp >= switch {
            sente = true;
        }
    }
    select_offset_table(sente);

    let el = root_list(root).unwrap_or_else(|| EvalList::from_position(root, None));
    let prog = net.progress.full(root, &el);
    let bucket = progress::bucket(prog);
    let mut fv = effective_fv_scale(prog);
    let b = get(&params::FV_SCALE_B[bucket]);
    if (0..BUCKETS).any(|k| get(&params::FV_SCALE_B[k]) > 0) && b > 0 {
        fv = b;
    }
    params::ROOT_EFF_FV_LOCAL.with(|c| c.set(fv));
    let endgame = get(&params::FV_SCALE_ENDGAME);
    let endgame_eval = get(&params::FV_SCALE_ENDGAME_EVAL);
    if endgame > 0 && endgame_eval < 32000 && evaluate(net, root) >= endgame_eval {
        fv = endgame;
    }
    if params::FV_SCALE_PER_NODE.load(std::sync::atomic::Ordering::Relaxed) {
        fv = per_node_fv(bucket);
    }
    params::ROOT_EFF_FV_LOCAL.with(|c| c.set(fv));
    params::ROOT_EFF_FV.store(fv, std::sync::atomic::Ordering::Relaxed);
    let lmr_coeff = if LMR_COEFF_OPENING == LMR_COEFF {
        LMR_COEFF
    } else {
        lerp_round(LMR_COEFF_OPENING, LMR_COEFF, progress_t(prog))
    };
    RootSettings {
        eff_fv: fv,
        lmr_coeff,
    }
}

/// Choose the bucket-offset table: Black's (`sente`) or White's. The search
/// chooses by its root (see [`search_begin`]); the `eval` command by the position's
/// side to move.
pub fn select_offset_table(sente: bool) {
    params::OFFSET_USE_SENTE.with(|c| c.set(sente));
}

/// Forget this thread's root scale, so that an evaluation outside a search uses
/// its own. `ROOT_EFF_FV` is left intact for the USI layer's post-search display
/// rescaling (`display_cp`) and `note_root_result`.
pub fn search_end() {
    params::ROOT_EFF_FV_LOCAL.with(|c| c.set(0));
}

/// A centipawn score as the reference prints it: rescaled from the root's scale to
/// `FV_SCALE_DISPLAY`, rounded half away from zero.
pub fn display_cp(cp: i32, root_eff_fv: i32) -> i32 {
    let disp = get(&params::FV_SCALE_DISPLAY);
    if disp <= 0 || root_eff_fv <= 0 {
        return cp;
    }
    let num = i64::from(cp) * i64::from(root_eff_fv);
    let d = i64::from(disp);
    (if num >= 0 {
        (num + d / 2) / d
    } else {
        (num - d / 2) / d
    }) as i32
}

// ---------------------------------------------------------------------------
// The opening network's share
// ---------------------------------------------------------------------------

/// λ, the opening network's share in 256ths, for a position in progress bucket
/// `bucket` with progress sum `prog`.
#[inline]
pub(super) fn opn_lambda(bucket: usize, prog: f32) -> i32 {
    let lam_max = get(&params::OPN_LAMBDA_MAX);
    if bucket >= 2 || lam_max <= 0 {
        return 0;
    }
    let phi = get(&params::OPN_PROG_HI) as f32 / 1000.0;
    let width = get(&params::OPN_PROG_WIDTH);
    let lam = if width == 0 {
        if prog < phi { 256 } else { 0 }
    } else {
        let inv = 256.0 / (width as f32 / 1000.0);
        let x = (phi - prog) * inv + 0.5;
        if x <= 0.0 {
            0
        } else if x >= 256.0 {
            256
        } else {
            x as i32
        }
    };
    (lam * lam_max) >> 8
}

#[inline]
fn opn_calibrate(raw: i32, bucket: usize, eff_fv: i32) -> i32 {
    let scale = if bucket < 1 {
        get(&params::OPN_SCALE0)
    } else {
        get(&params::OPN_SCALE1)
    };
    ((i64::from(raw) * i64::from(scale)) >> 10) as i32 + get(&params::OPN_OFFSET) * eff_fv
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Every intermediate of one evaluation, as the reference's `eval` command prints them.
#[derive(Clone, Copy, Debug, Default)]
pub struct Breakdown {
    pub bucket: usize,
    pub prog: f32,
    pub eff_fv: i32,
    pub main_raw: i32,
    pub psqt: i32,
    pub raw_total: i32,
    pub opn_raw: i32,
    pub opn_cal: i32,
    pub lam: i32,
    pub blend_total: i32,
    pub cp: i32,
}

#[cfg(test)]
#[repr(C, align(64))]
struct AlignedI16<const N: usize>([i16; N]);

#[repr(C, align(64))]
struct AlignedUninitI16<const N: usize>([std::mem::MaybeUninit<i16>; N]);

#[inline(always)]
pub(super) fn add_kh_row(acc: &mut [i16; threat::THREAT_OUT], row: &[i16]) {
    assert!(row.len() >= threat::THREAT_OUT);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; both buffers hold 64 `i16`s.
    unsafe {
        use std::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        for k in (0..threat::THREAT_OUT).step_by(16) {
            let a = _mm256_loadu_si256(ap.add(k) as *const __m256i);
            let r = _mm256_loadu_si256(rp.add(k) as *const __m256i);
            _mm256_storeu_si256(ap.add(k) as *mut __m256i, _mm256_add_epi16(a, r));
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for (a, &w) in acc.iter_mut().zip(row.iter()) {
        *a = a.wrapping_add(w);
    }
}

fn opn_raw(net: &P2Network, acc: &Accumulator, stm: Color, bucket: usize) -> i32 {
    let mut tr = AlignedUninitI16([const { std::mem::MaybeUninit::<i16>::uninit() }; OPN_W]);
    let mut nnz = [const { std::mem::MaybeUninit::<u16>::uninit() }; OPN_W / 2 + NNZ_SLACK];
    let (s, n) = (stm.index(), stm.flip().index());
    let len = transform_nnz_uninit(&acc.opn[s], None, &mut tr.0[..OPN_HALF], &mut nnz, 0, 0);
    let half_pairs = (OPN_HALF / 2) as u16;
    let len = transform_nnz_uninit(
        &acc.opn[n],
        None,
        &mut tr.0[OPN_HALF..],
        &mut nnz,
        len,
        half_pairs,
    );
    // SAFETY: both halves of `tr.0` and `nnz[..len]` were fully initialised by
    // `transform_nnz_uninit`, and every listed pair is below `OPN_W / 2`.
    unsafe {
        let tr_init: &[i16; OPN_W] = &*tr.0.as_ptr().cast();
        let nnz_init = std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len);
        propagate_opn(&net.opn_heads[bucket], tr_init, nnz_init)
    }
}

fn main_raw(net: &P2Network, acc: &Accumulator, pos: &Position, stm: Color) -> (i32, i32) {
    let (s, n) = (stm.index(), stm.flip().index());
    let bucket = acc.bucket as usize;
    let mut thr_buf;
    let thr: &[[i16; threat::THREAT_OUT]; 2] = if acc.kh_ok {
        &acc.kh_thr
    } else if net.kh.active() {
        thr_buf = [acc.threat[0], acc.threat[1]];
        let mut feats = [[0u16; kh::MAX_FEATURES]; 2];
        let mut count = [0usize; 2];
        net.kh.features(pos, &mut feats, &mut count);
        for p in 0..2 {
            for &f in &feats[p][..count[p]] {
                add_kh_row(&mut thr_buf[p], net.kh.row(f));
            }
        }
        &thr_buf
    } else {
        &acc.threat
    };
    let mut tr = AlignedUninitI16([const { std::mem::MaybeUninit::<i16>::uninit() }; FT]);
    let mut nnz = [const { std::mem::MaybeUninit::<u16>::uninit() }; FT / 2 + NNZ_SLACK];
    let len = transform_nnz_uninit(&acc.ft[s], Some(&thr[s]), &mut tr.0[..HALF], &mut nnz, 0, 0);
    let half_pairs = (HALF / 2) as u16;
    let len = transform_nnz_uninit(
        &acc.ft[n],
        Some(&thr[n]),
        &mut tr.0[HALF..],
        &mut nnz,
        len,
        half_pairs,
    );
    // SAFETY: both halves of `tr.0` and `nnz[..len]` were fully initialised by
    // `transform_nnz_uninit`, and every listed pair is below `FT / 2`.
    let raw = unsafe {
        let tr_init: &[i16; FT] = &*tr.0.as_ptr().cast();
        let nnz_init = std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len);
        propagate_main(&net.stacks[bucket], tr_init, nnz_init)
    };
    let psqt = acc.psqt[s][bucket].wrapping_sub(acc.psqt[n][bucket]) / 2;
    (raw, psqt)
}

/// Evaluate from a complete accumulator, filling every intermediate (the main and
/// the opening network both, whatever λ is).
pub fn breakdown(net: &P2Network, acc: &Accumulator, pos: &Position) -> Breakdown {
    debug_assert!(acc.main_ok && acc.threat_ok && acc.opn_ok);
    let stm = pos.side_to_move();
    let bucket = acc.bucket as usize;
    let fv = eff_fv(acc.prog, bucket);
    let (m, psqt) = main_raw(net, acc, pos, stm);
    let mut raw_total = m.wrapping_add(psqt);
    raw_total = raw_total.wrapping_add(params::bucket_offset(bucket) * fv);
    let lam = acc.lam as i32;
    let o = opn_raw(net, acc, stm, bucket);
    let cal = opn_calibrate(o, bucket, fv);
    let blend = if lam > 0 {
        let d = i64::from(cal) - i64::from(raw_total);
        (i64::from(raw_total) + ((d * i64::from(lam)) >> 8)) as i32
    } else {
        raw_total
    };
    Breakdown {
        bucket,
        prog: acc.prog,
        eff_fv: fv,
        main_raw: m,
        psqt,
        raw_total,
        opn_raw: o,
        opn_cal: cal,
        lam,
        blend_total: blend,
        cp: if fv > 0 { blend / fv } else { 0 },
    }
}

/// The static evaluation of `pos`, from the side to move, built from scratch.
pub fn evaluate(net: &P2Network, pos: &Position) -> i32 {
    let mut acc = Accumulator::new();
    acc.refresh_needed(net, pos);
    evaluate_with(net, &acc, pos)
}

/// The static evaluation of `pos` from its accumulator.
#[inline]
pub fn evaluate_with(net: &P2Network, acc: &Accumulator, pos: &Position) -> i32 {
    debug_assert!(acc.is_materialized_for(i32::from(acc.lam)));
    let stm = pos.side_to_move();
    let bucket = acc.bucket as usize;
    let fv = eff_fv(acc.prog, bucket);
    if fv <= 0 {
        return 0;
    }
    let lam = acc.lam as i32;
    if lam == 256 {
        let cal = opn_calibrate(opn_raw(net, acc, stm, bucket), bucket, fv);
        return cal / fv;
    }
    let (m, psqt) = main_raw(net, acc, pos, stm);
    let mut raw_total = m.wrapping_add(psqt);
    raw_total = raw_total.wrapping_add(params::bucket_offset(bucket) * fv);
    if lam > 0 {
        let cal = opn_calibrate(opn_raw(net, acc, stm, bucket), bucket, fv);
        let d = i64::from(cal) - i64::from(raw_total);
        raw_total = (i64::from(raw_total) + ((d * i64::from(lam)) >> 8)) as i32;
    }
    raw_total / fv
}

/// The progress bucket (= layer stack) of `pos`.
pub fn layer_stack_index(net: &P2Network, pos: &Position) -> usize {
    progress::bucket(net.progress.sum(pos))
}

/// The progress sum of `pos`.
pub fn progress_sum(net: &P2Network, pos: &Position) -> f32 {
    net.progress.sum(pos)
}
