use super::params::{self, get};
#[allow(unused_imports)]
use super::*;
use attic_state::{Color, Position};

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

pub(super) fn per_node_fv(bucket: usize) -> i32 {
    let b = get(&params::FV_SCALE_B[bucket]);
    if b > 0 {
        b
    } else {
        effective_fv_scale(BUCKET_CENTRES[bucket])
    }
}

/// The scale an evaluation of a position with this progress and bucket divides by.
#[inline]
pub(super) fn eff_fv(prog: f32, bucket: usize) -> i32 {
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
