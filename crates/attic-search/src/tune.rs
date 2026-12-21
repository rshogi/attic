//! The search's tuned constants, as one table per engine the build can be.
//!
//! The search is written once, against [`T`]. Every number in it that an engine
//! tunes, and every place where p2shogi v9 computes something differently from
//! YaneuraOu 9.96, reads a field of this table, which is a `const`: the compiler
//! folds each read to its literal and drops the arm a flag does not take, so a
//! build is the code it would be with the numbers written in place.
//!
//! [`YO996`] is YaneuraOu 9.96 (`yaneuraou-search.cpp`, `movepick.cpp`), the
//! default table. [`V10`] selects 10.00beta at 78b7d6e7. [`RIJIN`] is Rijin 1.0 (BulletOu's SPSA constants over 9.96).
//! [`P2V9`] is p2shogi v9: the `SPSA::*` values its `spsa_params.h` and the
//! `release_defaults` table in `p2nnue.cpp` give it, and the 9.40-shaped
//! formulas its search was tuned in (it is a fork of YaneuraOu 9.40), where
//! those differ from 9.96's. A field's comment names the reference's spelling
//! of it.

/// One engine's search constants.
pub(crate) struct Tune {
    // ---- Late-move reduction table and `reduction()` ----
    /// `reductions[i] = int(COEFF / 128.0 * ln(i))`. p2shogi recomputes the table
    /// at every root from progress (`p2_root_lmr_coeff`); this is the fallback.
    pub lmr_table_coeff: i32,
    /// `- delta * MULT / rootDelta`; 0 drops the term (9.96 has none).
    pub reduction_delta_mult: i32,
    pub reduction_noimproving: i32,
    pub reduction_base: i32,
    /// `if (PvNode) r -= ..` (9.96 only).
    pub lmr_pv_sub: i32,
    /// `if (ss->ttPv) r += ..` before pruning.
    pub lmr_ttpv_add: i32,

    // ---- TT cutoff ----
    /// `(cutNode == (ttValue >= beta) || depth > N)`.
    pub tt_cut_depth: i32,
    /// `min(MULT * depth - OFF, MAX)`.
    pub tt_quiet_bonus: (i32, i32, i32),
    pub tt_prev_conthist_malus: i32,
    /// 9.96: at depth >= 7 the cutoff is taken only if the TT entry after the TT
    /// move agrees; 9.40 takes it outright.
    pub tt_cut_verify: bool,

    // ---- Mate in one ----
    /// 9.96 probes every non-root node without a TT hit; p2shogi only PV nodes at
    /// depth >= 6 from ply 30 (`rust alpha_beta.rs`).
    pub mate1_pv_only: bool,
    /// Re-evaluate a PV node's static evaluation on a TT hit (`P2PvReeval`).
    pub pv_reeval: bool,
    /// 9.40 stores a one-ply mate's score in the TT as it is, without
    /// `value_to_tt`'s ply adjustment (search and quiescence alike); 9.96
    /// adjusts it.
    pub mate1_tt_raw: bool,

    // ---- Correction history ----
    /// `PCV * pcv + MICV * micv + NONPAWN * (wnpcv + bnpcv) + cntcv`.
    pub corr_pcv: i32,
    pub corr_micv: i32,
    pub corr_nonpawn: i32,
    /// `cntcv = C24 * ((ss-2) + (ss-4)) + C6 * (ss-6)`, or `NONE` when the
    /// previous move is not ok.
    pub corr_cnt24: i32,
    pub corr_cnt6: i32,
    pub corr_cnt_none: i32,
    /// `update_correction_history`: `bonus * X / 128` for each channel.
    pub corr_upd_minor: i32,
    pub corr_upd_nonpawn: i32,
    pub corr_upd_c2: i32,
    pub corr_upd_c4: i32,
    pub corr_upd_c6: i32,
    /// After the move loop: `bestValue - staticEval) * depth * (best ? B : N) / 128`,
    /// then `SCALE * bonus / 1024`.
    pub corr_end_best: i32,
    pub corr_end_nobest: i32,
    pub corr_end_scale: i32,

    // ---- Static-eval difference history ----
    pub evaldiff_lo: i32,
    pub evaldiff_hi: i32,
    pub evaldiff_offset: i32,
    pub evaldiff_main: i32,
    pub evaldiff_pawn: i32,

    /// `priorReduction >= 2 && ss->staticEval + (ss-1)->staticEval > X`.
    pub hindsight_sum: i32,

    // ---- Razoring ----
    /// 9.96: `allNode && eval < alpha - 342 * depth`. 9.40 (p2shogi):
    /// `!PvNode && eval < alpha - BASE - DEPTH2 * depth^2`, and not where the
    /// kings' neighbourhoods are contested (`P2Volm >= RAZV_VMIN`).
    pub razor_v940: bool,
    pub razor_depth: i32,
    pub razor_base: i32,
    pub razor_depth2: i32,
    pub razv_vmin: i32,

    // ---- Futility ----
    /// 9.40: `mult = BASE - TT_BONUS * !ttHit`, constant in depth; 9.96:
    /// `min(BASE + SLOPE * depth, MAX) - TT_BONUS * !ttHit`.
    pub futility_v940: bool,
    pub futility_v996_mult: (i32, i32, i32),
    pub futility_base: i32,
    pub futility_tt_bonus: i32,
    pub futility_improving: i32,
    pub futility_opp_worsening: i32,
    pub futility_corr_div: i32,
    pub futility_depth_lt: i32,
    /// 9.96: `(W * beta + (1024 - W) * eval) / 1024`.
    pub futility_beta_weight: i32,

    // ---- Null move ----
    pub nmp_depth_mult: i32,
    pub nmp_improving: i32,
    pub nmp_offset: i32,
    /// 9.96's `beta >= nmp_min_beta` guard (9.40 uses `!is_loss(beta)`).
    pub nmp_min_beta: i32,
    /// 9.96's `50 * priorNMPFailHigh` bonus and `beta >= nmp_min_beta` guard;
    /// 9.40 guards with `!is_loss(beta)` instead.
    pub nmp_v996_extras: bool,
    /// `R = BASE + depth / DIV`; 9.96 also adds `(staticEval - beta) / 256` and
    /// takes one off on odd threads.
    pub nmp_r_base: i32,
    pub nmp_r_div: i32,

    // ---- Internal iterative reduction and ProbCut ----
    pub iir_min_depth: i32,
    /// IIR only when `priorReduction <= MAX`; `None` for no such condition (9.96).
    pub iir_prior_reduction_max: Option<i32>,
    pub probcut_margin: i32,
    pub probcut_improving: i32,
    /// `probCutDepth = depth - SUB` (9.40); 9.96 subtracts `improving ? 5 : 3`.
    pub probcut_depth_sub: Option<i32>,
    pub small_probcut_margin: i32,

    // ---- Shallow-depth pruning ----
    pub capfut_lmrdepth_lt: i32,
    pub capfut_base: i32,
    pub capfut_lmrdepth: i32,
    pub capfut_capthist: i32,
    pub capsee_depth: i32,
    pub capsee_hist: i32,
    /// `max(margin, 0)` (9.40).
    pub capsee_clamp: bool,
    pub conthist_prune: i32,
    pub conthist_main: i32,
    /// `lmrDepth += history / DIV` (9.40, constant) or `/ lmr_divisor(depth)` (9.96, `None`).
    pub lmrdepth_div: Option<i32>,
    /// `lmr_divisor(depth) = BASE + 7 * (min(depth, 16) - 8)^2`.
    pub lmr_divisor_base: i32,
    /// `staticEval + BASE + NOBEST * !bestMove + LMR * lmrDepth + ALPHA * (staticEval > alpha)`.
    pub quietfut_base: i32,
    pub quietfut_nobest: i32,
    pub quietfut_lmr: i32,
    pub quietfut_alpha: i32,
    pub quietfut_lmrdepth_lt: i32,
    pub see_quiet: i32,

    // ---- Singular extension ----
    pub se_beta_base: i32,
    pub se_beta_ttpv: i32,
    pub se_beta_div: i32,
    pub se_corr_div: i32,
    pub se_double_base: i32,
    pub se_double_pv: i32,
    pub se_double_nottc: i32,
    pub se_double_ttmh: i32,
    pub se_double_ttmh_div: i32,
    pub se_double_ply: i32,
    pub se_triple_base: i32,
    pub se_triple_pv: i32,
    pub se_triple_nottc: i32,
    pub se_triple_ttpv: i32,
    pub se_triple_ply: i32,
    /// Multi-cut: `ttMoveHistory << max(A - B * depth, MIN)`.
    pub se_multicut_ttmh: (i32, i32, i32),
    /// 9.96: multi-cut also corrects the static evaluation.
    pub se_multicut_corr: bool,
    /// `((s_value - se) * SCALE / 1024).clamp(-256, 256)`.
    pub se_multicut_corr_scale: i32,
    /// 9.40: a non-singular cut node gets `-2`, not `-3`.
    pub se_cutnode_minus2: bool,
    /// `is_shuffling`: `pliesFromNull < N || ply < P` (9.96: 6, 20) or `<= 6 || < 18` (9.40).
    pub shuffling_v940: bool,

    // ---- LMR adjustments ----
    pub lmr_ttpv_base: i32,
    pub lmr_ttpv_pv: i32,
    pub lmr_ttpv_gt_alpha: i32,
    pub lmr_ttpv_ttdepth: i32,
    pub lmr_ttpv_ttdepth_cut: i32,
    pub lmr_base_offset: i32,
    pub lmr_movecount: i32,
    pub lmr_corr_div: i32,
    pub lmr_cutnode: i32,
    pub lmr_cutnode_nottmove: i32,
    pub lmr_ttcapture: i32,
    pub lmr_cutoff_base: i32,
    pub lmr_cutoff_gt2: i32,
    pub lmr_cutoff_allnode: i32,
    pub lmr_ttmove: i32,
    /// 9.40: the TT move is reduced less whatever `cutoffCnt` is; 9.96 only in
    /// the `else` arm.
    pub lmr_ttmove_always: bool,
    pub stat_capture_pv: i32,
    /// `(MAIN * mainHist + C0 * contHist0 + C1 * contHist1) / 1024`.
    pub stat_main: i32,
    pub stat_c0: i32,
    pub stat_c1: i32,
    pub stat_mult: i32,
    /// `HIST_CONFIDENCE_SCALE`: extra `statScore * X / 4096` when the three terms agree in sign.
    pub hist_confidence: i32,
    /// 9.96: `r += MULT * clamp(alpha - eval, LO, HI)` for a quiet move.
    pub lmr_alpha_mult: i32,
    pub lmr_alpha_clamp: (i32, i32),
    pub lmr_allnode_num: i32,
    pub lmr_allnode_add: i32,
    /// 9.40: `d = max(1, min(newDepth - r/1024, newDepth + 2))`; 9.96 limits the
    /// extension to 0 beyond twice the root depth.
    pub lmr_ext_v940: bool,
    pub lmr_deeper: i32,
    pub lmr_shallower: i32,
    pub post_lmr_conthist: i32,
    pub step18_nottmove: i32,
    pub step18_th1: i32,
    pub step18_th2: i32,
    /// After raising alpha: `if (depth > LO && depth < HI) depth -= SUB`.
    pub alpha_depth_lo: i32,
    pub alpha_depth_hi: i32,
    pub alpha_depth_sub: i32,

    // ---- Statistics updates ----
    /// `min(MULT * depth + OFF, MAX)`.
    pub stat_bonus: (i32, i32, i32),
    pub stat_bonus_tt: i32,
    pub stat_bonus_prev_div: i32,
    pub stat_malus: (i32, i32, i32),
    /// 9.96: `bonus += bonus * searched / 256` at every node; 9.40 (p2shogi):
    /// `bonus += bonus * searched * NUM / (256 * 1024)` at non-PV nodes.
    pub searched_bonus_num: Option<i32>,
    pub best_quiet_scale: i32,
    pub quiet_malus_init: i32,
    pub quiet_malus_decay: i32,
    pub best_capture_scale: i32,
    pub prev_conthist_malus: i32,
    pub capture_malus: i32,
    pub ttmh_bonus: i32,
    pub ttmh_malus: i32,
    /// 9.40's linear continuation-history update with these weights for
    /// plies 1..6, or `None` for 9.96's consistency-multiplied five.
    pub conthist_v940: Option<[i32; 6]>,
    /// 9.96's `(ply_offset, weight)` table for continuation-history updates.
    pub conthist_v996: [(usize, i32); 5],
    pub conthist_near: i32,
    pub quiet_lowply: i32,
    pub quiet_cont: i32,
    /// `bonus * (bonus > TH ? POS : NEG) / 1024`.
    pub quiet_pawn: (i32, i32, i32),
    // Fail low.
    pub fl_base: i32,
    pub fl_stat_div: i32,
    pub fl_depth: i32,
    pub fl_depth_max: i32,
    pub fl_movecount: i32,
    pub fl_movecount_th: i32,
    pub fl_eval: i32,
    pub fl_eval_margin: i32,
    pub fl_preveval: i32,
    pub fl_preveval_margin: i32,
    pub fl_scaled: (i32, i32, i32),
    pub fl_cont: i32,
    pub fl_main: i32,
    pub fl_pawn: i32,
    pub fl_capture: i32,

    // ---- Quiescence ----
    pub qs_futility: i32,
    pub qs_see: i32,
    /// 9.40: stand pat and the final value are `(v + beta) / 2`; 9.96 weights
    /// stand pat by `qs_stand_pat_weight / 1024` and the final value 462/1024.
    pub qs_halves: bool,
    pub qs_stand_pat_weight: i32,

    // ---- Iterative deepening ----
    pub asp_delta_base: i32,
    pub asp_thread_step: i32,
    pub asp_mss_div: i64,
    /// 9.40: `delta += delta / 3`; 9.96: `delta += asp_widen_num * delta / 128`.
    pub asp_widen_v940: bool,
    pub asp_widen_num: i32,
    /// 9.96's fail-high recovery, mate-seeking mode, per-`go` main-history decay
    /// and effort-weighted root averages. p2shogi (9.40) has none of them.
    pub v996_root: bool,
    /// Per-`go` `mainHistory` scale numerator out of 1024 (when `v996_root`).
    pub root_main_decay: i32,
    pub lowply_fill: i16,
    /// The lines printed after the search report each line's last completed
    /// score (`FINAL_PV_COMPLETED`).
    pub final_pv_completed: bool,

    // ---- History initial values ----
    pub init_main: i16,
    pub init_capture: i16,
    pub init_pawn: i16,
    pub init_cont: i16,
    pub init_contcorr: i16,
    pub init_corr: i16,

    // ---- Move ordering ----
    /// `(CAP_HIST_Q8 * captureHistory + PV_Q8 * PieceValue) / 256`.
    pub mp_capture_pv_q8: i32,
    /// Quiet score in 1/256: `MAIN * main + PAWN * pawn + 256 * (cont...) + 256 * CHECK`,
    /// then `/ 256`.
    pub mp_quiet_main_q8: i32,
    pub mp_quiet_pawn_q8: i32,
    pub mp_quiet_check_see: i32,
    pub mp_quiet_check_bonus: i32,
    /// `LOWPLY_Q8 * lowPlyHistory / (256 * (1 + ply))`.
    pub mp_lowply_q8: i32,
    pub mp_good_quiet: i32,
    pub mp_good_capture_see_div: i32,
    pub mp_partial_sort: i32,
}

/// YaneuraOu 9.96.
#[cfg_attr(any(feature = "p2nnue", feature = "rijin"), allow(dead_code))]
pub(crate) const YO996: Tune = Tune {
    lmr_table_coeff: 2872,
    reduction_delta_mult: 0,
    reduction_noimproving: 197,
    reduction_base: 948,
    lmr_pv_sub: 512,
    lmr_ttpv_add: 929,
    tt_cut_depth: 4,
    tt_quiet_bonus: (131, 0, i32::MAX),
    tt_prev_conthist_malus: -2210,
    tt_cut_verify: true,
    mate1_pv_only: false,
    pv_reeval: false,
    mate1_tt_raw: false,
    corr_pcv: 13806,
    corr_micv: 9512,
    corr_nonpawn: 11615,
    corr_cnt24: 7885,
    corr_cnt6: 6307,
    corr_cnt_none: 80695,
    corr_upd_minor: 150,
    corr_upd_nonpawn: 186,
    corr_upd_c2: 130,
    corr_upd_c4: 70,
    corr_upd_c6: 35,
    corr_end_best: 12,
    corr_end_nobest: 18,
    corr_end_scale: 1061,
    evaldiff_lo: -48384,
    evaldiff_hi: 49664,
    evaldiff_offset: 15360,
    evaldiff_main: 2816,
    evaldiff_pawn: 3328,
    hindsight_sum: 166,
    razor_v940: false,
    razor_depth: 342,
    razor_base: 0,
    razor_depth2: 0,
    razv_vmin: 0,
    futility_v940: false,
    futility_v996_mult: (45, 4, 85),
    futility_base: 0,
    futility_tt_bonus: 20,
    futility_improving: 2789,
    futility_opp_worsening: 335,
    futility_corr_div: 198435,
    futility_depth_lt: 19,
    futility_beta_weight: 661,
    nmp_depth_mult: 13,
    nmp_improving: 47,
    nmp_offset: 365,
    nmp_min_beta: -2000,
    nmp_v996_extras: true,
    nmp_r_base: 7,
    nmp_r_div: 3,
    iir_min_depth: 6,
    iir_prior_reduction_max: None,
    probcut_margin: 241,
    probcut_improving: 64,
    probcut_depth_sub: None,
    small_probcut_margin: 428,
    capfut_lmrdepth_lt: 8,
    capfut_base: 234,
    capfut_lmrdepth: 247,
    capfut_capthist: 134,
    capsee_depth: 177,
    capsee_hist: 34,
    capsee_clamp: false,
    conthist_prune: -4136,
    conthist_main: 69,
    lmrdepth_div: None,
    lmr_divisor_base: 3000,
    quietfut_base: 164,
    quietfut_nobest: 0,
    quietfut_lmr: 119,
    quietfut_alpha: 90,
    quietfut_lmrdepth_lt: 12,
    see_quiet: -23,
    se_beta_base: 59,
    se_beta_ttpv: 66,
    se_beta_div: 63,
    se_corr_div: 198368,
    se_double_base: -2,
    se_double_pv: 204,
    se_double_nottc: 152,
    se_double_ttmh: 1175,
    se_double_ttmh_div: 114178,
    se_double_ply: 38,
    se_triple_base: 70,
    se_triple_pv: 279,
    se_triple_nottc: 188,
    se_triple_ttpv: 81,
    se_triple_ply: 43,
    se_multicut_ttmh: (-421, 110, i32::MIN),
    se_multicut_corr: true,
    se_multicut_corr_scale: 664,
    se_cutnode_minus2: false,
    shuffling_v940: false,
    lmr_ttpv_base: 3023,
    lmr_ttpv_pv: 1004,
    lmr_ttpv_gt_alpha: 885,
    lmr_ttpv_ttdepth: 816,
    lmr_ttpv_ttdepth_cut: 940,
    lmr_base_offset: 697,
    lmr_movecount: 65,
    lmr_corr_div: 26310,
    lmr_cutnode: 4026,
    lmr_cutnode_nottmove: 933,
    lmr_ttcapture: 1079,
    lmr_cutoff_base: 264,
    lmr_cutoff_gt2: 1095,
    lmr_cutoff_allnode: 1138,
    lmr_ttmove: 2179,
    lmr_ttmove_always: false,
    stat_capture_pv: 873,
    stat_main: 2252,
    stat_c0: 1126,
    stat_c1: 1093,
    stat_mult: 439,
    hist_confidence: 0,
    lmr_alpha_mult: 3,
    lmr_alpha_clamp: (-64, 96),
    lmr_allnode_num: 276,
    lmr_allnode_add: 268,
    lmr_ext_v940: false,
    lmr_deeper: 53,
    lmr_shallower: 8,
    post_lmr_conthist: 1334,
    step18_nottmove: 1127,
    step18_th1: 5234,
    step18_th2: 5487,
    alpha_depth_lo: 3,
    alpha_depth_hi: 12,
    alpha_depth_sub: 3,
    stat_bonus: (133, -81, 1487),
    stat_bonus_tt: 364,
    stat_bonus_prev_div: 28,
    stat_malus: (968, -235, 2244),
    searched_bonus_num: None,
    best_quiet_scale: 899,
    quiet_malus_init: 1159,
    quiet_malus_decay: 921,
    best_capture_scale: 1427,
    prev_conthist_malus: 713,
    capture_malus: 1489,
    ttmh_bonus: 918,
    ttmh_malus: -747,
    conthist_v940: None,
    conthist_v996: [(1, 520), (2, 390), (3, 145), (4, 251), (6, 209)],
    conthist_near: 73,
    quiet_lowply: 712,
    quiet_cont: 750,
    quiet_pawn: (-4, 1104, 459),
    fl_base: -241,
    fl_stat_div: 98,
    fl_depth: 59,
    fl_depth_max: 420,
    fl_movecount: 186,
    fl_movecount_th: 9,
    fl_eval: 142,
    fl_eval_margin: 106,
    fl_preveval: 159,
    fl_preveval_margin: 68,
    fl_scaled: (150, 85, 1337),
    fl_cont: 263,
    fl_main: 215,
    fl_pawn: 324,
    fl_capture: 892,
    qs_futility: 306,
    qs_see: -74,
    qs_halves: false,
    qs_stand_pat_weight: 441,
    asp_delta_base: 5,
    asp_thread_step: 1,
    asp_mss_div: 10193,
    asp_widen_v940: false,
    asp_widen_num: 47,
    v996_root: true,
    root_main_decay: 729,
    lowply_fill: 102,
    final_pv_completed: false,
    init_main: -5,
    init_capture: -742,
    init_pawn: -1338,
    init_cont: -586,
    init_contcorr: 5,
    init_corr: -5,
    mp_capture_pv_q8: 7 * 256,
    mp_quiet_main_q8: 2 * 256,
    mp_quiet_pawn_q8: 2 * 256,
    mp_quiet_check_see: -75,
    mp_quiet_check_bonus: 16384,
    mp_lowply_q8: 8 * 256,
    mp_good_quiet: -14000,
    mp_good_capture_see_div: 18,
    mp_partial_sort: -3560,
};

/// p2shogi v9 (`SPSA::*` at its release defaults).
#[cfg_attr(not(feature = "p2nnue"), allow(dead_code))]
pub(crate) const P2V9: Tune = Tune {
    lmr_table_coeff: 2762,
    reduction_delta_mult: 798,
    reduction_noimproving: 396,
    reduction_base: 1076,
    lmr_pv_sub: 0,
    lmr_ttpv_add: 299,
    tt_cut_depth: 5,
    tt_quiet_bonus: (28, 90, 1246),
    tt_prev_conthist_malus: -1116,
    tt_cut_verify: false,
    mate1_pv_only: true,
    pv_reeval: true,
    mate1_tt_raw: true,
    corr_pcv: 6540,
    corr_micv: 5808,
    corr_nonpawn: 8884,
    corr_cnt24: 13836,
    corr_cnt6: 0,
    corr_cnt_none: 13836 * 8,
    corr_upd_minor: 189,
    corr_upd_nonpawn: 139,
    corr_upd_c2: 112,
    corr_upd_c4: 63,
    corr_upd_c6: 0,
    corr_end_best: 12,
    corr_end_nobest: 17,
    corr_end_scale: 1263,
    evaldiff_lo: -39852,
    evaldiff_hi: 17343,
    evaldiff_offset: 11351,
    evaldiff_main: 1328,
    evaldiff_pawn: 3818,
    hindsight_sum: 180,
    razor_v940: true,
    razor_depth: 0,
    razor_base: 345,
    razor_depth2: 377,
    razv_vmin: 3,
    futility_v940: true,
    futility_v996_mult: (45, 4, 85),
    futility_base: 73,
    futility_tt_bonus: 50,
    futility_improving: 2024,
    futility_opp_worsening: 467,
    futility_corr_div: 75964,
    futility_depth_lt: 15,
    futility_beta_weight: 661,
    nmp_depth_mult: 9,
    nmp_improving: 30,
    nmp_offset: 132,
    nmp_min_beta: -2000,
    nmp_v996_extras: false,
    nmp_r_base: 8,
    nmp_r_div: 2,
    iir_min_depth: 5,
    iir_prior_reduction_max: Some(3),
    probcut_margin: 170,
    probcut_improving: 80,
    probcut_depth_sub: Some(4),
    small_probcut_margin: 161,
    capfut_lmrdepth_lt: 7,
    capfut_base: 590,
    capfut_lmrdepth: 446,
    capfut_capthist: 132,
    capsee_depth: 169,
    capsee_hist: 34,
    capsee_clamp: true,
    conthist_prune: -3971,
    conthist_main: 38,
    lmrdepth_div: Some(3712),
    lmr_divisor_base: 3000,
    quietfut_base: 42,
    quietfut_nobest: 151,
    quietfut_lmr: 52,
    quietfut_alpha: 44,
    quietfut_lmrdepth_lt: 13,
    see_quiet: -35,
    se_beta_base: 65,
    se_beta_ttpv: 76,
    se_beta_div: 35,
    se_corr_div: 278750,
    se_double_base: 2,
    se_double_pv: 205,
    se_double_nottc: 250,
    se_double_ttmh: 769,
    se_double_ttmh_div: 116517,
    se_double_ply: 20,
    se_triple_base: 71,
    se_triple_pv: 373,
    se_triple_nottc: 0,
    se_triple_ttpv: 133,
    se_triple_ply: 49,
    se_multicut_ttmh: (-424, 107, -3375),
    se_multicut_corr: false,
    se_multicut_corr_scale: 664,
    se_cutnode_minus2: true,
    shuffling_v940: true,
    lmr_ttpv_base: 2445,
    lmr_ttpv_pv: 1360,
    lmr_ttpv_gt_alpha: 469,
    lmr_ttpv_ttdepth: 843,
    lmr_ttpv_ttdepth_cut: 1183,
    lmr_base_offset: 939,
    lmr_movecount: 13,
    lmr_corr_div: 29252,
    lmr_cutnode: 2127,
    lmr_cutnode_nottmove: 1260,
    lmr_ttcapture: 1625,
    lmr_cutoff_base: 229,
    lmr_cutoff_gt2: 1453,
    lmr_cutoff_allnode: 594,
    lmr_ttmove: 2006,
    lmr_ttmove_always: true,
    stat_capture_pv: 1096,
    stat_main: 2048,
    stat_c0: 1024,
    stat_c1: 1024,
    stat_mult: 462,
    hist_confidence: 150,
    lmr_alpha_mult: 0,
    lmr_alpha_clamp: (-64, 96),
    lmr_allnode_num: 209,
    lmr_allnode_add: 260,
    lmr_ext_v940: true,
    lmr_deeper: 50,
    lmr_shallower: 10,
    post_lmr_conthist: 596,
    step18_nottmove: 1077,
    step18_th1: 2725,
    step18_th2: 4752,
    alpha_depth_lo: 2,
    alpha_depth_hi: 14,
    alpha_depth_sub: 2,
    stat_bonus: (248, -43, 1455),
    stat_bonus_tt: 688,
    stat_bonus_prev_div: 32,
    stat_malus: (669, -198, 2240),
    searched_bonus_num: Some(200),
    best_quiet_scale: 806,
    quiet_malus_init: 1113,
    quiet_malus_decay: 977,
    best_capture_scale: 1286,
    prev_conthist_malus: 616,
    capture_malus: 1559,
    ttmh_bonus: 738,
    ttmh_malus: -645,
    conthist_v940: Some([1095, 687, 326, 975, 103, 1086]),
    conthist_v996: [(1, 520), (2, 390), (3, 145), (4, 251), (6, 209)],
    conthist_near: 88,
    quiet_lowply: 751,
    quiet_cont: 820,
    quiet_pawn: (0, 914, 604),
    fl_base: -198,
    fl_stat_div: 74,
    fl_depth: 72,
    fl_depth_max: 359,
    fl_movecount: 186,
    fl_movecount_th: 7,
    fl_eval: 133,
    fl_eval_margin: 83,
    fl_preveval: 153,
    fl_preveval_margin: 70,
    fl_scaled: (135, 47, 1338),
    fl_cont: 292,
    fl_main: 232,
    fl_pawn: 261,
    fl_capture: 1362,
    qs_futility: 189,
    qs_see: -63,
    qs_halves: true,
    qs_stand_pat_weight: 441,
    asp_delta_base: 28,
    asp_thread_step: 1,
    asp_mss_div: 9172,
    asp_widen_v940: true,
    asp_widen_num: 47,
    v996_root: false,
    root_main_decay: 729,
    lowply_fill: 85,
    final_pv_completed: true,
    init_main: 68,
    init_capture: -782,
    init_pawn: -1264,
    init_cont: -812,
    init_contcorr: 7,
    init_corr: 0,
    mp_capture_pv_q8: 1950,
    mp_quiet_main_q8: 461,
    mp_quiet_pawn_q8: 488,
    mp_quiet_check_see: -61,
    mp_quiet_check_bonus: 16492,
    mp_lowply_q8: 1853,
    mp_good_quiet: -11688,
    mp_good_capture_see_div: 16,
    mp_partial_sort: -2807,
};

/// Rijin 1.0 (BulletOu's SPSA-tuned constants over YaneuraOu 9.96).
#[cfg_attr(not(feature = "rijin"), allow(dead_code))]
pub(crate) const RIJIN: Tune = Tune {
    lmr_table_coeff: 2938,
    reduction_delta_mult: 0,
    reduction_noimproving: 213,
    reduction_base: 927,
    lmr_pv_sub: 503,
    lmr_ttpv_add: 1020,
    tt_cut_depth: 4,
    tt_quiet_bonus: (124, 0, i32::MAX),
    tt_prev_conthist_malus: -2059,
    tt_cut_verify: true,
    mate1_pv_only: false,
    pv_reeval: false,
    mate1_tt_raw: false,
    corr_pcv: 13815,
    corr_micv: 9794,
    corr_nonpawn: 11595,
    corr_cnt24: 8152,
    corr_cnt6: 6437,
    corr_cnt_none: 86221,
    corr_upd_minor: 150,
    corr_upd_nonpawn: 175,
    corr_upd_c2: 139,
    corr_upd_c4: 76,
    corr_upd_c6: 35,
    corr_end_best: 11,
    corr_end_nobest: 18,
    corr_end_scale: 1110,
    evaldiff_lo: -48660,
    evaldiff_hi: 41796,
    evaldiff_offset: 15063,
    evaldiff_main: 3008,
    evaldiff_pawn: 3501,
    hindsight_sum: 171,
    razor_v940: false,
    razor_depth: 324,
    razor_base: 0,
    razor_depth2: 0,
    razv_vmin: 0,
    futility_v940: false,
    futility_v996_mult: (51, 5, 83),
    futility_base: 0,
    futility_tt_bonus: 21,
    futility_improving: 2463,
    futility_opp_worsening: 312,
    futility_corr_div: 183437,
    futility_depth_lt: 19,
    futility_beta_weight: 685,
    nmp_depth_mult: 14,
    nmp_improving: 49,
    nmp_offset: 339,
    nmp_min_beta: -3386,
    nmp_v996_extras: true,
    nmp_r_base: 7,
    nmp_r_div: 3,
    iir_min_depth: 6,
    iir_prior_reduction_max: None,
    probcut_margin: 245,
    probcut_improving: 63,
    probcut_depth_sub: None,
    small_probcut_margin: 399,
    capfut_lmrdepth_lt: 8,
    capfut_base: 256,
    capfut_lmrdepth: 251,
    capfut_capthist: 137,
    capsee_depth: 175,
    capsee_hist: 35,
    capsee_clamp: false,
    conthist_prune: -4245,
    conthist_main: 71,
    lmrdepth_div: None,
    lmr_divisor_base: 3207,
    quietfut_base: 158,
    quietfut_nobest: 0,
    quietfut_lmr: 119,
    quietfut_alpha: 89,
    quietfut_lmrdepth_lt: 12,
    see_quiet: -23,
    se_beta_base: 64,
    se_beta_ttpv: 70,
    se_beta_div: 63,
    se_corr_div: 227918,
    se_double_base: -2,
    se_double_pv: 199,
    se_double_nottc: 152,
    se_double_ttmh: 1102,
    se_double_ttmh_div: 114178,
    se_double_ply: 41,
    se_triple_base: 64,
    se_triple_pv: 280,
    se_triple_nottc: 199,
    se_triple_ttpv: 87,
    se_triple_ply: 40,
    se_multicut_ttmh: (-448, 113, i32::MIN),
    se_multicut_corr: true,
    se_multicut_corr_scale: 691,
    se_cutnode_minus2: false,
    shuffling_v940: false,
    lmr_ttpv_base: 2701,
    lmr_ttpv_pv: 993,
    lmr_ttpv_gt_alpha: 879,
    lmr_ttpv_ttdepth: 820,
    lmr_ttpv_ttdepth_cut: 866,
    lmr_base_offset: 724,
    lmr_movecount: 58,
    lmr_corr_div: 27300,
    lmr_cutnode: 3893,
    lmr_cutnode_nottmove: 930,
    lmr_ttcapture: 1157,
    lmr_cutoff_base: 280,
    lmr_cutoff_gt2: 1165,
    lmr_cutoff_allnode: 1188,
    lmr_ttmove: 2143,
    lmr_ttmove_always: false,
    stat_capture_pv: 879,
    stat_main: 2223,
    stat_c0: 1107,
    stat_c1: 1048,
    stat_mult: 451,
    hist_confidence: 0,
    lmr_alpha_mult: 4,
    lmr_alpha_clamp: (-65, 97),
    lmr_allnode_num: 281,
    lmr_allnode_add: 268,
    lmr_ext_v940: false,
    lmr_deeper: 55,
    lmr_shallower: 9,
    post_lmr_conthist: 1394,
    step18_nottmove: 1031,
    step18_th1: 5160,
    step18_th2: 5439,
    alpha_depth_lo: 3,
    alpha_depth_hi: 12,
    alpha_depth_sub: 3,
    stat_bonus: (140, -86, 1479),
    stat_bonus_tt: 376,
    stat_bonus_prev_div: 28,
    stat_malus: (994, -241, 2166),
    searched_bonus_num: None,
    best_quiet_scale: 899,
    quiet_malus_init: 1159,
    quiet_malus_decay: 921,
    best_capture_scale: 1427,
    prev_conthist_malus: 713,
    capture_malus: 1489,
    ttmh_bonus: 889,
    ttmh_malus: -809,
    conthist_v940: None,
    conthist_v996: [(1, 519), (2, 394), (3, 149), (4, 255), (6, 211)],
    conthist_near: 75,
    quiet_lowply: 702,
    quiet_cont: 737,
    quiet_pawn: (-4, 1052, 502),
    fl_base: -247,
    fl_stat_div: 102,
    fl_depth: 62,
    fl_depth_max: 399,
    fl_movecount: 184,
    fl_movecount_th: 9,
    fl_eval: 137,
    fl_eval_margin: 105,
    fl_preveval: 157,
    fl_preveval_margin: 83,
    fl_scaled: (142, 84, 1249),
    fl_cont: 262,
    fl_main: 225,
    fl_pawn: 326,
    fl_capture: 860,
    qs_futility: 298,
    qs_see: -75,
    qs_halves: false,
    qs_stand_pat_weight: 471,
    asp_delta_base: 7,
    asp_thread_step: 1,
    asp_mss_div: 9734,
    asp_widen_v940: false,
    asp_widen_num: 48,
    v996_root: true,
    root_main_decay: 689,
    lowply_fill: 101,
    final_pv_completed: false,
    init_main: 3,
    init_capture: -789,
    init_pawn: -1281,
    init_cont: -570,
    init_contcorr: 4,
    init_corr: -6,
    mp_capture_pv_q8: 1837,
    mp_quiet_main_q8: 503,
    mp_quiet_pawn_q8: 577,
    mp_quiet_check_see: -73,
    mp_quiet_check_bonus: 16152,
    mp_lowply_q8: 1974,
    mp_good_quiet: -14545,
    mp_good_capture_see_div: 19,
    mp_partial_sort: -3574,
};

#[cfg(all(feature = "p2nnue", feature = "rijin"))]
compile_error!("p2nnue and rijin are different engines; select one");

/// The table this build searches with.
///
/// Exposed as a reference (`&'static Tune`) rather than by value so unoptimized
/// debug builds do not materialize a ~600-byte copy of `Tune` on the stack at
/// every `T.<field>` access inside deep recursive search frames. Release builds
/// constant-fold through the reference identically.
#[cfg(feature = "p2nnue")]
pub(crate) const T: &Tune = &P2V9;
#[cfg(feature = "rijin")]
pub(crate) const T: &Tune = &RIJIN;
#[cfg(not(any(feature = "p2nnue", feature = "rijin")))]
pub(crate) const T: &Tune = if YO10 { &V10 } else { &YO996 };

/// Standard YaneuraOu 10.00beta at 78b7d6e7. Forks retain their own search.
pub(crate) const YO10: bool = cfg!(feature = "yo10");
#[cfg(all(feature = "yo10", any(feature = "rijin", feature = "p2nnue")))]
compile_error!("yo10 cannot be combined with rijin or p2nnue");

/// Search rules shared by Rijin and upstream 10.00beta.
pub(crate) const RIJIN_OR_V10: bool = cfg!(feature = "rijin") || YO10;

#[cfg(not(any(feature = "rijin", feature = "p2nnue")))]
pub(crate) const V10: Tune = Tune {
    reduction_noimproving: 193,
    reduction_base: 961,
    lmr_pv_sub: 532,
    lmr_ttpv_add: 958,
    tt_quiet_bonus: (142, 0, i32::MAX),
    tt_prev_conthist_malus: -2240,
    corr_pcv: 14120,
    corr_micv: 9650,
    corr_nonpawn: 12401,
    corr_cnt24: 8335,
    corr_cnt6: 6237,
    corr_cnt_none: 76511,
    corr_upd_minor: 144,
    corr_upd_nonpawn: 179,
    corr_upd_c2: 124,
    corr_upd_c6: 32,
    corr_end_nobest: 19,
    corr_end_scale: 1057,
    evaldiff_lo: -48896,
    evaldiff_hi: 45312,
    evaldiff_main: 2560,
    evaldiff_pawn: 3584,
    razor_depth: 339,
    futility_v996_mult: (45, 4, 87),
    futility_improving: 2790,
    futility_opp_worsening: 316,
    futility_corr_div: 187260,
    futility_beta_weight: 702,
    nmp_depth_mult: 14,
    nmp_improving: 46,
    nmp_offset: 368,
    probcut_margin: 242,
    probcut_improving: 66,
    small_probcut_margin: 404,
    capfut_lmrdepth: 238,
    capfut_capthist: 117,
    capsee_depth: 173,
    capsee_hist: 33,
    conthist_prune: -4346,
    quietfut_base: 152,
    quietfut_lmr: 112,
    quietfut_alpha: 86,
    see_quiet: -25,
    se_beta_base: 947,
    se_beta_ttpv: 970,
    se_beta_div: 1024,
    se_corr_div: 201447,
    se_double_pv: 191,
    se_double_nottc: 161,
    se_double_ttmh: 383,
    se_double_ttmh_div: 32768,
    se_double_ply: 37,
    se_multicut_ttmh: (-396, 102, i32::MIN),
    se_multicut_corr_scale: 704,
    lmr_ttpv_base: 3188,
    lmr_ttpv_pv: 986,
    lmr_ttpv_gt_alpha: 889,
    lmr_ttpv_ttdepth: 834,
    lmr_ttpv_ttdepth_cut: 933,
    lmr_base_offset: 696,
    lmr_movecount: 70,
    lmr_corr_div: 25622,
    lmr_cutnode: 4267,
    lmr_cutnode_nottmove: 1031,
    lmr_ttcapture: 1057,
    lmr_cutoff_base: 257,
    lmr_cutoff_gt2: 1061,
    lmr_cutoff_allnode: 1154,
    lmr_ttmove: 1909,
    stat_capture_pv: 973,
    stat_main: 2236,
    stat_c0: 1160,
    stat_c1: 1082,
    stat_mult: 429,
    lmr_allnode_num: 268,
    lmr_allnode_add: 286,
    lmr_deeper: 58,
    post_lmr_conthist: 1305,
    step18_nottmove: 1244,
    step18_th1: 5114,
    step18_th2: 5309,
    stat_bonus: (133, -85, 1379),
    stat_bonus_tt: 378,
    best_quiet_scale: 903,
    quiet_malus_init: 1168,
    quiet_malus_decay: 922,
    best_capture_scale: 1423,
    prev_conthist_malus: 704,
    capture_malus: 1380,
    ttmh_bonus: 948,
    ttmh_malus: -786,
    conthist_v996: [(1, 511), (2, 345), (3, 151), (4, 257), (6, 203)],
    quiet_lowply: 734,
    quiet_cont: 795,
    quiet_pawn: (-5, 1056, 423),
    fl_base: -235,
    fl_stat_div: 109,
    fl_depth_max: 431,
    fl_movecount: 200,
    fl_movecount_th: 8,
    fl_eval: 152,
    fl_eval_margin: 111,
    fl_preveval: 153,
    fl_preveval_margin: 64,
    fl_scaled: (148, 83, 1217),
    fl_cont: 286,
    fl_main: 212,
    fl_pawn: 329,
    fl_capture: 847,
    qs_futility: 316,
    asp_mss_div: 11172,
    asp_widen_num: 49,
    root_main_decay: 720,
    lowply_fill: 105,
    init_capture: -731,
    init_pawn: -1292,
    init_cont: -553,
    ..YO996
};

/// Whether this build is p2shogi's.
pub(crate) const P2: bool = cfg!(feature = "p2nnue");

/// p2shogi's time management: the 9.40 iterative-deepening stop rule with its
/// `SPSA_TM_*` constants (`spsa_params.h`), and the Fischer additions to
/// `TimeManagement::init` (`timeman.cpp`) with their option defaults.
#[cfg(feature = "p2nnue")]
pub mod time {
    use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

    // Written in the reference's source order. The reference's own builds round
    // the last bit of these products differently (`-ffast-math` reassociates,
    // and the released binary contracts to FMA); `totalTime` is compared with
    // whole milliseconds.

    /// `fallingEval`: `(11.325 + FE_PREV / 1000 * (prevAvg - best) + FE_ITER /
    /// 1000 * (iterValue - best)) / 100`, clamped to `0.5688..=1.5698`.
    pub(crate) const FE_PREV_MULT: i32 = 2115;
    pub(crate) const FE_ITER_MULT: i32 = 987;
    /// `timeReduction = 0.723 + 0.79 / (1.104 + exp(-0.5189 * (completedDepth -
    /// lastBestMoveDepth - STABLE_CENTER / 100)))`.
    pub(crate) const STABLE_CENTER: i32 = 1157;
    /// `bestMoveInstability = 1.04 + INSTAB / 10000 * totBestMoveChanges / threads`.
    pub(crate) const INSTAB_MULT: i32 = 18956;
    /// `highBestMoveEffort`: `EFFORT / 1000` from depth 10 once the best move took
    /// at least 92425 / 100000 of the nodes.
    pub(crate) const EFFORT_MULT: i32 = 666;
    /// `increaseDepth = elapsed <= totalTime * INCDEPTH / 1000`.
    pub(crate) const INCDEPTH_PCT: i32 = 503;

    /// `MaxRatioX100`: the maximum time's ratio, in percent, under Fischer.
    pub static MAX_RATIO_X100: AtomicI64 = AtomicI64::new(500);
    /// `SPSA_TM_MAX_BANK_PCT`: under Fischer one move spends at most the
    /// increment plus this share of the clock; 100 turns it off.
    pub static MAX_BANK_PCT: AtomicI64 = AtomicI64::new(45);
    /// `SPSA_TM_RESERVE_INC_X10`: under Fischer the plan keeps `inc * X / 10` back.
    pub static RESERVE_INC_X10: AtomicI64 = AtomicI64::new(20);
    /// `SPSA_TM_LOW_BANK_MS`: under Fischer, below this clock a move stays inside
    /// the increment; 0 turns it off.
    pub static LOW_BANK_MS: AtomicI64 = AtomicI64::new(0);
    /// `BookExitTimeFix`: after a move found without searching (book, declaration,
    /// no legal move), the next search starts with no previous score instead of
    /// `-VALUE_INFINITE`, which would pin `fallingEval` to its floor.
    pub static BOOK_EXIT_TIME_FIX: AtomicBool = AtomicBool::new(true);

    pub(crate) fn get(k: &AtomicI64) -> i64 {
        k.load(Ordering::Relaxed)
    }

    pub fn book_exit_time_fix() -> bool {
        BOOK_EXIT_TIME_FIX.load(Ordering::Relaxed)
    }

    /// Set a knob by its USI name. `false` when the name is not one of them.
    pub fn set_option(name: &str, value: i64) -> bool {
        let k = match name {
            "MaxRatioX100" => &MAX_RATIO_X100,
            "SPSA_TM_MAX_BANK_PCT" => &MAX_BANK_PCT,
            "SPSA_TM_RESERVE_INC_X10" => &RESERVE_INC_X10,
            "SPSA_TM_LOW_BANK_MS" => &LOW_BANK_MS,
            "BookExitTimeFix" => {
                BOOK_EXIT_TIME_FIX.store(value != 0, Ordering::Relaxed);
                return true;
            }
            _ => return false,
        };
        k.store(value, Ordering::Relaxed);
        true
    }
}

/// p2shogi's optimism (`P2_OPTIMISM`): a constant the static evaluation of each
/// node gets before its correction, by the side to move: `US` when it is the
/// root's side, `THEM` otherwise, optionally moved by `DYN_SCALE * avg /
/// (|avg| + DYN_DIV)` of the root move's running average at each aspiration
/// window. Every knob defaults to `0`, so v9 as it ships adds nothing.
#[cfg(feature = "p2nnue")]
pub mod optimism {
    use std::sync::atomic::{AtomicI32, Ordering};

    pub static US_CP: AtomicI32 = AtomicI32::new(0);
    pub static THEM_CP: AtomicI32 = AtomicI32::new(0);
    pub static DYN_SCALE: AtomicI32 = AtomicI32::new(0);
    pub static DYN_DIV: AtomicI32 = AtomicI32::new(91);

    pub(crate) fn get(k: &AtomicI32) -> i32 {
        k.load(Ordering::Relaxed)
    }

    /// Set a knob by its USI name. `false` when the name is not one of them.
    pub fn set_option(name: &str, value: i64) -> bool {
        let k = match name {
            "P2_OPT_US_CP" => &US_CP,
            "P2_OPT_THEM_CP" => &THEM_CP,
            "P2_OPT_DYN_SCALE" => &DYN_SCALE,
            "P2_OPT_DYN_DIV" => &DYN_DIV,
            _ => return false,
        };
        k.store(value as i32, Ordering::Relaxed);
        true
    }
}

/// `P2Volm::value`: over both kings, the number of the other side's pieces that
/// attack each empty square next to the king (a slider up to the first piece).
/// p2shogi skips razoring where this reaches `RAZV_VMIN`.
pub(crate) fn king_zone_pressure(pos: &attic_state::Position) -> i32 {
    use attic_state::bitboard::{
        bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
        lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
    };
    use attic_state::{Color, PieceKind};
    let board = pos.board();
    let occ = board.occupied();
    let mut v = 0i32;
    for kc in [Color::Black, Color::White] {
        let Some(ksq) = pos.king_square(kc) else {
            continue;
        };
        let empty_zone = king_attacks(kc, ksq) & !occ;
        if empty_zone.is_empty() {
            continue;
        }
        let enemy = kc.flip();
        for from in board.pieces_color(enemy).squares() {
            let pc = board.get(from).expect("occupied square holds a piece");
            let a = match (pc.kind, pc.promoted) {
                (PieceKind::Pawn, false) => pawn_attacks(enemy, from),
                (PieceKind::Lance, false) => lance_attacks(enemy, from, occ),
                (PieceKind::Knight, false) => knight_attacks(enemy, from),
                (PieceKind::Silver, false) => silver_attacks(enemy, from),
                (PieceKind::Gold, _)
                | (
                    PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver,
                    true,
                ) => gold_attacks(enemy, from),
                (PieceKind::Bishop, false) => bishop_attacks(from, occ),
                (PieceKind::Rook, false) => rook_attacks(from, occ),
                (PieceKind::Bishop, true) => horse_attacks(from, occ),
                (PieceKind::Rook, true) => dragon_attacks(from, occ),
                (PieceKind::King, _) => king_attacks(enemy, from),
            };
            v += (a & empty_zone).popcount() as i32;
        }
    }
    v
}
