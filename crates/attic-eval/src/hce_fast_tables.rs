use std::sync::LazyLock;

use attic_state::Bitboard;

use super::hce_index_tables::TABLES;
use super::{LINE_LUT_LEN, line_len_offset, weights};

/// Pre-weighted `f64` lookup tables for direct `hce_mobility_107_57` evaluation
/// without materializing the 164-element `[i32; 164]` buffer or calling
/// slider attack bitboards for board/hand rooks, bishops, horses, dragons, or lances.
#[cfg(feature = "hce_mobility_107_57")]
pub(super) struct MobilityEvalTables {
    /// Prefix sums for board lance: `k in 0..=8` -> sum_{d=1..=k} W[board_lance_base + d - 1]
    pub(super) board_lance_prefix: [f64; 9],
    /// Prefix sums for board rook/dragon vertical up, vertical down, and horizontal
    pub(super) board_rook_up_prefix: [f64; 9],
    pub(super) board_rook_dn_prefix: [f64; 9],
    pub(super) board_rook_h_prefix: [f64; 9],
    pub(super) board_dragon_up_prefix: [f64; 9],
    pub(super) board_dragon_dn_prefix: [f64; 9],
    pub(super) board_dragon_h_prefix: [f64; 9],
    /// Prefix sums for board bishop/horse diagonal up (`dr = -d`) and down (`dr = +d`)
    pub(super) board_bishop_up_prefix: [f64; 9],
    pub(super) board_bishop_dn_prefix: [f64; 9],
    pub(super) board_horse_up_prefix: [f64; 9],
    pub(super) board_horse_dn_prefix: [f64; 9],

    /// 1D ray reach lengths for a piece standing at `pos in 0..len` on a line of
    /// length `len in 2..=9` with occupancy `mask`: `(lo_len, hi_len)`.
    /// Indexed by `pos * LINE_LUT_LEN + line_len_offset(len) + mask` (max 9 * 1020 = 9180 pairs = 18 KB).
    pub(super) ray_lo_hi: Box<[(u8, u8); 9 * LINE_LUT_LEN]>,

    /// For each square `0..81`: `(bs_diag_idx, bs_pos, fs_diag_idx, fs_pos)`
    /// (`0xff` if the square lies on a length-1 corner diagonal).
    pub(super) sq_diags: [(u8, u8, u8, u8); 81],

    /// Pre-weighted hand lance score per 9-bit file mask (Black & White).
    pub(super) hand_lance_b_w: Box<[f64; 512]>,
    pub(super) hand_lance_w_w: Box<[f64; 512]>,

    /// Pre-weighted hand rook score per 9-bit file/rank mask.
    pub(super) hand_rook_v_b_w: Box<[f64; 512]>,
    pub(super) hand_rook_v_w_w: Box<[f64; 512]>,
    pub(super) hand_rook_h_w: Box<[f64; 512]>,

    /// Pre-weighted hand bishop score per diagonal entry (`0..LINE_LUT_LEN`).
    /// For `\` diagonals: Black uses `hand_bishop_bs_b_w`, White uses `hand_bishop_bs_w_w`.
    /// For `/` diagonals: Black uses `hand_bishop_bs_w_w`, White uses `hand_bishop_bs_b_w`.
    pub(super) hand_bishop_bs_b_w: Box<[f64; LINE_LUT_LEN]>,
    pub(super) hand_bishop_bs_w_w: Box<[f64; LINE_LUT_LEN]>,

    /// Hand step piece weights per `(color, kind_idx, dir_idx)` as `(f64_weight, valid_from)`.
    pub(super) hand_step_dirs_w: [[[(f64, Bitboard); 6]; 4]; 2],
}

#[cfg(feature = "hce_mobility_107_57")]
fn build_mobility_eval_tables() -> MobilityEvalTables {
    let t = &*TABLES;
    let w = &weights::WEIGHTS;

    let mut board_lance_prefix = [0.0f64; 9];
    for k in 1..=8 {
        board_lance_prefix[k] =
            board_lance_prefix[k - 1] + f64::from(w[t.board_lance_base + k - 1]);
    }

    let mut board_rook_up_prefix = [0.0f64; 9];
    let mut board_rook_dn_prefix = [0.0f64; 9];
    let mut board_rook_h_prefix = [0.0f64; 9];
    let mut board_dragon_up_prefix = [0.0f64; 9];
    let mut board_dragon_dn_prefix = [0.0f64; 9];
    let mut board_dragon_h_prefix = [0.0f64; 9];
    let mut board_bishop_up_prefix = [0.0f64; 9];
    let mut board_bishop_dn_prefix = [0.0f64; 9];
    let mut board_horse_up_prefix = [0.0f64; 9];
    let mut board_horse_dn_prefix = [0.0f64; 9];

    for k in 1..=8 {
        let d = k - 1;
        board_bishop_up_prefix[k] = board_bishop_up_prefix[k - 1] + f64::from(w[22 + 2 * d]);
        board_bishop_dn_prefix[k] = board_bishop_dn_prefix[k - 1] + f64::from(w[23 + 2 * d]);
        board_rook_up_prefix[k] = board_rook_up_prefix[k - 1] + f64::from(w[38 + 3 * d]);
        board_rook_dn_prefix[k] = board_rook_dn_prefix[k - 1] + f64::from(w[39 + 3 * d]);
        board_rook_h_prefix[k] = board_rook_h_prefix[k - 1] + f64::from(w[40 + 3 * d]);
        board_horse_up_prefix[k] = board_horse_up_prefix[k - 1] + f64::from(w[62 + 2 * d]);
        board_horse_dn_prefix[k] = board_horse_dn_prefix[k - 1] + f64::from(w[63 + 2 * d]);
        board_dragon_up_prefix[k] = board_dragon_up_prefix[k - 1] + f64::from(w[81 + 3 * d]);
        board_dragon_dn_prefix[k] = board_dragon_dn_prefix[k - 1] + f64::from(w[82 + 3 * d]);
        board_dragon_h_prefix[k] = board_dragon_h_prefix[k - 1] + f64::from(w[83 + 3 * d]);
    }

    let mut ray_lo_hi = Box::new([(0u8, 0u8); 9 * LINE_LUT_LEN]);
    for len in 2..=9usize {
        let base = line_len_offset(len);
        for mask in 0..(1usize << len) {
            for pos in 0..len {
                let mut lo = 0u8;
                let mut d = 1usize;
                while d <= pos {
                    lo += 1;
                    if ((mask >> (pos - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                let mut hi = 0u8;
                let mut d = 1usize;
                while pos + d < len {
                    hi += 1;
                    if ((mask >> (pos + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                ray_lo_hi[pos * LINE_LUT_LEN + base + mask] = (lo, hi);
            }
        }
    }

    // Map each square (f, r) to its `\` diagonal (0..15) and `/` diagonal (15..30).
    let mut sq_diags = [(0xffu8, 0u8, 0xffu8, 0u8); 81];
    for c in -7..=7i32 {
        let diag_i = (c + 7) as u8;
        let mut pos = 0u8;
        for f in 0..9i32 {
            let r = f - c;
            if (0..9).contains(&r) {
                let sq_i = (f * 9 + r) as usize;
                sq_diags[sq_i].0 = diag_i;
                sq_diags[sq_i].1 = pos;
                pos += 1;
            }
        }
    }
    for s in 1..=15i32 {
        let diag_i = (15 + (s - 1)) as u8;
        let mut pos = 0u8;
        for f in 0..9i32 {
            let r = s - f;
            if (0..9).contains(&r) {
                let sq_i = (f * 9 + r) as usize;
                sq_diags[sq_i].2 = diag_i;
                sq_diags[sq_i].3 = pos;
                pos += 1;
            }
        }
    }

    let mut hand_lance_b_w = Box::new([0.0f64; 512]);
    let mut hand_lance_w_w = Box::new([0.0f64; 512]);
    let mut hand_rook_v_b_w = Box::new([0.0f64; 512]);
    let mut hand_rook_v_w_w = Box::new([0.0f64; 512]);
    let mut hand_rook_h_w = Box::new([0.0f64; 512]);
    let off9 = line_len_offset(9);
    for m in 0..512usize {
        let mut lb = 0.0f64;
        let mut lw = 0.0f64;
        let mut rvb = 0.0f64;
        let mut rvw = 0.0f64;
        let mut rh = 0.0f64;
        for d in 0..8 {
            let wl = f64::from(w[t.hand_lance_base + d]);
            lb += f64::from(t.hand_lance_b[m][d]) * wl;
            lw += f64::from(t.hand_lance_w[m][d]) * wl;

            let wr_up = f64::from(w[t.hand_rook_base + 3 * d]);
            let wr_dn = f64::from(w[t.hand_rook_base + 3 * d + 1]);
            let wr_h = f64::from(w[t.hand_rook_base + 3 * d + 2]);
            let lo = f64::from(t.line_lo[off9 + m][d]);
            let hi = f64::from(t.line_hi[off9 + m][d]);
            rvb += lo * wr_up + hi * wr_dn;
            rvw += hi * wr_up + lo * wr_dn;
            rh += f64::from(t.line9_both[m][d]) * wr_h;
        }
        hand_lance_b_w[m] = lb;
        hand_lance_w_w[m] = lw;
        hand_rook_v_b_w[m] = rvb;
        hand_rook_v_w_w[m] = rvw;
        hand_rook_h_w[m] = rh;
    }

    let mut hand_bishop_bs_b_w = Box::new([0.0f64; LINE_LUT_LEN]);
    let mut hand_bishop_bs_w_w = Box::new([0.0f64; LINE_LUT_LEN]);
    for idx in 0..LINE_LUT_LEN {
        let mut bb = 0.0f64;
        let mut bw = 0.0f64;
        for d in 0..8 {
            let wb_up = f64::from(w[t.hand_bishop_base + 2 * d]);
            let wb_dn = f64::from(w[t.hand_bishop_base + 2 * d + 1]);
            let lo = f64::from(t.line_lo[idx][d]);
            let hi = f64::from(t.line_hi[idx][d]);
            bb += lo * wb_up + hi * wb_dn;
            bw += hi * wb_up + lo * wb_dn;
        }
        hand_bishop_bs_b_w[idx] = bb;
        hand_bishop_bs_w_w[idx] = bw;
    }

    let mut hand_step_dirs_w = [[[(0.0f64, Bitboard::EMPTY); 6]; 4]; 2];
    for (ci, dst_c) in hand_step_dirs_w.iter_mut().enumerate() {
        for (ki, dst_k) in dst_c.iter_mut().enumerate() {
            let len = t.hand_step_len[ci][ki];
            for (dst_d, &(at, bb)) in dst_k.iter_mut().zip(&t.hand_step_dirs[ci][ki][..len]) {
                *dst_d = (f64::from(w[at as usize]), bb);
            }
        }
    }

    MobilityEvalTables {
        board_lance_prefix,
        board_rook_up_prefix,
        board_rook_dn_prefix,
        board_rook_h_prefix,
        board_dragon_up_prefix,
        board_dragon_dn_prefix,
        board_dragon_h_prefix,
        board_bishop_up_prefix,
        board_bishop_dn_prefix,
        board_horse_up_prefix,
        board_horse_dn_prefix,
        ray_lo_hi,
        sq_diags,
        hand_lance_b_w,
        hand_lance_w_w,
        hand_rook_v_b_w,
        hand_rook_v_w_w,
        hand_rook_h_w,
        hand_bishop_bs_b_w,
        hand_bishop_bs_w_w,
        hand_step_dirs_w,
    }
}

#[cfg(feature = "hce_mobility_107_57")]
pub(super) static MOB_EVAL: LazyLock<MobilityEvalTables> =
    LazyLock::new(build_mobility_eval_tables);
