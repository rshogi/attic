use attic_state::board::pat;
use attic_state::{Bitboard, Color, PieceKind, Position, Square};

use super::hce_fast_tables::MOB_EVAL;
use super::hce_index_tables::TABLES;
use super::hce_mobility::{diag_occ, rank_occ_9};
use super::{LINE_LUT_LEN, line_len_offset, weights};

/// Direct fused mobility evaluation: accumulates pre-weighted `f64` terms directly
/// from bitboard popcounts and 1D line LUTs without materializing `[i32; 164]` or
/// running slider attack bitboard loops.
#[cfg(feature = "hce_mobility_107_57")]
pub(super) fn evaluate_mobility_fast(pos: &Position) -> f64 {
    let t = &*TABLES;
    let e = &*MOB_EVAL;
    let w = &weights::WEIGHTS;
    let board = pos.board();
    let occ = board.occupied();
    let [p0, p1] = occ.lanes();

    let file_occ: [usize; 9] = [
        (p0 & 0x1ff) as usize,
        ((p0 >> 9) & 0x1ff) as usize,
        ((p0 >> 18) & 0x1ff) as usize,
        ((p0 >> 27) & 0x1ff) as usize,
        ((p0 >> 36) & 0x1ff) as usize,
        ((p0 >> 45) & 0x1ff) as usize,
        ((p0 >> 54) & 0x1ff) as usize,
        (p1 & 0x1ff) as usize,
        ((p1 >> 9) & 0x1ff) as usize,
    ];
    let off9 = line_len_offset(9);

    let mut sum = 0.0f64;

    // 1. Board step pieces
    let bp = board.pieces_pattern(Color::Black, pat::PAWN);
    let wp = board.pieces_pattern(Color::White, pat::PAWN);
    sum += f64::from(w[0])
        * f64::from((bp & t.not_r0).popcount() as i32 - (wp & t.not_r8).popcount() as i32);

    let bn = board.pieces_pattern(Color::Black, pat::KNIGHT);
    let wn = board.pieces_pattern(Color::White, pat::KNIGHT);
    sum += f64::from(w[9])
        * f64::from(
            ((bn & t.not_r01_f0).popcount() + (bn & t.not_r01_f8).popcount()) as i32
                - ((wn & t.not_r78_f0).popcount() + (wn & t.not_r78_f8).popcount()) as i32,
        );

    let bs = board.pieces_pattern(Color::Black, pat::SILVER);
    let ws = board.pieces_pattern(Color::White, pat::SILVER);
    sum += f64::from(w[10])
        * f64::from((bs & t.not_r0).popcount() as i32 - (ws & t.not_r8).popcount() as i32);
    sum += f64::from(w[11])
        * f64::from(
            ((bs & t.not_r0_f0).popcount() + (bs & t.not_r0_f8).popcount()) as i32
                - ((ws & t.not_r8_f0).popcount() + (ws & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[12])
        * f64::from(
            ((bs & t.not_r8_f0).popcount() + (bs & t.not_r8_f8).popcount()) as i32
                - ((ws & t.not_r0_f0).popcount() + (ws & t.not_r0_f8).popcount()) as i32,
        );

    let bg = board.pieces_pattern(Color::Black, pat::GOLD);
    let wg = board.pieces_pattern(Color::White, pat::GOLD);
    sum += f64::from(w[13])
        * f64::from((bg & t.not_r0).popcount() as i32 - (wg & t.not_r8).popcount() as i32);
    sum += f64::from(w[14])
        * f64::from(
            ((bg & t.not_r0_f0).popcount() + (bg & t.not_r0_f8).popcount()) as i32
                - ((wg & t.not_r8_f0).popcount() + (wg & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[15])
        * f64::from(
            ((bg & t.not_f0).popcount() + (bg & t.not_f8).popcount()) as i32
                - ((wg & t.not_f0).popcount() + (wg & t.not_f8).popcount()) as i32,
        );
    sum += f64::from(w[16])
        * f64::from((bg & t.not_r8).popcount() as i32 - (wg & t.not_r0).popcount() as i32);

    let bk = board.pieces_pattern(Color::Black, pat::KING);
    let wk = board.pieces_pattern(Color::White, pat::KING);
    sum += f64::from(w[17])
        * f64::from((bk & t.not_r0).popcount() as i32 - (wk & t.not_r8).popcount() as i32);
    sum += f64::from(w[18])
        * f64::from(
            ((bk & t.not_r0_f0).popcount() + (bk & t.not_r0_f8).popcount()) as i32
                - ((wk & t.not_r8_f0).popcount() + (wk & t.not_r8_f8).popcount()) as i32,
        );
    sum += f64::from(w[19])
        * f64::from(
            ((bk & t.not_f0).popcount() + (bk & t.not_f8).popcount()) as i32
                - ((wk & t.not_f0).popcount() + (wk & t.not_f8).popcount()) as i32,
        );
    sum += f64::from(w[20])
        * f64::from(
            ((bk & t.not_r8_f0).popcount() + (bk & t.not_r8_f8).popcount()) as i32
                - ((wk & t.not_r0_f0).popcount() + (wk & t.not_r0_f8).popcount()) as i32,
        );
    sum += f64::from(w[21])
        * f64::from((bk & t.not_r8).popcount() as i32 - (wk & t.not_r0).popcount() as i32);

    // 2. Board sliders via O(1) 1D ray-length lookups (zero attack-bitboard loops)
    for sq in board.pieces_pattern(Color::Black, pat::LANCE).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let k = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]].0 as usize;
        sum += e.board_lance_prefix[k];
    }
    for sq in board.pieces_pattern(Color::White, pat::LANCE).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let k = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]].1 as usize;
        sum -= e.board_lance_prefix[k];
    }

    for sq in board.pieces_pattern(Color::Black, pat::ROOK).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let (ku, kd) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
        let rm = rank_occ_9(p0, p1, r as u32);
        let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
        sum += e.board_rook_up_prefix[ku as usize]
            + e.board_rook_dn_prefix[kd as usize]
            + e.board_rook_h_prefix[kl as usize]
            + e.board_rook_h_prefix[kr as usize];
    }
    for sq in board.pieces_pattern(Color::White, pat::ROOK).squares() {
        let (f, r) = (sq.file() as usize, sq.rank() as usize);
        let (kd, ku) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
        let rm = rank_occ_9(p0, p1, r as u32);
        let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
        sum -= e.board_rook_up_prefix[ku as usize]
            + e.board_rook_dn_prefix[kd as usize]
            + e.board_rook_h_prefix[kl as usize]
            + e.board_rook_h_prefix[kr as usize];
    }

    let b_dragon = board.pieces_pattern(Color::Black, pat::DRAGON);
    let w_dragon = board.pieces_pattern(Color::White, pat::DRAGON);
    if !(b_dragon | w_dragon).is_empty() {
        sum += f64::from(w[105])
            * f64::from(
                ((b_dragon & t.not_r0_f0).popcount() + (b_dragon & t.not_r0_f8).popcount()) as i32
                    - ((w_dragon & t.not_r8_f0).popcount() + (w_dragon & t.not_r8_f8).popcount())
                        as i32,
            );
        sum += f64::from(w[106])
            * f64::from(
                ((b_dragon & t.not_r8_f0).popcount() + (b_dragon & t.not_r8_f8).popcount()) as i32
                    - ((w_dragon & t.not_r0_f0).popcount() + (w_dragon & t.not_r0_f8).popcount())
                        as i32,
            );
        for sq in b_dragon.squares() {
            let (f, r) = (sq.file() as usize, sq.rank() as usize);
            let (ku, kd) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
            let rm = rank_occ_9(p0, p1, r as u32);
            let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
            sum += e.board_dragon_up_prefix[ku as usize]
                + e.board_dragon_dn_prefix[kd as usize]
                + e.board_dragon_h_prefix[kl as usize]
                + e.board_dragon_h_prefix[kr as usize];
        }
        for sq in w_dragon.squares() {
            let (f, r) = (sq.file() as usize, sq.rank() as usize);
            let (kd, ku) = e.ray_lo_hi[r * LINE_LUT_LEN + off9 + file_occ[f]];
            let rm = rank_occ_9(p0, p1, r as u32);
            let (kl, kr) = e.ray_lo_hi[f * LINE_LUT_LEN + off9 + rm];
            sum -= e.board_dragon_up_prefix[ku as usize]
                + e.board_dragon_dn_prefix[kd as usize]
                + e.board_dragon_h_prefix[kl as usize]
                + e.board_dragon_h_prefix[kr as usize];
        }
    }

    let diag_ray_score =
        |sq: Square, is_black: bool, up_pre: &[f64; 9], dn_pre: &[f64; 9]| -> f64 {
            let (bs_i, bs_pos, fs_i, fs_pos) = e.sq_diags[sq.index() as usize];
            let mut s = 0.0f64;
            if bs_i != 0xff {
                let spec = &t.diags[bs_i as usize];
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                let (lo, hi) = e.ray_lo_hi[bs_pos as usize * LINE_LUT_LEN + idx];
                if is_black {
                    s += up_pre[lo as usize] + dn_pre[hi as usize];
                } else {
                    s += up_pre[hi as usize] + dn_pre[lo as usize];
                }
            }
            if fs_i != 0xff {
                let spec = &t.diags[fs_i as usize];
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                let (lo, hi) = e.ray_lo_hi[fs_pos as usize * LINE_LUT_LEN + idx];
                if is_black {
                    s += up_pre[hi as usize] + dn_pre[lo as usize];
                } else {
                    s += up_pre[lo as usize] + dn_pre[hi as usize];
                }
            }
            s
        };

    for sq in board.pieces_pattern(Color::Black, pat::BISHOP).squares() {
        sum += diag_ray_score(
            sq,
            true,
            &e.board_bishop_up_prefix,
            &e.board_bishop_dn_prefix,
        );
    }
    for sq in board.pieces_pattern(Color::White, pat::BISHOP).squares() {
        sum -= diag_ray_score(
            sq,
            false,
            &e.board_bishop_up_prefix,
            &e.board_bishop_dn_prefix,
        );
    }

    let b_horse = board.pieces_pattern(Color::Black, pat::HORSE);
    let w_horse = board.pieces_pattern(Color::White, pat::HORSE);
    if !(b_horse | w_horse).is_empty() {
        sum += f64::from(w[78])
            * f64::from(
                (b_horse & t.not_r0).popcount() as i32 - (w_horse & t.not_r8).popcount() as i32,
            );
        sum += f64::from(w[79])
            * f64::from(
                (b_horse & t.not_r8).popcount() as i32 - (w_horse & t.not_r0).popcount() as i32,
            );
        sum += f64::from(w[80])
            * f64::from(
                ((b_horse & t.not_f0).popcount() + (b_horse & t.not_f8).popcount()) as i32
                    - ((w_horse & t.not_f0).popcount() + (w_horse & t.not_f8).popcount()) as i32,
            );
        for sq in b_horse.squares() {
            sum += diag_ray_score(sq, true, &e.board_horse_up_prefix, &e.board_horse_dn_prefix);
        }
        for sq in w_horse.squares() {
            sum -= diag_ray_score(
                sq,
                false,
                &e.board_horse_up_prefix,
                &e.board_horse_dn_prefix,
            );
        }
    }

    // 3. Hand pieces
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    let empty = Bitboard::FULL.and_not(occ);

    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hands = [bh, wh];
    let pawn_bb = [bp, wp];
    for (ci, hand) in hands.iter().enumerate() {
        let sign = if ci == 0 { 1.0f64 } else { -1.0f64 };
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let count = hand.count(kind);
            if count == 0 {
                continue;
            }
            let mut legal = empty & t.hand_step_legal[ci][ki];
            if kind == PieceKind::Pawn {
                legal = legal.and_not(pawn_bb[ci].fill_files());
            }
            let len = t.hand_step_len[ci][ki];
            let mut sub = 0.0f64;
            for &(w_dir, valid_from) in &e.hand_step_dirs_w[ci][ki][..len] {
                sub += w_dir * f64::from((legal & valid_from).popcount());
            }
            sum += sign * f64::from(count) * sub;
        }
    }

    // 3b. Hand lance (9 f64 adds per held color)
    let bl_cnt = bh.count(PieceKind::Lance);
    if bl_cnt > 0 {
        let mut sub = 0.0f64;
        for &m in &file_occ {
            sub += e.hand_lance_b_w[m];
        }
        sum += f64::from(bl_cnt) * sub;
    }
    let wl_cnt = wh.count(PieceKind::Lance);
    if wl_cnt > 0 {
        let mut sub = 0.0f64;
        for &m in &file_occ {
            sub += e.hand_lance_w_w[m];
        }
        sum -= f64::from(wl_cnt) * sub;
    }

    // 3c. Hand rook (9 file + 9 rank f64 adds)
    let br_cnt = i32::from(bh.count(PieceKind::Rook));
    let wr_cnt = i32::from(wh.count(PieceKind::Rook));
    if (br_cnt | wr_cnt) != 0 {
        if br_cnt > 0 {
            let mut sub = 0.0f64;
            for &m in &file_occ {
                sub += e.hand_rook_v_b_w[m];
            }
            sum += f64::from(br_cnt) * sub;
        }
        if wr_cnt > 0 {
            let mut sub = 0.0f64;
            for &m in &file_occ {
                sub += e.hand_rook_v_w_w[m];
            }
            sum -= f64::from(wr_cnt) * sub;
        }
        let net_r = br_cnt - wr_cnt;
        if net_r != 0 {
            let mut sub = 0.0f64;
            for r in 0..9u32 {
                sub += e.hand_rook_h_w[rank_occ_9(p0, p1, r)];
            }
            sum += f64::from(net_r) * sub;
        }
    }

    // 3d. Hand bishop (30 diagonal f64 adds)
    let bb_cnt = i32::from(bh.count(PieceKind::Bishop));
    let wb_cnt = i32::from(wh.count(PieceKind::Bishop));
    if (bb_cnt | wb_cnt) != 0 {
        let mut sub_b = 0.0f64;
        let mut sub_w = 0.0f64;
        for spec in &t.diags {
            let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
            if spec.is_backslash {
                sub_b += e.hand_bishop_bs_b_w[idx];
                sub_w += e.hand_bishop_bs_w_w[idx];
            } else {
                sub_b += e.hand_bishop_bs_w_w[idx];
                sub_w += e.hand_bishop_bs_b_w[idx];
            }
        }
        sum += f64::from(bb_cnt) * sub_b - f64::from(wb_cnt) * sub_w;
    }

    sum
}
