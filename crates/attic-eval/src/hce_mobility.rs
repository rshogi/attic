use attic_state::bitboard::{bishop_attacks, lance_attacks, rook_attacks};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, PieceKind, Position};

use super::hce_index_tables::TABLES;
use super::{
    DiagSpec, MAGIC_BS_P0, MAGIC_FS_P0, MAGIC_RANK_P0, NUM_MOBILITY, RANK0_P0_MASK, line_len_offset,
};

/// Accumulate an 8-byte row into an 8-element `u16` vector (auto-vectorizes to
/// a single SIMD add on both AVX2 and WASM SIMD128).
#[inline(always)]
fn add8_u16(acc: &mut [u16; 8], row: &[u8; 8]) {
    for i in 0..8 {
        acc[i] += u16::from(row[i]);
    }
}

/// Extract the 9-bit occupancy mask of rank `r` from `[p0, p1]`.
#[inline(always)]
pub(super) fn rank_occ_9(p0: u64, p1: u64, r: u32) -> usize {
    let lo7 = (((p0 >> r) & RANK0_P0_MASK).wrapping_mul(MAGIC_RANK_P0)) >> 56;
    let b7 = ((p1 >> r) & 1) << 7;
    let b8 = ((p1 >> (r + 9)) & 1) << 8;
    (lo7 | b7 | b8) as usize
}

/// Extract a diagonal's contiguous occupancy mask from `[p0, p1]`.
#[inline(always)]
pub(super) fn diag_occ(p0: u64, p1: u64, spec: &DiagSpec) -> usize {
    let mut m = if spec.n_p0 > 0 {
        let magic = if spec.is_backslash {
            MAGIC_BS_P0
        } else {
            MAGIC_FS_P0
        };
        (((p0 >> spec.p0_shift) & spec.p0_mask).wrapping_mul(magic)) >> 56
    } else {
        0
    };
    let mut shift = u32::from(spec.n_p0);
    if spec.p1_b0 != 0xff {
        m |= ((p1 >> spec.p1_b0) & 1) << shift;
        shift += 1;
    }
    if spec.p1_b1 != 0xff {
        m |= ((p1 >> spec.p1_b1) & 1) << shift;
    }
    m as usize
}

/// Integer mobility counts, exact and identical to [`extract_mobility`].
pub(super) fn extract_mobility_i32(pos: &Position) -> [i32; NUM_MOBILITY] {
    let mut mob = [0i32; NUM_MOBILITY];
    let t = &*TABLES;
    let board = pos.board();
    let occ = board.occupied();

    // -----------------------------------------------------------------------
    // 1. Board step pieces: branchless bitboard popcounts (zero per-piece loop)
    // -----------------------------------------------------------------------
    let bp = board.pieces_pattern(Color::Black, pat::PAWN);
    let wp = board.pieces_pattern(Color::White, pat::PAWN);
    mob[0] = (bp & t.not_r0).popcount() as i32 - (wp & t.not_r8).popcount() as i32;

    let bn = board.pieces_pattern(Color::Black, pat::KNIGHT);
    let wn = board.pieces_pattern(Color::White, pat::KNIGHT);
    mob[9] = ((bn & t.not_r01_f0).popcount() + (bn & t.not_r01_f8).popcount()) as i32
        - ((wn & t.not_r78_f0).popcount() + (wn & t.not_r78_f8).popcount()) as i32;

    let bs = board.pieces_pattern(Color::Black, pat::SILVER);
    let ws = board.pieces_pattern(Color::White, pat::SILVER);
    mob[10] = (bs & t.not_r0).popcount() as i32 - (ws & t.not_r8).popcount() as i32;
    mob[11] = ((bs & t.not_r0_f0).popcount() + (bs & t.not_r0_f8).popcount()) as i32
        - ((ws & t.not_r8_f0).popcount() + (ws & t.not_r8_f8).popcount()) as i32;
    mob[12] = ((bs & t.not_r8_f0).popcount() + (bs & t.not_r8_f8).popcount()) as i32
        - ((ws & t.not_r0_f0).popcount() + (ws & t.not_r0_f8).popcount()) as i32;

    // `pat::GOLD` already merges Gold, Tokin, ProLance, ProKnight, ProSilver.
    let bg = board.pieces_pattern(Color::Black, pat::GOLD);
    let wg = board.pieces_pattern(Color::White, pat::GOLD);
    mob[13] = (bg & t.not_r0).popcount() as i32 - (wg & t.not_r8).popcount() as i32;
    mob[14] = ((bg & t.not_r0_f0).popcount() + (bg & t.not_r0_f8).popcount()) as i32
        - ((wg & t.not_r8_f0).popcount() + (wg & t.not_r8_f8).popcount()) as i32;
    mob[15] = ((bg & t.not_f0).popcount() + (bg & t.not_f8).popcount()) as i32
        - ((wg & t.not_f0).popcount() + (wg & t.not_f8).popcount()) as i32;
    mob[16] = (bg & t.not_r8).popcount() as i32 - (wg & t.not_r0).popcount() as i32;

    let bk = board.pieces_pattern(Color::Black, pat::KING);
    let wk = board.pieces_pattern(Color::White, pat::KING);
    mob[17] = (bk & t.not_r0).popcount() as i32 - (wk & t.not_r8).popcount() as i32;
    mob[18] = ((bk & t.not_r0_f0).popcount() + (bk & t.not_r0_f8).popcount()) as i32
        - ((wk & t.not_r8_f0).popcount() + (wk & t.not_r8_f8).popcount()) as i32;
    mob[19] = ((bk & t.not_f0).popcount() + (bk & t.not_f8).popcount()) as i32
        - ((wk & t.not_f0).popcount() + (wk & t.not_f8).popcount()) as i32;
    mob[20] = ((bk & t.not_r8_f0).popcount() + (bk & t.not_r8_f8).popcount()) as i32
        - ((wk & t.not_r0_f0).popcount() + (wk & t.not_r0_f8).popcount()) as i32;
    mob[21] = (bk & t.not_r8).popcount() as i32 - (wk & t.not_r0).popcount() as i32;

    // -----------------------------------------------------------------------
    // 2. Board sliders (only ~4-8 pieces total on the board)
    // -----------------------------------------------------------------------
    let bl_base = t.board_lance_base;
    for sq in board.pieces_pattern(Color::Black, pat::LANCE).squares() {
        let k = lance_attacks(Color::Black, sq, occ).popcount() as usize;
        for slot_m in &mut mob[bl_base..bl_base + k] {
            *slot_m += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::LANCE).squares() {
        let k = lance_attacks(Color::White, sq, occ).popcount() as usize;
        for slot_m in &mut mob[bl_base..bl_base + k] {
            *slot_m -= 1;
        }
    }

    let b_lut = &*t.board_bishop_at;
    for sq in board.pieces_pattern(Color::Black, pat::BISHOP).squares() {
        let row = sq.index() as usize * 81;
        for target in bishop_attacks(sq, occ).squares() {
            mob[b_lut[row + target.index() as usize] as usize] += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::BISHOP).squares() {
        let sq_i = sq.index() as usize;
        for target in bishop_attacks(sq, occ).squares() {
            mob[b_lut[target.index() as usize * 81 + sq_i] as usize] -= 1;
        }
    }

    let r_lut = &*t.board_rook_at;
    for sq in board.pieces_pattern(Color::Black, pat::ROOK).squares() {
        let row = sq.index() as usize * 81;
        for target in rook_attacks(sq, occ).squares() {
            mob[r_lut[row + target.index() as usize] as usize] += 1;
        }
    }
    for sq in board.pieces_pattern(Color::White, pat::ROOK).squares() {
        let sq_i = sq.index() as usize;
        for target in rook_attacks(sq, occ).squares() {
            mob[r_lut[target.index() as usize * 81 + sq_i] as usize] -= 1;
        }
    }

    // Horse = diagonal rays (`board_bishop_at + 40`) + 4 orthogonal steps.
    let b_horse = board.pieces_pattern(Color::Black, pat::HORSE);
    let w_horse = board.pieces_pattern(Color::White, pat::HORSE);
    if !(b_horse | w_horse).is_empty() {
        mob[78] = (b_horse & t.not_r0).popcount() as i32 - (w_horse & t.not_r8).popcount() as i32;
        mob[79] = (b_horse & t.not_r8).popcount() as i32 - (w_horse & t.not_r0).popcount() as i32;
        mob[80] = ((b_horse & t.not_f0).popcount() + (b_horse & t.not_f8).popcount()) as i32
            - ((w_horse & t.not_f0).popcount() + (w_horse & t.not_f8).popcount()) as i32;
        for sq in b_horse.squares() {
            let row = sq.index() as usize * 81;
            for target in bishop_attacks(sq, occ).squares() {
                mob[b_lut[row + target.index() as usize] as usize + 40] += 1;
            }
        }
        for sq in w_horse.squares() {
            let sq_i = sq.index() as usize;
            for target in bishop_attacks(sq, occ).squares() {
                mob[b_lut[target.index() as usize * 81 + sq_i] as usize + 40] -= 1;
            }
        }
    }

    // Dragon = orthogonal rays (`board_rook_at + 43`) + 4 diagonal steps.
    let b_dragon = board.pieces_pattern(Color::Black, pat::DRAGON);
    let w_dragon = board.pieces_pattern(Color::White, pat::DRAGON);
    if !(b_dragon | w_dragon).is_empty() {
        mob[105] = ((b_dragon & t.not_r0_f0).popcount() + (b_dragon & t.not_r0_f8).popcount())
            as i32
            - ((w_dragon & t.not_r8_f0).popcount() + (w_dragon & t.not_r8_f8).popcount()) as i32;
        mob[106] = ((b_dragon & t.not_r8_f0).popcount() + (b_dragon & t.not_r8_f8).popcount())
            as i32
            - ((w_dragon & t.not_r0_f0).popcount() + (w_dragon & t.not_r0_f8).popcount()) as i32;
        for sq in b_dragon.squares() {
            let row = sq.index() as usize * 81;
            for target in rook_attacks(sq, occ).squares() {
                mob[r_lut[row + target.index() as usize] as usize + 43] += 1;
            }
        }
        for sq in w_dragon.squares() {
            let sq_i = sq.index() as usize;
            for target in rook_attacks(sq, occ).squares() {
                mob[r_lut[target.index() as usize * 81 + sq_i] as usize + 43] -= 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Hand pieces
    // -----------------------------------------------------------------------
    let bh = pos.hand(Color::Black);
    let wh = pos.hand(Color::White);
    let empty = Bitboard::FULL.and_not(occ);

    // 3a. Hand step pieces (Pawn, Knight, Silver, Gold): O(1) popcounts.
    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hands = [bh, wh];
    let pawn_bb = [bp, wp];
    for (ci, hand) in hands.iter().enumerate() {
        let sign: i32 = if ci == 0 { 1 } else { -1 };
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let count = hand.count(kind);
            if count == 0 {
                continue;
            }
            let w = sign * i32::from(count);
            let mut legal = empty & t.hand_step_legal[ci][ki];
            if kind == PieceKind::Pawn {
                legal = legal.and_not(pawn_bb[ci].fill_files());
            }
            let len = t.hand_step_len[ci][ki];
            for &(at, valid_from) in &t.hand_step_dirs[ci][ki][..len] {
                mob[at as usize] += w * (legal & valid_from).popcount() as i32;
            }
        }
    }

    // 3b. Hand sliders (Lance, Rook, Bishop): O(9)/O(18)/O(30) 1D line LUTs.
    let bl_cnt = i32::from(bh.count(PieceKind::Lance));
    let wl_cnt = i32::from(wh.count(PieceKind::Lance));
    let br_cnt = i32::from(bh.count(PieceKind::Rook));
    let wr_cnt = i32::from(wh.count(PieceKind::Rook));
    let bb_cnt = i32::from(bh.count(PieceKind::Bishop));
    let wb_cnt = i32::from(wh.count(PieceKind::Bishop));

    if (bl_cnt | wl_cnt | br_cnt | wr_cnt | bb_cnt | wb_cnt) != 0 {
        let [p0, p1] = occ.lanes();

        if (bl_cnt | wl_cnt | br_cnt | wr_cnt) != 0 {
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

            // Hand lance: 9 file lookups per held color.
            if bl_cnt > 0 {
                let mut acc = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut acc, &t.hand_lance_b[m]);
                }
                let base = t.hand_lance_base;
                for d in 0..8 {
                    mob[base + d] += bl_cnt * i32::from(acc[d]);
                }
            }
            if wl_cnt > 0 {
                let mut acc = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut acc, &t.hand_lance_w[m]);
                }
                let base = t.hand_lance_base;
                for d in 0..8 {
                    mob[base + d] -= wl_cnt * i32::from(acc[d]);
                }
            }

            // Hand rook: 9 file lookups (vertical) + 9 rank lookups (horizontal).
            if (br_cnt | wr_cnt) != 0 {
                let off9 = line_len_offset(9);
                let mut v_up = [0u16; 8];
                let mut v_dn = [0u16; 8];
                for &m in &file_occ {
                    add8_u16(&mut v_up, &t.line_lo[off9 + m]);
                    add8_u16(&mut v_dn, &t.line_hi[off9 + m]);
                }
                let base = t.hand_rook_base;
                for d in 0..8 {
                    let up = i32::from(v_up[d]);
                    let dn = i32::from(v_dn[d]);
                    mob[base + 3 * d] += br_cnt * up - wr_cnt * dn;
                    mob[base + 3 * d + 1] += br_cnt * dn - wr_cnt * up;
                }
                let net_r = br_cnt - wr_cnt;
                if net_r != 0 {
                    let mut h_acc = [0u16; 8];
                    for r in 0..9u32 {
                        let m = rank_occ_9(p0, p1, r);
                        add8_u16(&mut h_acc, &t.line9_both[m]);
                    }
                    for d in 0..8 {
                        mob[base + 3 * d + 2] += net_r * i32::from(h_acc[d]);
                    }
                }
            }
        }

        // Hand bishop: 30 diagonal lookups (15 `\` + 15 `/`).
        if (bb_cnt | wb_cnt) != 0 {
            let mut b_up = [0u16; 8];
            let mut b_dn = [0u16; 8];
            for spec in &t.diags {
                let idx = usize::from(spec.lut_base) + diag_occ(p0, p1, spec);
                if spec.is_backslash {
                    add8_u16(&mut b_up, &t.line_lo[idx]);
                    add8_u16(&mut b_dn, &t.line_hi[idx]);
                } else {
                    add8_u16(&mut b_up, &t.line_hi[idx]);
                    add8_u16(&mut b_dn, &t.line_lo[idx]);
                }
            }
            let base = t.hand_bishop_base;
            for d in 0..8 {
                let up = i32::from(b_up[d]);
                let dn = i32::from(b_dn[d]);
                mob[base + 2 * d] += bb_cnt * up - wb_cnt * dn;
                mob[base + 2 * d + 1] += bb_cnt * dn - wb_cnt * up;
            }
        }
    }

    mob
}

/// Mobility's 164 counts, from Black's point of view whichever side is to
/// move.
///
/// Black's pieces count positive either way; the caller negates the result
/// instead, which is what `evaluate_mobility.cpp:48-58` does at the other end.
pub fn extract_mobility(pos: &Position) -> [f32; NUM_MOBILITY] {
    extract_mobility_i32(pos).map(|v| v as f32)
}

// ---------------------------------------------------------------------------
// The search-facing surface
// ---------------------------------------------------------------------------
