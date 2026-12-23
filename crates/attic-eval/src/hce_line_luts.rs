use attic_state::{Color, PieceKind};

use super::{DiagSpec, LINE_LUT_LEN, drop_legal_rank, line_len_offset};

pub(super) struct LineLuts {
    pub(super) hand_lance_b: Box<[[u8; 8]; 512]>,
    pub(super) hand_lance_w: Box<[[u8; 8]; 512]>,
    pub(super) line_lo: Box<[[u8; 8]; LINE_LUT_LEN]>,
    pub(super) line_hi: Box<[[u8; 8]; LINE_LUT_LEN]>,
    pub(super) line9_both: Box<[[u8; 8]; 512]>,
    pub(super) diags: [DiagSpec; 30],
}

pub(super) fn build_line_luts() -> LineLuts {
    // Precompute 1D line LUTs for lengths L = 2..=9.
    let mut line_lo = Box::new([[0u8; 8]; LINE_LUT_LEN]);
    let mut line_hi = Box::new([[0u8; 8]; LINE_LUT_LEN]);
    for len in 2..=9usize {
        let base = line_len_offset(len);
        for mask in 0..(1usize << len) {
            let mut lo = [0u8; 8];
            let mut hi = [0u8; 8];
            for k in 0..len {
                if ((mask >> k) & 1) != 0 {
                    continue;
                }
                // Walk toward lower indices (k - 1, k - 2, ...)
                let mut d = 1usize;
                while d <= k {
                    lo[d - 1] += 1;
                    if ((mask >> (k - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
                // Walk toward higher indices (k + 1, k + 2, ...)
                let mut d = 1usize;
                while k + d < len {
                    hi[d - 1] += 1;
                    if ((mask >> (k + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
            line_lo[base + mask] = lo;
            line_hi[base + mask] = hi;
        }
    }

    let mut line9_both = Box::new([[0u8; 8]; 512]);
    let off9 = line_len_offset(9);
    for mask in 0..512usize {
        for d in 0..8 {
            line9_both[mask][d] = line_lo[off9 + mask][d] + line_hi[off9 + mask][d];
        }
    }

    // Hand lance LUTs on a 9-square file:
    // Black cannot drop on rank 0 (bit 0), and attacks toward lower ranks (r - d).
    // Note: an empty rank 0 cannot attack any r - d anyway, so Black's hand lance
    // is identical to `line_lo[off9 + mask]`! Similarly White cannot drop on rank 8
    // and attacks toward higher ranks (r + d), identical to `line_hi[off9 + mask]`!
    // We still compute explicitly from `drop_legal_rank` so the contract is obvious.
    let mut hand_lance_b = Box::new([[0u8; 8]; 512]);
    let mut hand_lance_w = Box::new([[0u8; 8]; 512]);
    for mask in 0..512usize {
        for r in 0..9usize {
            if ((mask >> r) & 1) != 0 {
                continue;
            }
            if drop_legal_rank(Color::Black, PieceKind::Lance, r as i32) {
                let mut d = 1usize;
                while d <= r {
                    hand_lance_b[mask][d - 1] += 1;
                    if ((mask >> (r - d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
            if drop_legal_rank(Color::White, PieceKind::Lance, r as i32) {
                let mut d = 1usize;
                while r + d < 9 {
                    hand_lance_w[mask][d - 1] += 1;
                    if ((mask >> (r + d)) & 1) != 0 {
                        break;
                    }
                    d += 1;
                }
            }
        }
    }

    // Build the 30 diagonal specs (15 `\` diagonals + 15 `/` diagonals of length >= 2).
    let mut diags = [DiagSpec {
        p0_shift: 0,
        p0_mask: 0,
        n_p0: 0,
        p1_b0: 0xff,
        p1_b1: 0xff,
        lut_base: 0,
        is_backslash: true,
    }; 30];
    let mut di = 0usize;

    // 15 `\` diagonals: f - r = c for c in -7..=7
    for c in -7..=7i32 {
        let mut sqs = Vec::with_capacity(9);
        for f in 0..9i32 {
            let r = f - c;
            if (0..9).contains(&r) {
                sqs.push((f as u8, r as u8));
            }
        }
        let len = sqs.len();
        debug_assert!((2..=9).contains(&len));
        let mut p0_shift = 0u8;
        let mut p0_mask = 0u64;
        let mut n_p0 = 0u8;
        let mut p1_b0 = 0xffu8;
        let mut p1_b1 = 0xffu8;
        for &(f, r) in &sqs {
            let idx_sq = f * 9 + r;
            if f < 7 {
                if n_p0 == 0 {
                    p0_shift = idx_sq;
                }
                p0_mask |= 1u64 << (idx_sq - p0_shift);
                n_p0 += 1;
            } else if f == 7 {
                p1_b0 = r;
            } else {
                p1_b1 = 9 + r;
            }
        }
        diags[di] = DiagSpec {
            p0_shift,
            p0_mask,
            n_p0,
            p1_b0,
            p1_b1,
            lut_base: line_len_offset(len) as u16,
            is_backslash: true,
        };
        di += 1;
    }

    // 15 `/` diagonals: f + r = s for s in 1..=15
    for s in 1..=15i32 {
        let mut sqs = Vec::with_capacity(9);
        for f in 0..9i32 {
            let r = s - f;
            if (0..9).contains(&r) {
                sqs.push((f as u8, r as u8));
            }
        }
        let len = sqs.len();
        debug_assert!((2..=9).contains(&len));
        let mut p0_shift = 0u8;
        let mut p0_mask = 0u64;
        let mut n_p0 = 0u8;
        let mut p1_b0 = 0xffu8;
        let mut p1_b1 = 0xffu8;
        for &(f, r) in &sqs {
            let idx_sq = f * 9 + r;
            if f < 7 {
                if n_p0 == 0 {
                    p0_shift = idx_sq;
                }
                p0_mask |= 1u64 << (idx_sq - p0_shift);
                n_p0 += 1;
            } else if f == 7 {
                p1_b0 = r;
            } else {
                p1_b1 = 9 + r;
            }
        }
        diags[di] = DiagSpec {
            p0_shift,
            p0_mask,
            n_p0,
            p1_b0,
            p1_b1,
            lut_base: line_len_offset(len) as u16,
            is_backslash: false,
        };
        di += 1;
    }
    assert_eq!(di, 30);

    LineLuts {
        hand_lance_b,
        hand_lance_w,
        line_lo,
        line_hi,
        line9_both,
        diags,
    }
}
