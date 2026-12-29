//! Entering-king state counters, 39-row entering-king feature masks, and 11-bucket
//! progress/entering-king selection (`pieces.cpp` tables and bucket logic).

use attic_state::board::pat;
use attic_state::{Bitboard, Color, Hand, PieceKind, Position};

use super::model::{FE_OLD_END, Model, SQ_NB};
use super::snapshot::{Snapshot, inv};

/// `kpp_board_index` indexed by YaneuraOu piece code (`0..32`). Promoted minors fold onto
/// gold (`738`/`819`) here; `split_offset` in `pieces.rs` separates them for the FT.
pub const BOARD_INDEX: [(u16, u16); 32] = {
    const P: [(u16, u16); 15] = [
        (0, 0),       // NO_PIECE
        (90, 171),    // PAWN
        (252, 333),   // LANCE
        (414, 495),   // KNIGHT
        (576, 657),   // SILVER
        (900, 981),   // BISHOP
        (1224, 1305), // ROOK
        (738, 819),   // GOLD
        (1548, 1629), // KING
        (738, 819),   // PRO_PAWN
        (738, 819),   // PRO_LANCE
        (738, 819),   // PRO_KNIGHT
        (738, 819),   // PRO_SILVER
        (1062, 1143), // HORSE
        (1386, 1467), // DRAGON
    ];
    let mut table = [(0u16, 0u16); 32];
    let mut i = 0;
    while i < 15 {
        table[i] = P[i];
        table[16 + i] = (P[i].1, P[i].0);
        i += 1;
    }
    table
};

/// Hand piece order matching `pieces.cpp::handTypes` (`PAWN..GOLD, BISHOP, ROOK`), with
/// `(PieceKind, fb_for_black, fw_for_black)`.
pub const HAND_TYPES: [(PieceKind, u16, u16); 7] = [
    (PieceKind::Pawn, 1, 20),
    (PieceKind::Lance, 39, 44),
    (PieceKind::Knight, 49, 54),
    (PieceKind::Silver, 59, 64),
    (PieceKind::Gold, 69, 74),
    (PieceKind::Bishop, 79, 82),
    (PieceKind::Rook, 85, 88),
];

/// Board piece types in exact `pieces.cpp::progress_bucket` summation order.
const PROGRESS_BOARD_TYPES: [u8; 13] = [1, 2, 3, 4, 7, 5, 6, 9, 10, 11, 12, 13, 14];

/// Exact `thresholds[k] * 2^48` boundary integers from `pieces.cpp::ThresholdUnits`.
const THRESHOLD_UNITS: [i64; 7] = [
    -547_724_999_000_064,
    -309_231_873_949_696,
    -143_784_616_656_896,
    0,
    143_784_616_656_896,
    309_231_873_949_696,
    547_724_999_000_064,
];

const fn ek_camp_bin(k: usize) -> u8 {
    if k <= 2 {
        0
    } else if k <= 4 {
        1
    } else if k <= 6 {
        2
    } else if k == 7 {
        3
    } else if k == 8 {
        4
    } else if k == 9 {
        5
    } else {
        6
    }
}

const fn ek_margin_bin(m: i32) -> u8 {
    if m <= -10 {
        0
    } else if m <= -6 {
        1
    } else if m <= 2 {
        (m + 7) as u8
    } else if m <= 5 {
        10
    } else {
        11
    }
}

const EK_CAMP_BITS: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut k = 0;
    while k < 256 {
        t[k] = 1u64 << ek_camp_bin(k);
        k += 1;
    }
    t
};

const EK_MARGIN_BITS: [[u64; 256]; 2] = {
    let mut t = [[0u64; 256]; 2];
    let mut us = 0;
    while us < 2 {
        let mut pts = 0;
        while pts < 256 {
            let m = pts as i32 - (28 - us as i32);
            t[us][pts] = 1u64 << (14 + ek_margin_bin(m));
            pts += 1;
        }
        us += 1;
    }
    t
};

/// Per-piece incremental contribution to packed `EkCounts`, indexed by `[rank][yo_code]`.
pub const CONTRIBUTIONS: [[u64; 32]; 9] = {
    let mut t = [[0u64; 32]; 9];
    let mut rank = 0;
    while rank < 9 {
        let mut i = 1usize;
        while i < 32 {
            let side = i >> 4;
            let pt = i & 15;
            if pt != 0 && pt < 15 {
                let camp = if side != 0 { rank >= 6 } else { rank <= 2 };
                let pts: u32 = if pt == 5 || pt == 6 || pt == 13 || pt == 14 {
                    5
                } else {
                    1
                };
                let value: u32 = if pt == 8 {
                    (camp as u32) << 24
                } else {
                    (pts << 16) + if camp { (pts << 8) + 1 } else { 0 }
                };
                t[rank][i] = (value as u64) << (32 * side);
            }
            i += 1;
        }
        rank += 1;
    }
    t
};

const ENEMY_FIELD: [Bitboard; 2] = {
    let mut b_raw = 0u128;
    let mut w_raw = 0u128;
    let mut sq = 0usize;
    while sq < SQ_NB {
        let rank = sq % 9;
        if rank <= 2 {
            b_raw |= 1u128 << sq;
        }
        if rank >= 6 {
            w_raw |= 1u128 << sq;
        }
        sq += 1;
    }
    [Bitboard::from_raw(b_raw), Bitboard::from_raw(w_raw)]
};

/// Packed entering-king counters: lower 32 bits = Black, upper 32 bits = White.
/// Each 32-bit half packs `[camp: u8, points: u8, total: u8, entered: u8]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EkCounts(pub u64);

impl EkCounts {
    #[inline]
    pub const fn side(self, c: usize) -> u32 {
        (self.0 >> (32 * c)) as u32
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProgressState {
    pub units: i64,
    pub bucket: usize,
}

#[inline]
pub const fn ek_mask(counts: EkCounts, us: usize) -> u64 {
    let self_bits = counts.side(us);
    let other_bits = counts.side(1 - us);
    let need = (28 - us) as u8;
    let bonus = if ((self_bits >> 24) != 0) && (((self_bits >> 16) as u8) >= need) {
        1u64 << 38
    } else {
        0
    };
    EK_CAMP_BITS[(self_bits & 0xff) as usize]
        | (EK_CAMP_BITS[(other_bits & 0xff) as usize] << 7)
        | EK_MARGIN_BITS[us][((self_bits >> 8) & 0xff) as usize]
        | (EK_MARGIN_BITS[1 - us][((other_bits >> 8) & 0xff) as usize] << 12)
        | bonus
}

/// Entering-king bucket (`8..=10`), or `None` when neither king is in enemy camp.
#[inline]
pub const fn entering_bucket_from(bk: usize, wk_inv: usize, stm: Color) -> Option<usize> {
    let b_ek = (bk % 9) <= 2;
    let w_ek = (wk_inv % 9) <= 2;
    if !b_ek && !w_ek {
        return None;
    }
    let (own_ek, opp_ek) = match stm {
        Color::Black => (b_ek, w_ek),
        Color::White => (w_ek, b_ek),
    };
    Some(if own_ek {
        if opp_ek { 10 } else { 9 }
    } else {
        8
    })
}

#[inline]
pub fn entering_bucket(kings: [usize; 2], stm: Color) -> Option<usize> {
    entering_bucket_from(kings[0], inv(kings[1]), stm)
}

#[inline]
pub fn bounded_progress_bucket(units: i64) -> Option<usize> {
    const MARGIN: i64 = (1i64 << 38) + (1i64 << 32);
    const SPAN: u64 = 2u64 * (MARGIN as u64);
    let mut bucket = 0usize;
    let mut near_edge = false;
    for edge in THRESHOLD_UNITS {
        bucket += usize::from(units >= edge);
        near_edge |= (units as u64).wrapping_sub(edge.wrapping_sub(MARGIN) as u64) <= SPAN;
    }
    if near_edge { None } else { Some(bucket) }
}

/// Exact f32 progress bucket in `pieces.cpp::progress_bucket` summation order.
pub fn progress_bucket_exact(snapshot: &Snapshot, net: &Model, bk: usize, wk_inv: usize) -> usize {
    let bw = &net.progress[bk * FE_OLD_END..(bk + 1) * FE_OLD_END];
    let ww = &net.progress[wk_inv * FE_OLD_END..(wk_inv + 1) * FE_OLD_END];
    let mut sum = 0.0f32;

    for &pt in &PROGRESS_BOARD_TYPES {
        for c in 0u8..2 {
            let code = pt + 16 * c;
            let (fb, fw) = BOARD_INDEX[usize::from(code)];
            let (fb, fw) = (usize::from(fb), usize::from(fw));
            for sq in snapshot.non_king.squares() {
                let s = usize::from(sq.index());
                if snapshot.codes[s] == code {
                    sum += bw[fb + s];
                    sum += ww[fw + inv(s)];
                }
            }
        }
    }

    for c in 0..2 {
        let hand = snapshot.hands[c];
        for &(kind, f, e) in &HAND_TYPES {
            let (fb, fw) = if c == 0 {
                (usize::from(f), usize::from(e))
            } else {
                (usize::from(e), usize::from(f))
            };
            let n = usize::from(hand.count(kind));
            for i in 0..n {
                sum += bw[fb + i];
                sum += ww[fw + i];
            }
        }
    }

    let p = 1.0f32 / (1.0f32 + (-sum).exp());
    ((p * 8.0f32) as usize).min(7)
}

#[inline]
fn hand_points(h: Hand) -> u32 {
    u32::from(h.count(PieceKind::Pawn))
        + u32::from(h.count(PieceKind::Lance))
        + u32::from(h.count(PieceKind::Knight))
        + u32::from(h.count(PieceKind::Silver))
        + u32::from(h.count(PieceKind::Gold))
        + 5 * (u32::from(h.count(PieceKind::Bishop)) + u32::from(h.count(PieceKind::Rook)))
}

/// Computes `EkCounts` directly from `pos`.
pub fn count_ek(pos: &Position) -> EkCounts {
    let board = pos.board();
    let mut out = 0u64;
    for (ci, c) in [Color::Black, Color::White].into_iter().enumerate() {
        let zone = ENEMY_FIELD[ci];
        let king = board.pieces_pattern(c, pat::KING);
        let non_king = board.pieces_color(c).and_not(king);
        let big = board.pieces_pattern(c, pat::BISHOP)
            | board.pieces_pattern(c, pat::HORSE)
            | board.pieces_pattern(c, pat::ROOK)
            | board.pieces_pattern(c, pat::DRAGON);
        let hand = hand_points(*pos.hand(c));
        let camp = (non_king & zone).popcount();
        let points = hand + camp + 4 * (big & zone).popcount();
        let total = hand + non_king.popcount() + 4 * big.popcount();
        let entered = (king & zone).popcount();
        let packed = camp | (points << 8) | (total << 16) | (entered << 24);
        out |= u64::from(packed) << (32 * ci);
    }
    EkCounts(out)
}
