//! Full Threat (216,720 rows) indexing tables and full-board threat extraction.

use std::mem::MaybeUninit;
use std::sync::OnceLock;

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
    lance_attacks, pawn_attacks, rook_attacks, silver_attacks,
};
use attic_state::{Bitboard, Color, Square};

use super::model::{SQ_NB, THREAT_ROWS};
use super::snapshot::{Snapshot, mir};
pub use super::threat_delta::{ThreatChanges, changed_threats};

/// Maximum threat features in any legal position (`40 * 8 = 320 <= 512`).
pub const MAX_THREATS: usize = 512;

#[derive(Clone, Copy, Default)]
pub struct BasePair {
    pub black: u32,
    pub white: u32,
}

pub struct ThreatTables {
    pub attack_offsets: Box<[[[u32; SQ_NB]; SQ_NB]; 14]>,
    pub bases: [[BasePair; 32]; 32],
    pub pattern: [u8; 32],
}

static TABLES: OnceLock<ThreatTables> = OnceLock::new();

#[inline]
pub fn tables() -> &'static ThreatTables {
    TABLES.get_or_init(build_tables)
}

/// YaneuraOu `PieceType` (0..15) -> 9-class threat kind (or -1 for empty/king).
const KIND_BY_PT: [i8; 16] = [-1, 0, 1, 2, 3, 5, 6, 4, -1, 4, 4, 4, 4, 7, 8, -1];

fn empty_attacks_by_class(c: Color, class: usize, sq: Square) -> Bitboard {
    match class {
        0 => pawn_attacks(c, sq),
        1 => lance_attacks(c, sq, Bitboard::EMPTY),
        2 => knight_attacks(c, sq),
        3 => silver_attacks(c, sq),
        4 => gold_attacks(c, sq),
        5 => bishop_attacks(sq, Bitboard::EMPTY),
        6 => rook_attacks(sq, Bitboard::EMPTY),
        7 => horse_attacks(sq, Bitboard::EMPTY),
        8 => dragon_attacks(sq, Bitboard::EMPTY),
        _ => unreachable!(),
    }
}

fn build_tables() -> ThreatTables {
    let mut attack_offsets = Box::new([[[0u32; SQ_NB]; SQ_NB]; 14]);
    let mut width = [0u32; 9];

    for t in 0..14 {
        let color = if t < 9 { Color::Black } else { Color::White };
        let class = t % 9;
        let table = &mut attack_offsets[t];
        let mut n = 0u32;
        for (i, row) in table.iter_mut().enumerate() {
            let from = Square::from_index(i as u8).expect("valid square");
            for to in empty_attacks_by_class(color, class, from).squares() {
                row[usize::from(to.index())] = n;
                n += 1;
            }
        }
        if t < 9 {
            width[t] = n;
        } else {
            assert_eq!(width[t - 9], n);
        }
        let orig = *table;
        for i in 0..SQ_NB {
            let mi = mir(i);
            for j in 0..SQ_NB {
                let mj = mir(j);
                table[i][j] = orig[i][j] | (orig[mi][mj] << 16);
            }
        }
    }

    let mut start = [[[[0u32; 9]; 2]; 9]; 2];
    let mut total = 0u32;
    for by_src in &mut start {
        for (src, by_def) in by_src.iter_mut().enumerate() {
            for by_dst in by_def {
                for slot in by_dst {
                    *slot = total;
                    total += width[src];
                }
            }
        }
    }
    assert_eq!(total as usize, THREAT_ROWS);

    let mut pattern = [0u8; 32];
    let mut bases = [[BasePair::default(); 32]; 32];
    for a in 0..32usize {
        let src = KIND_BY_PT[a & 15];
        if src < 0 {
            continue;
        }
        let src = src as usize;
        let ac = a >> 4;
        pattern[a] = (src + if ac == 1 && src < 5 { 9 } else { 0 }) as u8;
        for d in 0..32usize {
            let dst = KIND_BY_PT[d & 15];
            if dst < 0 {
                continue;
            }
            let dst = dst as usize;
            let dc = d >> 4;
            bases[a][d] = BasePair {
                black: start[ac][src][dc][dst],
                white: start[1 - ac][src][1 - dc][dst] + width[src] - 1,
            };
        }
    }

    ThreatTables {
        attack_offsets,
        bases,
        pattern,
    }
}

/// Attacks of piece code `code` (YaneuraOu Piece encoding) from `sq` with `occ`.
#[inline(always)]
pub fn attacks_by_code(code: u8, sq: Square, occ: Bitboard) -> Bitboard {
    let c = if code >= 16 {
        Color::White
    } else {
        Color::Black
    };
    match code & 15 {
        1 => pawn_attacks(c, sq),
        2 => lance_attacks(c, sq, occ),
        3 => knight_attacks(c, sq),
        4 => silver_attacks(c, sq),
        5 => bishop_attacks(sq, occ),
        6 => rook_attacks(sq, occ),
        8 => king_attacks(c, sq),
        13 => horse_attacks(sq, occ),
        14 => dragon_attacks(sq, occ),
        _ => gold_attacks(c, sq),
    }
}

/// Uninitialized scratch buffer for full threat lists (avoids 4 KiB stack zeroing).
pub struct ThreatScratch {
    rows: [[MaybeUninit<u32>; MAX_THREATS]; 2],
    count: usize,
}

impl ThreatScratch {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            rows: [[const { MaybeUninit::uninit() }; MAX_THREATS]; 2],
            count: 0,
        }
    }

    #[inline(always)]
    pub fn slice(&self, side: usize) -> &[u32] {
        // SAFETY: first `self.count` elements were written by `threat_features`.
        unsafe { std::slice::from_raw_parts(self.rows[side].as_ptr().cast(), self.count) }
    }
}

/// Full threat row list for `snapshot` (both perspectives).
pub fn threat_features(snapshot: &Snapshot, kings: [usize; 2], out: &mut ThreatScratch) {
    let tbl = tables();
    let shift_b = if kings[0] >= 45 { 16 } else { 0 };
    let shift_w = if (80 - kings[1]) >= 45 { 16 } else { 0 };
    let occ = snapshot.occupied;
    let active = snapshot.non_king;
    let mut count = 0usize;

    for from_sq in active.squares() {
        let from = usize::from(from_sq.index());
        let pc = usize::from(snapshot.codes[from]);
        let row = &tbl.attack_offsets[usize::from(tbl.pattern[pc])][from];
        let targets = attacks_by_code(pc as u8, from_sq, occ) & active;
        for to_sq in targets.squares() {
            let to = usize::from(to_sq.index());
            let base = tbl.bases[pc][usize::from(snapshot.codes[to])];
            let packed = row[to];
            out.rows[0][count].write(base.black + ((packed >> shift_b) & 0xffff));
            out.rows[1][count].write(base.white - ((packed >> shift_w) & 0xffff));
            count += 1;
        }
    }
    out.count = count;
}
