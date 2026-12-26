//! HalfKaHmMerged piece + entering-king state feature extraction and incremental diffing.

use std::mem::MaybeUninit;

use attic_state::{Bitboard, Hand, PieceKind, Position};

use super::model::{
    EK_STATE_ACTIVE, EK_STATE_BASE, FE_OLD_END, KING_STRIDE, MAX_PIECE_FEATURES, Model, SQ_NB,
};
use super::progress::{
    BOARD_INDEX, CONTRIBUTIONS, HAND_TYPES, bounded_progress_bucket, ek_mask, entering_bucket_from,
    progress_bucket_exact,
};
pub use super::progress::{EkCounts, ProgressState, count_ek, entering_bucket};
use super::snapshot::{Snapshot, inv, mir};

const MIRROR_TABLE: [[u8; SQ_NB]; 2] = {
    let mut t = [[0u8; SQ_NB]; 2];
    let mut i = 0;
    while i < SQ_NB {
        t[0][i] = i as u8;
        t[1][i] = mir(i) as u8;
        i += 1;
    }
    t
};

/// Separate FT plane offset for promoted minor pieces (`PRO_PAWN..=PRO_SILVER`).
#[inline]
const fn split_offset(code: u8) -> usize {
    let pt = (code & 15) as usize;
    if pt >= 9 && pt <= 12 {
        810 + 162 * (pt - 9)
    } else {
        0
    }
}

#[inline]
fn append_mask_uninit(
    rows: &mut [MaybeUninit<u32>; MAX_PIECE_FEATURES],
    count: &mut usize,
    mut mask: u64,
) {
    while mask != 0 {
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        rows[*count].write(EK_STATE_BASE as u32 + bit);
        *count += 1;
    }
}

#[inline]
fn append_mask(rows: &mut [u32; MAX_PIECE_FEATURES], count: &mut usize, mut mask: u64) {
    while mask != 0 {
        let bit = mask.trailing_zeros();
        mask &= mask - 1;
        rows[*count] = EK_STATE_BASE as u32 + bit;
        *count += 1;
    }
}

pub struct PieceFeatureList {
    pub rows: [[u32; MAX_PIECE_FEATURES]; 2],
    pub counts: [usize; 2],
    pub progress: ProgressState,
    pub ek_state: EkCounts,
}

/// Extracts all piece + EK state rows and progress/bucket for `snapshot` (`pos`).
pub fn piece_features(
    pos: &Position,
    snapshot: &Snapshot,
    kings: [usize; 2],
    net: &Model,
) -> PieceFeatureList {
    let bk = kings[0];
    let wk_inv = inv(kings[1]);
    let map_b = &MIRROR_TABLE[usize::from(bk >= 45)];
    let map_w = &MIRROR_TABLE[usize::from(wk_inv >= 45)];
    let base_b = (usize::from(map_b[bk]) * KING_STRIDE) as u32;
    let base_w = (usize::from(map_w[wk_inv]) * KING_STRIDE) as u32;

    let ek_bucket = entering_bucket_from(bk, wk_inv, pos.side_to_move());
    let use_units = ek_bucket.is_none() && !net.progress_units.is_empty();
    let (bu, wu) = if use_units {
        (
            &net.progress_units[bk * FE_OLD_END..(bk + 1) * FE_OLD_END],
            &net.progress_units[wk_inv * FE_OLD_END..(wk_inv + 1) * FE_OLD_END],
        )
    } else {
        (&[][..], &[][..])
    };

    let mut rows = [[0u32; MAX_PIECE_FEATURES]; 2];
    let mut count = 0usize;
    let mut units = 0i64;

    for sq in snapshot.occupied.squares() {
        let s = usize::from(sq.index());
        let code = snapshot.codes[s];
        if (code & 15) == 8 {
            rows[0][count] = base_b + (KING_STRIDE - 81 + usize::from(map_b[s])) as u32;
            rows[1][count] = base_w + (KING_STRIDE - 81 + usize::from(map_w[inv(s)])) as u32;
            count += 1;
        } else {
            let (fb, fw) = BOARD_INDEX[usize::from(code)];
            let (fb, fw) = (usize::from(fb), usize::from(fw));
            let off = split_offset(code);
            rows[0][count] = base_b + (fb + off + usize::from(map_b[s])) as u32;
            rows[1][count] = base_w + (fw + off + usize::from(map_w[inv(s)])) as u32;
            count += 1;
            if use_units {
                units = units.wrapping_add(bu[fb + s]).wrapping_add(wu[fw + inv(s)]);
            }
        }
    }

    for c in 0..2 {
        let hand = snapshot.hands[c];
        if hand == Hand::empty() {
            continue;
        }
        for &(kind, f, e) in &HAND_TYPES {
            let n = usize::from(hand.count(kind));
            if n == 0 {
                continue;
            }
            let (fb, fw) = if c == 0 {
                (usize::from(f), usize::from(e))
            } else {
                (usize::from(e), usize::from(f))
            };
            for i in 0..n {
                rows[0][count] = base_b + (fb + i) as u32;
                rows[1][count] = base_w + (fw + i) as u32;
                count += 1;
                if use_units {
                    units = units.wrapping_add(bu[fb + i]).wrapping_add(wu[fw + i]);
                }
            }
        }
    }

    let ek_state = count_ek(pos);
    let mut counts = [count, count];
    for c in 0..2 {
        append_mask(&mut rows[c], &mut counts[c], ek_mask(ek_state, c));
        debug_assert!(
            counts[c] == count + EK_STATE_ACTIVE || counts[c] == count + EK_STATE_ACTIVE + 1
        );
    }

    let bucket = if let Some(b) = ek_bucket {
        b
    } else if use_units {
        bounded_progress_bucket(units)
            .unwrap_or_else(|| progress_bucket_exact(snapshot, net, bk, wk_inv))
    } else {
        progress_bucket_exact(snapshot, net, bk, wk_inv)
    };

    PieceFeatureList {
        rows,
        counts,
        progress: ProgressState { units, bucket },
        ek_state,
    }
}

pub struct PieceChanges {
    pub plus: [MaybeUninit<u32>; MAX_PIECE_FEATURES],
    pub minus: [MaybeUninit<u32>; MAX_PIECE_FEATURES],
    pub added: usize,
    pub removed: usize,
}

impl PieceChanges {
    #[inline]
    pub const fn uninit() -> Self {
        Self {
            plus: [MaybeUninit::uninit(); MAX_PIECE_FEATURES],
            minus: [MaybeUninit::uninit(); MAX_PIECE_FEATURES],
            added: 0,
            removed: 0,
        }
    }

    #[inline]
    pub fn added_slice(&self) -> &[u32] {
        // SAFETY: `plus[..added]` is initialized before slicing.
        unsafe { std::slice::from_raw_parts(self.plus.as_ptr().cast::<u32>(), self.added) }
    }

    #[inline]
    pub fn removed_slice(&self) -> &[u32] {
        // SAFETY: `minus[..removed]` is initialized before slicing.
        unsafe { std::slice::from_raw_parts(self.minus.as_ptr().cast::<u32>(), self.removed) }
    }
}

/// Computes incremental piece + EK state row deltas moving from `old` to `cur`.
#[allow(clippy::too_many_arguments)]
pub fn changed_pieces<const ROWS_ONLY: bool>(
    pos: &Position,
    old: &Snapshot,
    cur: &Snapshot,
    kings: [usize; 2],
    changed: Bitboard,
    net: &Model,
    diff: &mut [PieceChanges; 2],
    progress: &mut ProgressState,
) -> EkCounts {
    let bk = kings[0];
    let wk_inv = inv(kings[1]);
    let map_b = &MIRROR_TABLE[usize::from(bk >= 45)];
    let map_w = &MIRROR_TABLE[usize::from(wk_inv >= 45)];
    let base_b = (usize::from(map_b[bk]) * KING_STRIDE) as u32;
    let base_w = (usize::from(map_w[wk_inv]) * KING_STRIDE) as u32;

    let ek_bucket = entering_bucket_from(bk, wk_inv, pos.side_to_move());
    let fast = !ROWS_ONLY && ek_bucket.is_none() && !net.progress_units.is_empty();
    let (bu, wu) = if fast {
        (
            &net.progress_units[bk * FE_OLD_END..(bk + 1) * FE_OLD_END],
            &net.progress_units[wk_inv * FE_OLD_END..(wk_inv + 1) * FE_OLD_END],
        )
    } else {
        (&[][..], &[][..])
    };

    let mut added = 0usize;
    let mut removed = 0usize;
    let mut units = progress.units;
    let mut ek = old.ek_state;

    macro_rules! update_row {
        ($add:expr, $b:expr, $w:expr, $pb:expr, $pw:expr) => {{
            let val = if fast {
                bu[$pb].wrapping_add(wu[$pw])
            } else {
                0
            };
            if $add {
                diff[0].plus[added].write(base_b + ($b) as u32);
                diff[1].plus[added].write(base_w + ($w) as u32);
                added += 1;
                units = units.wrapping_add(val);
            } else {
                diff[0].minus[removed].write(base_b + ($b) as u32);
                diff[1].minus[removed].write(base_w + ($w) as u32);
                removed += 1;
                units = units.wrapping_sub(val);
            }
        }};
    }

    for sq in changed.squares() {
        let s = usize::from(sq.index());
        let old_pc = old.codes[s];
        let new_pc = cur.codes[s];
        let table = &CONTRIBUTIONS[s % 9];
        ek.0 =
            ek.0.wrapping_add(table[usize::from(new_pc)])
                .wrapping_sub(table[usize::from(old_pc)]);

        if old_pc != 0 {
            if ROWS_ONLY && (old_pc & 15) == 8 {
                update_row!(
                    false,
                    KING_STRIDE - 81 + usize::from(map_b[s]),
                    KING_STRIDE - 81 + usize::from(map_w[inv(s)]),
                    0,
                    0
                );
            } else {
                let (fb, fw) = BOARD_INDEX[usize::from(old_pc)];
                let (fb, fw) = (usize::from(fb), usize::from(fw));
                let off = split_offset(old_pc);
                update_row!(
                    false,
                    fb + off + usize::from(map_b[s]),
                    fw + off + usize::from(map_w[inv(s)]),
                    fb + s,
                    fw + inv(s)
                );
            }
        }
        if new_pc != 0 {
            if ROWS_ONLY && (new_pc & 15) == 8 {
                update_row!(
                    true,
                    KING_STRIDE - 81 + usize::from(map_b[s]),
                    KING_STRIDE - 81 + usize::from(map_w[inv(s)]),
                    0,
                    0
                );
            } else {
                let (fb, fw) = BOARD_INDEX[usize::from(new_pc)];
                let (fb, fw) = (usize::from(fb), usize::from(fw));
                let off = split_offset(new_pc);
                update_row!(
                    true,
                    fb + off + usize::from(map_b[s]),
                    fw + off + usize::from(map_w[inv(s)]),
                    fb + s,
                    fw + inv(s)
                );
            }
        }
    }

    for c in 0..2 {
        let before = old.hands[c];
        let after = cur.hands[c];
        if before == after {
            continue;
        }
        for &(kind, f, e) in &HAND_TYPES {
            let n = usize::from(before.count(kind));
            let m = usize::from(after.count(kind));
            if n == m {
                continue;
            }
            let pts: i64 = match kind {
                PieceKind::Bishop | PieceKind::Rook => 5,
                _ => 1,
            };
            let delta_bits = ((m as i64 - n as i64) * pts * 0x10100i64) as u64;
            ek.0 = ek.0.wrapping_add(delta_bits << (32 * c));
            let (fb, fw) = if c == 0 {
                (usize::from(f), usize::from(e))
            } else {
                (usize::from(e), usize::from(f))
            };
            let lo = n.min(m);
            let hi = n.max(m);
            let is_add = m > n;
            for i in lo..hi {
                update_row!(is_add, fb + i, fw + i, fb + i, fw + i);
            }
        }
    }

    diff[0].added = added;
    diff[0].removed = removed;
    diff[1].added = added;
    diff[1].removed = removed;

    if ek != old.ek_state {
        for (c, side) in diff.iter_mut().enumerate() {
            let before = ek_mask(old.ek_state, c);
            let after = ek_mask(ek, c);
            append_mask_uninit(&mut side.minus, &mut side.removed, before & !after);
            append_mask_uninit(&mut side.plus, &mut side.added, after & !before);
        }
    }

    if !ROWS_ONLY {
        if let Some(b) = ek_bucket {
            progress.units = 0;
            progress.bucket = b;
        } else {
            progress.units = units;
            progress.bucket = if fast {
                bounded_progress_bucket(units)
                    .unwrap_or_else(|| progress_bucket_exact(cur, net, bk, wk_inv))
            } else {
                progress_bucket_exact(cur, net, bk, wk_inv)
            };
        }
    }

    ek
}
