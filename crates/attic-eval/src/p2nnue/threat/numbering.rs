//! The tables that number an edge's row; see [`super`].

use std::sync::OnceLock;

use super::THREAT_DIM;

const PATTERNS: usize = 14;
pub(super) const CLASSES: usize = 9;
pub(super) const ATTACKS_PER_CLASS: [usize; CLASSES] =
    [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];

pub(super) struct Tables {
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) pair_base: [u32; 2 * CLASSES * 2 * CLASSES],
    /// By an edge's low ten bits as a perspective reads them (`a_s << 5 | d_s`
    /// in place of the colours): `pattern << 24 | pair_base`.
    pub(super) pair_pattern: Box<[u32; 1024]>,
    pub(super) from_offset: [[u32; 81]; PATTERNS],
    pub(super) order: Box<[[[u8; 81]; 81]; PATTERNS]>,
}

/// The squares a piece of class `tc` moving toward rank 1 (`black`) or rank 9
/// reaches from `from` on an empty board, in ascending square order.
fn attacks_empty_board(tc: usize, black: bool, from: usize) -> Vec<usize> {
    let file = (from / 9) as i32;
    let rank = (from % 9) as i32;
    let fwd = if black { -1 } else { 1 };
    let mut out = Vec::new();
    let push = |f: i32, r: i32, out: &mut Vec<usize>| {
        if (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
        }
    };
    let slide = |df: i32, dr: i32, out: &mut Vec<usize>| {
        let (mut f, mut r) = (file + df, rank + dr);
        while (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
            f += df;
            r += dr;
        }
    };
    match tc {
        0 => push(file, rank + fwd, &mut out),
        1 => slide(0, fwd, &mut out),
        2 => {
            push(file - 1, rank + 2 * fwd, &mut out);
            push(file + 1, rank + 2 * fwd, &mut out);
        }
        3 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank - fwd, &mut out);
            push(file + 1, rank - fwd, &mut out);
        }
        4 => {
            for df in -1..=1 {
                push(file + df, rank + fwd, &mut out);
            }
            push(file - 1, rank, &mut out);
            push(file + 1, rank, &mut out);
            push(file, rank - fwd, &mut out);
        }
        5 | 7 => {
            for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 7 {
                for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        }
        6 | 8 => {
            for (df, dr) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                slide(df, dr, &mut out);
            }
            if tc == 8 {
                for (df, dr) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
                    push(file + df, rank + dr, &mut out);
                }
            }
        }
        _ => unreachable!("nine threat classes"),
    }
    out.sort_unstable();
    out
}

pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut pair_base = [0u32; 2 * CLASSES * 2 * CLASSES];
        let mut cumulative = 0u32;
        for a_s in 0..2 {
            for ac in 0..CLASSES {
                for d_s in 0..2 {
                    for dc in 0..CLASSES {
                        pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc] = cumulative;
                        cumulative += ATTACKS_PER_CLASS[ac] as u32;
                    }
                }
            }
        }
        assert_eq!(cumulative as usize, THREAT_DIM);
        let mut from_offset = [[0u32; 81]; PATTERNS];
        let mut order = Box::new([[[u8::MAX; 81]; 81]; PATTERNS]);
        for (tc, &per_class) in ATTACKS_PER_CLASS.iter().enumerate() {
            let mut build = |black: bool, pattern: usize| {
                let mut cum = 0u32;
                for from in 0..81 {
                    from_offset[pattern][from] = cum;
                    let targets = attacks_empty_board(tc, black, from);
                    for (i, &t) in targets.iter().enumerate() {
                        order[pattern][from][t] = i as u8;
                    }
                    cum += targets.len() as u32;
                }
                assert_eq!(cum as usize, per_class);
            };
            build(true, tc);
            if tc <= 4 {
                build(false, CLASSES + tc);
            }
        }
        let mut pair_pattern = Box::new([0u32; 1024]);
        for (low, v) in pair_pattern.iter_mut().enumerate() {
            let ac = (low >> 6) & 0xf;
            let a_s = (low >> 5) & 1;
            let dc = (low >> 1) & 0xf;
            let d_s = low & 1;
            if ac >= CLASSES || dc >= CLASSES {
                continue;
            }
            let pattern = if a_s == 1 && ac <= 4 {
                CLASSES + ac
            } else {
                ac
            };
            *v = ((pattern as u32) << 24) | pair_base[a_s * 162 + ac * 18 + d_s * 9 + dc];
        }
        Tables {
            pair_base,
            pair_pattern,
            from_offset,
            order,
        }
    })
}
