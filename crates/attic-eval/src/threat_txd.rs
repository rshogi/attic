//! Rijin 1.0's threat features (`SFNN_halfkahm2txd_768_15_32_k3k3`, BulletOu's
//! `ThreatProfile 10` with `--threat-defended`), numbered into the 192,640 rows that follow
//! the 73,305 HalfKA_hm2 rows of its feature transformer, and the sum of those rows that is
//! added onto each half at the output transform.
//!
//! ## What is a feature
//!
//! A pair is an attacker (any piece but a king) and a target (any piece but a king) of the
//! *other* side and of a *different class*, the target reached by the attacker on the board
//! as it stands (a step piece by its steps, a slider along its rays up to and including the
//! first piece in the way). Classes: pawn 0, lance 1, knight 2, silver 3, gold and the four
//! small promotions 4, bishop 5, rook 6, horse 7, dragon 8. Every pair is active for both
//! perspectives; only its row differs:
//!
//! ```text
//! row = pair_base[as][ac][ds][dc] + from_offset[pattern][s'] + attack_order[pattern][s'][t']
//!       (+ 96,320 when the target is defended)
//! ```
//!
//! `as` / `ds` are 0 for the perspective's own piece and 1 for the other side's; `pair_base`
//! counts, in `(as, ac, ds, dc)` order, the empty-board moves of the attacker's class over the
//! pairs the profile keeps (`as != ds`, `ac != dc`). `pattern` is the class, plus nine for a
//! directional class (0 to 4) moving toward rank nine as the perspective sees the board. The
//! squares are turned half a revolution for White and then mirrored left to right when the
//! perspective's own king stands on files 6 to 9, the rule `HalfKA_hm2` uses.
//!
//! The target is *defended* when its own side attacks its square: every piece of that side,
//! the king included, through the board as it stands (`threat_hm2.h`'s
//! `collect_indices_cross` with `NNUE_THREAT_DEFENDED`).
//!
//! ## How it enters the evaluation
//!
//! The rows were trained at `--threat-width 256`: a row has weights in the first 128 lanes of
//! each of the two halves the element-wise multiply pairs (lanes `0..128` and `384..512` of a
//! 768-lane half) and nothing elsewhere, so the loader keeps those 256 lanes of each row, as
//! bytes ([`THREAT_WIDTH`]). Rijin does not update the threat part incrementally
//! (`NNUE_THREAT_REFRESH`): at every evaluation it enumerates the pairs afresh and adds the
//! rows, doubled like the rest of the transformer, onto the HalfKA accumulator right before
//! the clamp and multiply. The order the rows are added in does not matter: every addition
//! wraps in `i16`, as `_mm256_add_epi16` does.

use std::mem::MaybeUninit;
use std::sync::OnceLock;

use attic_state::bitboard::{
    bishop_attacks, dragon_attacks, gold_attacks, horse_attacks, king_attacks, knight_attacks,
    lance_attacks, rook_attacks, silver_attacks,
};
use attic_state::board::pat;
use attic_state::{Bitboard, Color, Piece, PieceKind, Position, Square};

/// Pairs of `ThreatProfile 10`: the moves of every class on an empty board (6,020) times the
/// 16 (attacker side, target side, target class) combinations each class keeps.
pub const BASE_ROWS: usize = 96_320;
/// Rows in the file: the undefended block, then the defended one.
pub const ROWS: usize = 2 * BASE_ROWS;
/// Lanes of a row that are read, and so kept: 128 of each half.
pub const THREAT_WIDTH: usize = 256;
/// Lanes of each half the rows touch.
pub const HALF_WIDTH: usize = THREAT_WIDTH / 2;
/// The most pairs a position can have (`kMaxKeys`, far above what a legal position reaches).
pub const MAX_PAIRS: usize = 384;

/// Moves a piece of each class makes on an empty board, summed over the 81 squares.
const ATTACKS_PER_CLASS: [u32; 9] = [72, 324, 112, 328, 416, 816, 1296, 1104, 1552];
const NUM_PATTERNS: usize = 14;

/// The class of a piece that can attack or be attacked; `u8::MAX` for a king.
const fn class_of(piece: Piece) -> u8 {
    match (piece.kind, piece.promoted) {
        (PieceKind::Pawn, false) => 0,
        (PieceKind::Lance, false) => 1,
        (PieceKind::Knight, false) => 2,
        (PieceKind::Silver, false) => 3,
        (PieceKind::Gold, _)
        | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => 4,
        (PieceKind::Bishop, false) => 5,
        (PieceKind::Rook, false) => 6,
        (PieceKind::Bishop, true) => 7,
        (PieceKind::Rook, true) => 8,
        (PieceKind::King, _) => u8::MAX,
    }
}

/// `Mir(sq)`: file `f` to `8 - f`, rank unchanged.
const fn mirror(sq: usize) -> usize {
    (8 - sq / 9) * 9 + sq % 9
}

/// The squares a piece of `class` moving toward rank one (`toward_nine = false`) or toward
/// rank nine reaches from `from` on an empty board, ascending (`threat_attacks_empty_board`).
fn empty_board_targets(class: usize, toward_nine: bool, from: usize) -> Vec<usize> {
    let (file, rank) = ((from / 9) as i32, (from % 9) as i32);
    let fwd = if toward_nine { 1 } else { -1 };
    let mut steps: Vec<(i32, i32)> = Vec::new();
    let mut rays: Vec<(i32, i32)> = Vec::new();
    match class {
        0 => steps.push((0, fwd)),
        1 => rays.push((0, fwd)),
        2 => steps.extend([(-1, 2 * fwd), (1, 2 * fwd)]),
        3 => steps.extend([(-1, fwd), (0, fwd), (1, fwd), (-1, -fwd), (1, -fwd)]),
        4 => steps.extend([(-1, fwd), (0, fwd), (1, fwd), (-1, 0), (1, 0), (0, -fwd)]),
        5 => rays.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)]),
        6 => rays.extend([(-1, 0), (1, 0), (0, -1), (0, 1)]),
        7 => {
            rays.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)]);
            steps.extend([(-1, 0), (1, 0), (0, -1), (0, 1)]);
        }
        8 => {
            rays.extend([(-1, 0), (1, 0), (0, -1), (0, 1)]);
            steps.extend([(-1, -1), (-1, 1), (1, -1), (1, 1)]);
        }
        _ => unreachable!("nine classes"),
    }
    let mut out = Vec::new();
    for (df, dr) in steps {
        let (f, r) = (file + df, rank + dr);
        if (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
        }
    }
    for (df, dr) in rays {
        let (mut f, mut r) = (file + df, rank + dr);
        while (0..9).contains(&f) && (0..9).contains(&r) {
            out.push((f * 9 + r) as usize);
            f += df;
            r += dr;
        }
    }
    out.sort_unstable();
    out
}

/// The numbering tables, built once.
struct Tables {
    /// `from_offset[pattern][s']`.
    from_offset: [[u32; 81]; NUM_PATTERNS],
    /// `attack_order[pattern][s'][t']`; 255 where the pattern does not reach.
    attack_order: Box<[[[u8; 81]; 81]; NUM_PATTERNS]>,
    /// `base[perspective][attacker code][target code]`: `pair_base` of the pair, indexed by
    /// [`Piece::code`]. Zero for a pair that is never formed.
    base: [[[u32; Piece::CODES]; Piece::CODES]; 2],
    /// `pattern[perspective][attacker code]`.
    pattern: [[u8; Piece::CODES]; 2],
    /// `frame[perspective][mirrored][sq]`: the square as the perspective sees it.
    frame: [[[u8; 81]; 2]; 2],
}

impl Tables {
    fn build() -> Box<Tables> {
        // Classes 0..=4 are directional: a second pattern for the ones moving toward rank nine.
        let mut from_offset = [[0u32; 81]; NUM_PATTERNS];
        let mut attack_order = Box::new([[[u8::MAX; 81]; 81]; NUM_PATTERNS]);
        for (class, &per_class) in ATTACKS_PER_CLASS.iter().enumerate() {
            for toward_nine in [false, true] {
                if toward_nine && class > 4 {
                    continue;
                }
                let pattern = if toward_nine { 9 + class } else { class };
                let mut offset = 0u32;
                for from in 0..81 {
                    from_offset[pattern][from] = offset;
                    let targets = empty_board_targets(class, toward_nine, from);
                    for (order, &to) in targets.iter().enumerate() {
                        attack_order[pattern][from][to] = order as u8;
                    }
                    offset += targets.len() as u32;
                }
                assert_eq!(offset, per_class, "pattern {pattern}");
            }
        }

        // pair_base[as][ac][ds][dc], the pairs the profile drops taking no rows.
        let mut pair_base = [[[[0u32; 9]; 2]; 9]; 2];
        let mut cum = 0u32;
        for (a_side, per_side) in pair_base.iter_mut().enumerate() {
            for (ac, per_class) in per_side.iter_mut().enumerate() {
                for (d_side, per_target_side) in per_class.iter_mut().enumerate() {
                    for (dc, slot) in per_target_side.iter_mut().enumerate() {
                        *slot = cum;
                        if a_side != d_side && ac != dc {
                            cum += ATTACKS_PER_CLASS[ac];
                        }
                    }
                }
            }
        }
        assert_eq!(cum as usize, BASE_ROWS);

        let mut base = [[[0u32; Piece::CODES]; Piece::CODES]; 2];
        let mut pattern = [[0u8; Piece::CODES]; 2];
        for (p, persp) in [Color::Black, Color::White].into_iter().enumerate() {
            for a in 0..Piece::CODES {
                let attacker = Piece::from_code(a);
                let ac = class_of(attacker);
                if ac == u8::MAX {
                    continue;
                }
                let a_side = usize::from(attacker.color != persp);
                pattern[p][a] = if a_side == 1 && ac <= 4 { 9 + ac } else { ac };
                for (t, slot) in base[p][a].iter_mut().enumerate() {
                    let target = Piece::from_code(t);
                    let dc = class_of(target);
                    if dc == u8::MAX {
                        continue;
                    }
                    let d_side = usize::from(target.color != persp);
                    *slot = pair_base[a_side][ac as usize][d_side][dc as usize];
                }
            }
        }

        let mut frame = [[[0u8; 81]; 2]; 2];
        for (p, per_p) in frame.iter_mut().enumerate() {
            for (m, table) in per_p.iter_mut().enumerate() {
                for (sq, slot) in table.iter_mut().enumerate() {
                    let turned = if p == 0 { sq } else { 80 - sq };
                    *slot = if m == 1 { mirror(turned) } else { turned } as u8;
                }
            }
        }

        Box::new(Tables {
            from_offset,
            attack_order,
            base,
            pattern,
            frame,
        })
    }
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Box<Tables>> = OnceLock::new();
    TABLES.get_or_init(Tables::build)
}

/// Build the tables now, so that the first evaluation does not pay for it (the loader calls
/// this).
pub fn warm_up() {
    let _ = tables();
}

/// Both perspectives' active threat rows for a position, Black's in `rows[0]`.
///
/// The backing arrays stay uninitialized past `len` so every evaluation does not
/// zero 3 KiB of stack memory before writing the active indices.
pub struct ThreatRows {
    rows: [[MaybeUninit<u32>; MAX_PAIRS]; 2],
    pub len: usize,
}

impl ThreatRows {
    /// An empty list, to be filled by [`collect`].
    #[inline]
    pub fn new() -> ThreatRows {
        ThreatRows {
            rows: [[MaybeUninit::uninit(); MAX_PAIRS]; 2],
            len: 0,
        }
    }

    /// `color`'s rows.
    #[inline]
    pub fn of(&self, color: Color) -> &[u32] {
        let slice = &self.rows[color.index()][..self.len];
        // SAFETY: `collect` initializes indices `0..self.len` for both colors
        // before setting `self.len`.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u32>(), self.len) }
    }
}

/// Issue L1 prefetch hints for every cache line of every active threat row in
/// `rows` (`NNUE_THREAT_EARLY_PF`). Call before materializing a lazy HalfKA
/// accumulator so threat-table L3/DRAM misses overlap with HalfKA updates.
#[inline]
pub fn prefetch_rows(net: &crate::types::NnueNetwork, rows: &ThreatRows) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let base = net.threat_weights.as_ptr();
        for color in [Color::Black, Color::White] {
            for &r in rows.of(color) {
                debug_assert!((r as usize) < ROWS);
                // SAFETY: `r < ROWS` and `threat_weights` holds `ROWS * THREAT_WIDTH` bytes.
                // `_mm_prefetch` is a non-faulting hint.
                unsafe {
                    let p = base.add(r as usize * THREAT_WIDTH);
                    _mm_prefetch(p, _MM_HINT_T0);
                    _mm_prefetch(p.add(64), _MM_HINT_T0);
                    _mm_prefetch(p.add(128), _MM_HINT_T0);
                    _mm_prefetch(p.add(192), _MM_HINT_T0);
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (net, rows);
}

impl Default for ThreatRows {
    fn default() -> Self {
        Self::new()
    }
}

/// Fill `out` with both perspectives' active threat rows for `pos`.
///
/// # Panics
/// Panics if `pos` is missing either king.
pub fn collect(pos: &Position, out: &mut ThreatRows) {
    let t = tables();
    let board = pos.board();
    let occ = board.occupied();
    let kings = [
        pos.king_square(Color::Black)
            .unwrap_or_else(|| panic!("position has no Black king")),
        pos.king_square(Color::White)
            .unwrap_or_else(|| panic!("position has no White king")),
    ];
    // A perspective mirrors when its own king stands on files 6 to 9 as it sees the board.
    let mirrored = [
        usize::from(kings[0].file() >= 5),
        usize::from(kings[1].file() <= 3),
    ];
    let frame_b = &t.frame[0][mirrored[0]];
    let frame_w = &t.frame[1][mirrored[1]];

    // Every attack of each side, the king's included, for the defended flag.
    let mut att = [
        king_attacks(Color::Black, kings[0]),
        king_attacks(Color::White, kings[1]),
    ];
    let mut targets_sq = [MaybeUninit::<u8>::uninit(); MAX_PAIRS];
    let mut targets_color = [MaybeUninit::<u8>::uninit(); MAX_PAIRS];

    let mut n = 0usize;
    let mut put = |from: Square, to: Square, attacker: Piece, target: Piece| {
        let (a, d) = (attacker.code(), target.code());
        let (f, s) = (from.index() as usize, to.index() as usize);
        let pb = t.pattern[0][a] as usize;
        let pw = t.pattern[1][a] as usize;
        let (fb, fw) = (frame_b[f] as usize, frame_w[f] as usize);
        let (sb, sw) = (frame_b[s] as usize, frame_w[s] as usize);
        debug_assert!(n < MAX_PAIRS, "more than {MAX_PAIRS} threat pairs");
        out.rows[0][n]
            .write(t.base[0][a][d] + t.from_offset[pb][fb] + t.attack_order[pb][fb][sb] as u32);
        out.rows[1][n]
            .write(t.base[1][a][d] + t.from_offset[pw][fw] + t.attack_order[pw][fw][sw] as u32);
        targets_sq[n].write(s as u8);
        targets_color[n].write(target.color as u8);
        n += 1;
    };

    for c in [Color::Black, Color::White] {
        let e = c.flip();
        let enemies = board
            .pieces_color(e)
            .and_not(Bitboard::from_square(kings[e.index()]));
        let of = |pattern: usize| board.pieces_pattern(c, pattern);
        let enemy_of = |pattern: usize| board.pieces_pattern(e, pattern);

        // Pawns, all at once.
        let pawn_eff = of(pat::PAWN).pawn_advance(c);
        att[c.index()] |= pawn_eff;
        let pawn = Piece::new(PieceKind::Pawn, c);
        for to in (pawn_eff & enemies).and_not(enemy_of(pat::PAWN)).squares() {
            let from = Square::from_index(if c == Color::Black {
                to.index() + 1
            } else {
                to.index() - 1
            })
            .expect("a pawn's square is on the board");
            let target = board.get(to).expect("a target square holds a piece");
            put(from, to, pawn, target);
        }

        // Inlined per piece class — avoids `&dyn Fn` indirect dispatch on every piece.
        macro_rules! emit {
            ($pattern:expr, $atk:expr) => {{
                let tg = enemies.and_not(enemy_of($pattern));
                for from in of($pattern).squares() {
                    let eff = ($atk)(from);
                    att[c.index()] |= eff;
                    let hit = eff & tg;
                    if hit.is_empty() {
                        continue;
                    }
                    let attacker = board.get(from).expect("an attacker square holds a piece");
                    for to in hit.squares() {
                        let target = board.get(to).expect("a target square holds a piece");
                        put(from, to, attacker, target);
                    }
                }
            }};
        }
        emit!(pat::LANCE, |f| lance_attacks(c, f, occ));
        emit!(pat::KNIGHT, |f| knight_attacks(c, f));
        emit!(pat::SILVER, |f| silver_attacks(c, f));
        emit!(pat::GOLD, |f| gold_attacks(c, f));
        emit!(pat::BISHOP, |f| bishop_attacks(f, occ));
        emit!(pat::ROOK, |f| rook_attacks(f, occ));
        emit!(pat::HORSE, |f| horse_attacks(f, occ));
        emit!(pat::DRAGON, |f| dragon_attacks(f, occ));
    }

    for k in 0..n {
        // SAFETY: indices `0..n` were written by `put` above.
        let (sq_idx, tcolor) = unsafe {
            (
                targets_sq[k].assume_init(),
                targets_color[k].assume_init() as usize,
            )
        };
        let sq = Square::from_index(sq_idx).expect("a square index");
        if att[tcolor].test(sq) {
            // SAFETY: `0..n` were written by `put` above.
            unsafe {
                *out.rows[0][k].assume_init_mut() += BASE_ROWS as u32;
                *out.rows[1][k].assume_init_mut() += BASE_ROWS as u32;
            }
        }
    }
    out.len = n;
}

/// The same rows by the slow route: every pair found by walking each piece's attacks, the
/// defended flag from the reverse attackers, and the row from the formula in the module head.
/// For the tests.
pub fn collect_reference(pos: &Position) -> [Vec<u32>; 2] {
    let t = tables();
    let board = pos.board();
    let occ = board.occupied();
    let attacks_of = |piece: Piece, sq: Square| -> Bitboard {
        let c = piece.color;
        match (piece.kind, piece.promoted) {
            (PieceKind::Pawn, false) => attic_state::bitboard::pawn_attacks(c, sq),
            (PieceKind::Lance, false) => lance_attacks(c, sq, occ),
            (PieceKind::Knight, false) => knight_attacks(c, sq),
            (PieceKind::Silver, false) => silver_attacks(c, sq),
            (PieceKind::Gold, _)
            | (PieceKind::Pawn | PieceKind::Lance | PieceKind::Knight | PieceKind::Silver, true) => {
                gold_attacks(c, sq)
            }
            (PieceKind::Bishop, false) => bishop_attacks(sq, occ),
            (PieceKind::Rook, false) => rook_attacks(sq, occ),
            (PieceKind::Bishop, true) => horse_attacks(sq, occ),
            (PieceKind::Rook, true) => dragon_attacks(sq, occ),
            (PieceKind::King, _) => king_attacks(c, sq),
        }
    };
    let mut out = [Vec::new(), Vec::new()];
    for (p, persp) in [Color::Black, Color::White].into_iter().enumerate() {
        let king = pos.king_square(persp).expect("king");
        let kn = if p == 0 {
            king.index()
        } else {
            80 - king.index()
        } as usize;
        let mirrored = usize::from(kn / 9 >= 5);
        for from in occ.squares() {
            let attacker = board.get(from).expect("occupied");
            let ac = class_of(attacker);
            if ac == u8::MAX {
                continue;
            }
            for to in attacks_of(attacker, from).squares() {
                let Some(target) = board.get(to) else {
                    continue;
                };
                let dc = class_of(target);
                if dc == u8::MAX || target.color == attacker.color || dc == ac {
                    continue;
                }
                let defended = occ.squares().any(|s| {
                    let d = board.get(s).expect("occupied");
                    d.color == target.color && s != to && attacks_of(d, s).test(to)
                });
                let a_side = usize::from(attacker.color != persp);
                let pattern = if a_side == 1 && ac <= 4 { 9 + ac } else { ac } as usize;
                let fr = t.frame[p][mirrored][from.index() as usize] as usize;
                let tr = t.frame[p][mirrored][to.index() as usize] as usize;
                let order = t.attack_order[pattern][fr][tr];
                assert_ne!(order, u8::MAX, "an attack the empty board does not have");
                let row = t.base[p][attacker.code()][target.code()]
                    + t.from_offset[pattern][fr]
                    + order as u32
                    + if defended { BASE_ROWS as u32 } else { 0 };
                out[p].push(row);
            }
        }
    }
    out
}

/// Add the doubled rows of `rows` onto lanes `0..128` and `384..512` of a copy of `half`, the
/// input the element-wise multiply reads: `out[j] = half[j] + 2 * sum(rows[j])`, in wrapping
/// `i16`. `weights` holds [`THREAT_WIDTH`] bytes per row.
pub fn add_rows_scalar(half: &[i16], weights: &[i8], rows: &[u32], out: &mut [i16]) {
    let n = half.len();
    debug_assert_eq!(out.len(), n);
    out.copy_from_slice(half);
    let mut sum = [0i16; THREAT_WIDTH];
    for &row in rows {
        let w = &weights[row as usize * THREAT_WIDTH..(row as usize + 1) * THREAT_WIDTH];
        for (s, &v) in sum.iter_mut().zip(w) {
            *s = s.wrapping_add(v as i16);
        }
    }
    let second = n / 2;
    for j in 0..HALF_WIDTH {
        out[j] = out[j].wrapping_add(sum[j].wrapping_shl(1));
        out[second + j] = out[second + j].wrapping_add(sum[HALF_WIDTH + j].wrapping_shl(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use attic_state::parse_sfen;

    const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

    fn fast(pos: &Position) -> [Vec<u32>; 2] {
        let mut r = ThreatRows::new();
        collect(pos, &mut r);
        let mut v = [r.of(Color::Black).to_vec(), r.of(Color::White).to_vec()];
        v[0].sort_unstable();
        v[1].sort_unstable();
        v
    }

    fn slow(pos: &Position) -> [Vec<u32>; 2] {
        let mut v = collect_reference(pos);
        v[0].sort_unstable();
        v[1].sort_unstable();
        v
    }

    #[test]
    fn the_tables_count_the_profile() {
        let t = tables();
        assert_eq!(ATTACKS_PER_CLASS.iter().sum::<u32>(), 6_020);
        assert_eq!(16 * 6_020, BASE_ROWS);
        let _ = t;
    }

    #[test]
    fn the_fast_enumeration_is_the_reference_one() {
        for sfen in [
            STARTPOS,
            "lnsgkgsnl/1r5b1/pppp1pppp/4p4/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 1",
            "ln1g3nl/1r2gk3/p1sppsbpp/2p2pp2/1p7/2P1P1PP1/PPSP1P2P/2G1G2R1/LN1K3NL b Bs 1",
            "8l/1+R2Sgk2/4p1np1/p1p1Pps1p/3pn4/P1PP1PP1P/1P3S3/2G2G3/L1K4+r1 b BGLNPbsnl2p 1",
            "4k4/9/9/4g4/4p4/9/9/4R4/4K4 b - 1",
            "k8/9/9/9/9/9/9/9/8K b - 1",
            "K8/2+B6/9/9/4+p4/9/9/6+r2/8k w - 1",
        ] {
            let pos = parse_sfen(sfen).unwrap();
            assert_eq!(fast(&pos), slow(&pos), "{sfen}");
            for rows in fast(&pos) {
                assert!(rows.iter().all(|&r| (r as usize) < ROWS));
            }
        }
    }

    #[test]
    fn startpos_is_the_same_for_both_sides_by_symmetry() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let [b, w] = fast(&pos);
        assert_eq!(b, w);
    }

    #[test]
    fn same_side_and_same_class_pairs_are_not_features() {
        // A Black rook attacks a White pawn (a pair), a White gold behind it attacks nothing of
        // Black's. Two White pawns in a file are the same side and the same class.
        let pos = parse_sfen("4k4/9/9/4g4/4p4/9/9/4R4/4K4 b - 1").unwrap();
        let [b, w] = fast(&pos);
        assert_eq!(b.len(), 1);
        assert_eq!(w.len(), 1);
        let pos = parse_sfen("4k4/9/9/9/4p4/4P4/9/9/4K4 b - 1").unwrap();
        assert!(
            fast(&pos)[0].is_empty(),
            "a pawn on a pawn is the same class"
        );
    }

    #[test]
    fn a_defended_target_takes_the_second_block() {
        // The Black rook attacks the White pawn; the pawn is defended by its gold.
        let pos = parse_sfen("4k4/9/9/4g4/4p4/9/9/4R4/4K4 b - 1").unwrap();
        let [b, _] = fast(&pos);
        assert!(b[0] as usize >= BASE_ROWS);
        // Without the gold it is not.
        let pos = parse_sfen("k8/9/9/9/4p4/9/9/4R4/8K b - 1").unwrap();
        let [b, _] = fast(&pos);
        assert!((b[0] as usize) < BASE_ROWS);
    }
}
