//! KH: rows added to the threat accumulator at evaluation time, from `kh.bin`.
//!
//! Two parts, each computed only when its weights are not all zero:
//!
//! * K (`kmode 1`, 64 columns): for each king and each of its eight neighbours that
//!   is empty, `side * 32 + dir * 4 + min(enemy attacks there, 3)`, the direction
//!   as the perspective sees the board. Every piece counts, kings included; a
//!   slider stops at the first piece.
//! * H (78 columns, from `k_dims`): hanging pieces, i.e. non-king pieces attacked by
//!   the other side and defended by none of their own, `side * 39 + pt * 3 + zone`,
//!   where `pt` is the piece's kind (pawn, lance, knight, silver, bishop, rook,
//!   gold, then the six promoted kinds) and `zone` its rank, as the perspective sees
//!   it, divided by three.
//!
//! The rows are added to a copy of the threat accumulator for this evaluation only.
//!
//! The file is `f32[dims][64]` (`values[feature * out + row]`), described by a JSON
//! beside it, and is quantised as `round(254 * w)` with halves away from zero.
//!
//! Ported from `p2nnue_kh.h` (kmode 1 only; the file this build ships is kmode 1).

use std::path::Path;

use super::threat::{EdgeList, THREAT_OUT, attacks_of};
use crate::types::NnueError;
use attic_state::bitboard::king_attacks;
use attic_state::{Bitboard, Color, PieceKind, Position, Square};

const K1_DIMS: usize = 64;
const H_DIMS: usize = 78;
pub(super) const DIMS: usize = K1_DIMS + H_DIMS;
const QA: f64 = 254.0;
/// At most 2 kings x 8 neighbours plus 38 hanging pieces per perspective.
pub(super) const MAX_FEATURES: usize = 64;

const NEIGH: [(i32, i32); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];

/// Precomputed neighbour squares for each king square `k` in Black's orientation
/// (`u8::MAX` if off-board). Because `NEIGH[7 - d] == -NEIGH[d]`, White's
/// perspective direction `d` is `KING_NEIGH[k][7 - d]`.
const KING_NEIGH: [[u8; 8]; 81] = {
    let mut table = [[u8::MAX; 8]; 81];
    let mut k = 0;
    while k < 81 {
        let kf = (k / 9) as i32;
        let kr = (k % 9) as i32;
        let mut d = 0;
        while d < 8 {
            let tf = kf + NEIGH[d].0;
            let tr = kr + NEIGH[d].1;
            if tf >= 0 && tf < 9 && tr >= 0 && tr < 9 {
                table[k][d] = (tf * 9 + tr) as u8;
            }
            d += 1;
        }
        k += 1;
    }
    table
};

pub(super) struct Kh {
    weights: Box<[[i16; THREAT_OUT]; DIMS]>,
    k_on: bool,
    h_on: bool,
}

fn malformed(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}

fn json_int(js: &str, key: &str) -> Option<i64> {
    let pat = format!("\"{key}\"");
    let p = js.find(&pat)? + pat.len();
    let rest = &js[p..];
    let rest = rest[rest.find(':')? + 1..].trim_start();
    let end = rest
        .char_indices()
        .find(|&(i, c)| !(c.is_ascii_digit() || (i == 0 && c == '-')))
        .map_or(rest.len(), |(i, _)| i);
    rest[..end].parse().ok()
}

impl Kh {
    pub(super) fn load(path: &Path) -> Result<Self, NnueError> {
        let jpath = {
            let mut s = path.as_os_str().to_owned();
            s.push(".json");
            std::path::PathBuf::from(s)
        };
        let js = std::fs::read_to_string(&jpath).map_err(|source| NnueError::Io {
            path: jpath.display().to_string(),
            source,
        })?;
        let get = |key: &str| {
            json_int(&js, key).ok_or_else(|| malformed(format!("{}: no `{key}`", jpath.display())))
        };
        let (out, dims, kd, hd, off) = (
            get("out")?,
            get("dims")?,
            get("k_dims")?,
            get("h_dims")?,
            get("row_offset")?,
        );
        let kmode = json_int(&js, "kmode").unwrap_or(1);
        if !js.contains("values[feature * out + row]") {
            return Err(malformed(
                "kh.bin.json: layout is not values[feature * out + row]",
            ));
        }
        if kmode != 1
            || dims != DIMS as i64
            || kd != K1_DIMS as i64
            || hd != H_DIMS as i64
            || out != THREAT_OUT as i64
            || off != 0
        {
            return Err(malformed(format!(
                "kh.bin.json: kmode {kmode} dims {dims} k_dims {kd} h_dims {hd} out {out} \
                 row_offset {off}; this build reads kmode 1, 142 = 64 + 78, out 64, offset 0"
            )));
        }
        let bytes = std::fs::read(path).map_err(|source| NnueError::Io {
            path: path.display().to_string(),
            source,
        })?;
        if bytes.len() != DIMS * THREAT_OUT * 4 {
            return Err(NnueError::SizeMismatch {
                expected: DIMS * THREAT_OUT * 4,
                got: bytes.len(),
            });
        }
        let mut weights = Box::new([[0i16; THREAT_OUT]; DIMS]);
        let (mut k_on, mut h_on) = (false, false);
        for (i, c) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let w = f32::from_le_bytes(*c);
            if !w.is_finite() {
                return Err(malformed(format!(
                    "kh.bin: column {} is not finite",
                    i / 64
                )));
            }
            let x = QA * f64::from(w);
            // Rust's `round` is half away from zero, which is what the trainer uses.
            let q = x.round();
            if !(-32768.0..=32767.0).contains(&q) {
                return Err(malformed(format!(
                    "kh.bin: column {} overflows i16",
                    i / 64
                )));
            }
            let (f, r) = (i / THREAT_OUT, i % THREAT_OUT);
            weights[f][r] = q as i16;
            if q != 0.0 {
                if f < K1_DIMS {
                    k_on = true;
                } else {
                    h_on = true;
                }
            }
        }
        Ok(Kh {
            weights,
            k_on,
            h_on,
        })
    }

    /// KH rows given directly (`weights[feature][column]`), for synthetic networks.
    pub(super) fn from_weights(weights: Box<[[i16; THREAT_OUT]; DIMS]>) -> Self {
        let k_on = weights[..K1_DIMS].iter().flatten().any(|&w| w != 0);
        let h_on = weights[K1_DIMS..].iter().flatten().any(|&w| w != 0);
        Kh {
            weights,
            k_on,
            h_on,
        }
    }

    pub(super) fn replicate(&self) -> Self {
        Kh {
            weights: self.weights.clone(),
            k_on: self.k_on,
            h_on: self.h_on,
        }
    }

    #[inline]
    pub(super) fn row(&self, feature: u16) -> &[i16; THREAT_OUT] {
        &self.weights[feature as usize]
    }

    #[inline]
    pub(super) fn active(&self) -> bool {
        self.k_on || self.h_on
    }

    /// The features of both perspectives, `[Black, White]`, written into `out`.
    pub(super) fn features(
        &self,
        pos: &Position,
        out: &mut [[u16; MAX_FEATURES]; 2],
        n: &mut [usize; 2],
    ) {
        *n = [0, 0];
        if self.active() {
            self.scan(pos, out, n, None);
        }
    }

    /// [`Self::features`], and `pos`'s threat edges built into `edges` from the
    /// same attack sets.
    pub(super) fn features_and_edges(
        &self,
        pos: &Position,
        out: &mut [[u16; MAX_FEATURES]; 2],
        n: &mut [usize; 2],
        edges: &mut EdgeList,
    ) {
        *n = [0, 0];
        if self.active() {
            self.scan(pos, out, n, Some(edges));
        } else {
            edges.build(pos);
        }
    }

    fn scan(
        &self,
        pos: &Position,
        out: &mut [[u16; MAX_FEATURES]; 2],
        n: &mut [usize; 2],
        mut edges: Option<&mut EdgeList>,
    ) {
        let board = pos.board();
        let occ = board.occupied();
        let king_sq = [pos.king_square(Color::Black), pos.king_square(Color::White)];
        let mut kings = Bitboard::EMPTY;
        let mut king_empty_neigh = [Bitboard::EMPTY; 2];
        for (ci, kc) in [Color::Black, Color::White].into_iter().enumerate() {
            if let Some(k) = king_sq[ci] {
                kings.set(k);
                if self.k_on {
                    king_empty_neigh[ci] = king_attacks(kc, k).and_not(occ);
                }
            }
        }
        let nonking = occ.and_not(kings);
        if let Some(e) = edges.as_deref_mut() {
            e.len = 0;
        }
        // Per colour: the squares it attacks, and (for K) how many times on the
        // enemy king's empty neighbour squares, as a 3-bit saturating counter.
        let mut any = [Bitboard::EMPTY; 2];
        let mut b0 = [Bitboard::EMPTY; 2];
        let mut b1 = [Bitboard::EMPTY; 2];
        let mut sat = [Bitboard::EMPTY; 2];
        for sq in occ.squares() {
            let pc = board.get(sq).expect("occupied square holds a piece");
            let c = pc.color.index();
            let a = attacks_of(pc, sq, occ);
            any[c] |= a;
            if let Some(e) = edges.as_deref_mut()
                && pc.kind != PieceKind::King
            {
                e.push_from(pos, pc, sq, a & nonking);
            }
            if self.k_on {
                let ka = a & king_empty_neigh[1 - c];
                if !ka.is_empty() {
                    let c0 = b0[c] & ka;
                    b0[c] ^= ka;
                    let c1 = b1[c] & c0;
                    b1[c] ^= c0;
                    sat[c] |= c1;
                }
            }
        }
        let count3 = |c: usize, t: Square| -> u16 {
            if sat[c].test(t) {
                3
            } else {
                u16::from(b0[c].test(t)) + 2 * u16::from(b1[c].test(t))
            }
        };
        if self.k_on {
            for (kci, kc) in [Color::Black, Color::White].into_iter().enumerate() {
                let Some(k) = king_sq[kci] else {
                    continue;
                };
                let enemy = 1 - kci;
                let neigh = &KING_NEIGH[k.index() as usize];
                let side_b = u16::from(kc != Color::Black);
                let side_w = 1 - side_b;
                for (d, &sq_idx) in neigh.iter().enumerate() {
                    if sq_idx == u8::MAX {
                        continue;
                    }
                    let t = Square::from_index(sq_idx).expect("in range");
                    if occ.test(t) {
                        continue;
                    }
                    let e = count3(enemy, t);
                    out[0][n[0]] = side_b * 32 + d as u16 * 4 + e;
                    n[0] += 1;
                    out[1][n[1]] = side_w * 32 + (7 - d) as u16 * 4 + e;
                    n[1] += 1;
                }
            }
        }
        if self.h_on {
            for c in [Color::Black, Color::White] {
                let ci = c.index();
                // Hanging: the other side attacks it and none of its own defends it.
                let hang = (board.pieces_color(c) & any[1 - ci]).and_not(any[ci] | kings);
                let side_b = u16::from(c == Color::White);
                for sq in hang.squares() {
                    let pc = board.get(sq).expect("occupied square holds a piece");
                    let pt = piece_index(pc.kind, pc.promoted);
                    let r = u16::from(sq.rank());
                    out[0][n[0]] = K1_DIMS as u16 + side_b * 39 + pt * 3 + r / 3;
                    n[0] += 1;
                    out[1][n[1]] = K1_DIMS as u16 + (1 - side_b) * 39 + pt * 3 + (8 - r) / 3;
                    n[1] += 1;
                }
            }
        }
    }
}

/// YaneuraOu's `PieceType` less one, the six promotions after the seven raw kinds:
/// pawn, lance, knight, silver, bishop, rook, gold, then promoted pawn, lance,
/// knight, silver, horse, dragon.
#[inline]
fn piece_index(kind: PieceKind, promoted: bool) -> u16 {
    match (kind, promoted) {
        (PieceKind::Pawn, false) => 0,
        (PieceKind::Lance, false) => 1,
        (PieceKind::Knight, false) => 2,
        (PieceKind::Silver, false) => 3,
        (PieceKind::Bishop, false) => 4,
        (PieceKind::Rook, false) => 5,
        (PieceKind::Gold, _) => 6,
        (PieceKind::Pawn, true) => 7,
        (PieceKind::Lance, true) => 8,
        (PieceKind::Knight, true) => 9,
        (PieceKind::Silver, true) => 10,
        (PieceKind::Bishop, true) => 11,
        (PieceKind::Rook, true) => 12,
        (PieceKind::King, _) => unreachable!("kings are never hanging pieces"),
    }
}
