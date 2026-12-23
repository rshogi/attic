use super::super::features::{HAND_KINDS, PIECE_INPUTS, board_packed, hand_bona};
use super::super::net::{BUCKETS, FT, OPN_KB, OPN_W};
use super::{Frame, KB16, add_rows_i16};
use attic_state::{Color, Piece, PieceKind, Position, Square};

/// A Finny-table entry: an accumulator for one perspective and king frame, and the
/// pieces it was last brought up to date with.
pub(in crate::p2nnue) struct CacheEntry<const W: usize> {
    pub(in crate::p2nnue) acc: [i16; W],
    pub(in crate::p2nnue) psqt: [i32; BUCKETS],
    board: [u8; 81],
    hands: [[u8; 7]; 2],
    valid: bool,
}

impl<const W: usize> CacheEntry<W> {
    fn new() -> Self {
        CacheEntry {
            acc: [0; W],
            psqt: [0; BUCKETS],
            board: [0; 81],
            hands: [[0; 7]; 2],
            valid: false,
        }
    }
}

/// `0` for an empty square, else a code for the piece.
#[inline(always)]
fn piece_code(p: Option<Piece>) -> u8 {
    match p {
        None => 0,
        Some(p) => 1 + p.kind as u8 + 8 * p.color as u8 + 16 * p.promoted as u8,
    }
}

#[inline(always)]
fn piece_of(code: u8) -> Piece {
    let c = code - 1;
    let kind = match c % 8 {
        0 => PieceKind::Pawn,
        1 => PieceKind::Lance,
        2 => PieceKind::Knight,
        3 => PieceKind::Silver,
        4 => PieceKind::Gold,
        5 => PieceKind::Bishop,
        6 => PieceKind::Rook,
        _ => PieceKind::King,
    };
    Piece {
        kind,
        color: if (c / 8).is_multiple_of(2) {
            Color::Black
        } else {
            Color::White
        },
        promoted: c >= 16,
    }
}

/// The worker's Finny tables: for each perspective, king bucket and mirror, one
/// for the main transformer and one for the opening one.
pub struct FinnyCache {
    pub(in crate::p2nnue) main: Box<[CacheEntry<FT>]>,
    pub(in crate::p2nnue) opn: Box<[CacheEntry<OPN_W>]>,
}

impl Default for FinnyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyCache {
    pub fn new() -> Self {
        FinnyCache {
            main: (0..2 * 45 * 2).map(|_| CacheEntry::new()).collect(),
            opn: (0..2 * OPN_KB * 2).map(|_| CacheEntry::new()).collect(),
        }
    }
}

#[inline]
pub(in crate::p2nnue) fn slot(persp: Color, f: Frame) -> usize {
    (persp.index() * 45 + f.kb as usize) * 2 + f.mirror as usize
}

#[inline]
pub(in crate::p2nnue) fn opn_slot(persp: Color, f: Frame) -> usize {
    (persp.index() * OPN_KB + KB16[f.kb as usize] as usize) * 2 + f.mirror as usize
}

/// Bring `e` up to `pos`, applying only the rows that changed. `row` maps a
/// feature to its row.
#[allow(clippy::too_many_arguments)]
pub(in crate::p2nnue) fn refresh_entry<'n, const W: usize>(
    e: &mut CacheEntry<W>,
    pos: &Position,
    persp: Color,
    f: Frame,
    bias: &[i16],
    psqt_bias: Option<&[i32; BUCKETS]>,
    row: impl Fn(usize) -> &'n [i16],
    psqt_row: impl Fn(usize) -> &'n [i32],
) {
    if !e.valid {
        e.acc.copy_from_slice(bias);
        e.psqt = psqt_bias.copied().unwrap_or([0; BUCKETS]);
        e.board = [0; 81];
        e.hands = [[0; 7]; 2];
        e.valid = true;
    }
    let mut add: [&[i16]; 48] = [&[]; 48];
    let mut sub: [&[i16]; 48] = [&[]; 48];
    let (mut na, mut ns) = (0, 0);
    let flush = |e: &mut CacheEntry<W>,
                 add: &mut [&'n [i16]; 48],
                 sub: &mut [&'n [i16]; 48],
                 na: &mut usize,
                 ns: &mut usize| {
        add_rows_i16(&mut e.acc, &add[..*na], &sub[..*ns]);
        *na = 0;
        *ns = 0;
    };
    let mut psqt_d = [0i32; BUCKETS];
    let with_psqt = psqt_bias.is_some();
    let board = pos.board();
    for i in 0..81u8 {
        let sq = Square::from_index(i).expect("below 81");
        let now = piece_code(board.get(sq));
        let was = e.board[i as usize];
        if now == was {
            continue;
        }
        if was != 0 {
            let r = f.kb as usize * PIECE_INPUTS
                + board_packed(piece_of(was), i as usize, persp, f.mirror);
            sub[ns] = row(r);
            ns += 1;
            if with_psqt {
                for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                    *d = d.wrapping_sub(w);
                }
            }
        }
        if now != 0 {
            let r = f.kb as usize * PIECE_INPUTS
                + board_packed(piece_of(now), i as usize, persp, f.mirror);
            add[na] = row(r);
            na += 1;
            if with_psqt {
                for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                    *d = d.wrapping_add(w);
                }
            }
        }
        e.board[i as usize] = now;
        if na >= 40 || ns >= 40 {
            flush(e, &mut add, &mut sub, &mut na, &mut ns);
        }
    }
    for owner in [Color::Black, Color::White] {
        for (ki, &kind) in HAND_KINDS.iter().enumerate() {
            let now = pos.hand(owner).count(kind);
            let was = e.hands[owner.index()][ki];
            if now == was {
                continue;
            }
            let (lo, hi, adding) = if now > was {
                (was, now, true)
            } else {
                (now, was, false)
            };
            for k in lo + 1..=hi {
                let r = f.kb as usize * PIECE_INPUTS + hand_bona(kind, owner, k, persp) as usize;
                if adding {
                    add[na] = row(r);
                    na += 1;
                } else {
                    sub[ns] = row(r);
                    ns += 1;
                }
                if with_psqt {
                    for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                        *d = if adding {
                            d.wrapping_add(w)
                        } else {
                            d.wrapping_sub(w)
                        };
                    }
                }
                if na >= 40 || ns >= 40 {
                    flush(e, &mut add, &mut sub, &mut na, &mut ns);
                }
            }
            e.hands[owner.index()][ki] = now;
        }
    }
    flush(e, &mut add, &mut sub, &mut na, &mut ns);
    for (p, d) in e.psqt.iter_mut().zip(psqt_d) {
        *p = p.wrapping_add(d);
    }
}
