//! Embedded host: looking a position up in a wrapped Apery book, which is keyed by Apery's own
//! book hash ([`apery_key`]) instead of a packed position.

use std::sync::OnceLock;

use attic_state::{Color, Move, PieceKind, Position, Square, flip_move16};
use attic_storage::{Book, BookMove};

use super::flip::flipped_position;
use super::{HAND_KINDS, sort_book_moves, widen};

/// [`find_in_book`](super::find_in_book) for a wrapped Apery book, which is keyed by [`apery_key`].
///
/// The format stores no ply, so there is none to honour. Two positions can share a key, so a
/// move that is not legal here is left out; an entry with nothing legal is a miss.
pub(super) fn find(book: &Book, pos: &Position, flipped: bool) -> Option<Vec<BookMove>> {
    let mut legal: Vec<Move> = Vec::new();
    let mut probe = |key: u64, flip: bool| {
        let mut moves = book.probe_apery(key).ok().flatten()?;
        if legal.is_empty() {
            pos.generate_legal_all(&mut legal);
        }
        if flip {
            for m in &mut moves {
                m.move16 = flip_move16(m.move16);
            }
        }
        moves.retain(|m| widen(&legal, m.move16).is_some());
        sort_book_moves(&mut moves);
        (!moves.is_empty()).then_some(moves)
    };
    probe(apery_key(pos), false).or_else(|| {
        flipped
            .then(|| probe(apery_key(&flipped_position(pos)), true))
            .flatten()
    })
}

/// Apery's book Zobrist tables: `std::mt19937_64` with its default seed, drawn in the order
/// Apery's `Book::init` fills them.
struct AperyZobrist {
    /// By piece code (`1..=8`, `+8` promoted, `+16` white) and square.
    piece: [[u64; 81]; 31],
    /// By [`HAND_KINDS`] index and number held.
    hand: [[u64; 19]; 7],
    /// XORed in when White is to move.
    turn: u64,
}

fn apery_zobrist() -> &'static AperyZobrist {
    static TABLES: OnceLock<Box<AperyZobrist>> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut rng = Mt19937_64::new();
        let mut tables = Box::new(AperyZobrist {
            piece: [[0; 81]; 31],
            hand: [[0; 19]; 7],
            turn: 0,
        });
        for slot in tables.piece.iter_mut().flatten() {
            *slot = rng.next();
        }
        for slot in tables.hand.iter_mut().flatten() {
            *slot = rng.next();
        }
        tables.turn = rng.next();
        tables
    })
}

/// The 64-bit Mersenne Twister with its default seed.
struct Mt19937_64 {
    state: [u64; 312],
    next: usize,
}

impl Mt19937_64 {
    fn new() -> Self {
        let mut state = [5489u64; 312];
        for i in 1..312 {
            let prev = state[i - 1];
            state[i] = 6_364_136_223_846_793_005u64
                .wrapping_mul(prev ^ (prev >> 62))
                .wrapping_add(i as u64);
        }
        Self { state, next: 312 }
    }

    fn next(&mut self) -> u64 {
        if self.next == 312 {
            for i in 0..312 {
                let x = (self.state[i] & 0xffff_ffff_8000_0000)
                    | (self.state[(i + 1) % 312] & 0x7fff_ffff);
                let twist = if x & 1 == 1 { 0xb502_6f5a_a966_19e9 } else { 0 };
                self.state[i] = self.state[(i + 156) % 312] ^ (x >> 1) ^ twist;
            }
            self.next = 0;
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= (y >> 29) & 0x5555_5555_5555_5555;
        y ^= (y << 17) & 0x71d6_7fff_eda6_0000;
        y ^= (y << 37) & 0xfff7_eee0_0000_0000;
        y ^ (y >> 43)
    }
}

/// The key an Apery `book.bin` files `pos` under (`Book::bookKey`): the board, the hand of the
/// side to move alone (a count of zero has a term too), and the turn.
fn apery_key(pos: &Position) -> u64 {
    let tables = apery_zobrist();
    let mut key = 0;
    for idx in 0..Square::COUNT as u8 {
        let sq = Square::from_index(idx).expect("idx < COUNT");
        let Some(piece) = pos.board().get(sq) else {
            continue;
        };
        let kind = match piece.kind {
            PieceKind::Pawn => 1,
            PieceKind::Lance => 2,
            PieceKind::Knight => 3,
            PieceKind::Silver => 4,
            PieceKind::Bishop => 5,
            PieceKind::Rook => 6,
            PieceKind::Gold => 7,
            PieceKind::King => 8,
        };
        let code =
            kind + 8 * usize::from(piece.promoted) + 16 * usize::from(piece.color == Color::White);
        key ^= tables.piece[code][usize::from(idx)];
    }
    let hand = pos.hand(pos.side_to_move());
    for (terms, kind) in tables.hand.iter().zip(HAND_KINDS) {
        key ^= terms[usize::from(hand.count(kind))];
    }
    if pos.side_to_move() == Color::White {
        key ^= tables.turn;
    }
    key
}

#[cfg(test)]
mod tests {
    use super::super::tests::{STARTPOS_B, STARTPOS_W, cfg, m16, one, pos, usi};
    use super::super::{Prng, find_in_books, probe_book};
    use super::*;

    const AFTER_7G7F: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2";

    /// A wrapped Apery book of `(sfen, [(usi, count)])`; no drops, no promotions.
    fn apery_book(entries: &[(&str, &[(&str, u16)])]) -> Book {
        let mut records: Vec<(u64, u16, u16)> = entries
            .iter()
            .flat_map(|(sfen, moves)| {
                let key = apery_key(&pos(sfen));
                moves.iter().map(move |(m, n)| (key, m16(sfen, m), *n))
            })
            .collect();
        records.sort_by_key(|r| r.0);
        let mut out = b"ART-APERY-BOOK1\0".to_vec();
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        for (key, mv, count) in records {
            out.extend_from_slice(&key.to_le_bytes());
            out.extend_from_slice(&mv.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
        }
        Book::from_memory(out).expect("valid apery book")
    }

    fn found(book: &Book, sfen: &str, flipped: bool) -> Option<Vec<(String, u16)>> {
        let p = pos(sfen);
        let mut legal = Vec::new();
        p.generate_legal_all(&mut legal);
        let moves = find_in_books(one(book), false, &p, flipped)?;
        Some(
            moves
                .iter()
                .map(|m| (usi(widen(&legal, m.move16).expect("legal")), m.count))
                .collect(),
        )
    }

    // Keys of positions present in a published Apery `book.bin`: both sides to move, and a
    // hand holding two of a kind, two kinds, or nothing.
    #[test]
    fn apery_keys_match_a_published_book() {
        for (sfen, key) in [
            (STARTPOS_B, 17_203_344_753_176_706_581),
            (AFTER_7G7F, 0x3e7b_1f82_5672_20d5),
            (
                "lnsgk1snl/1r4gb1/p1pppp2p/6pR1/9/1PP6/P2PPPP1P/1B7/LNSGKGSNL b 2Pp 13",
                0xdcbc_68d6_20f2_776d,
            ),
            (
                "lnsgk2nl/6gs1/p1pppp2p/1r4pR1/1p7/2P6/PP1PPPP1P/4K4/LNSG1GSNL b BPbp 15",
                0xe82c_7393_77b7_e8ce,
            ),
        ] {
            assert_eq!(apery_key(&pos(sfen)), key, "{sfen}");
        }
    }

    #[test]
    fn apery_moves_are_legal_ordered_by_count_and_ignore_the_ply() {
        let book = apery_book(&[
            (STARTPOS_B, &[("7g7f", 19957)]),
            (
                AFTER_7G7F,
                &[("8c8d", 737), ("2g2f", 65535), ("3c3d", 13495)],
            ),
        ]);
        let want = Some(vec![("3c3d".to_string(), 13495), ("8c8d".to_string(), 737)]);
        assert_eq!(found(&book, AFTER_7G7F, false), want);
        let late = AFTER_7G7F.replace(" 2", " 102");
        assert_eq!(found(&book, &late, false), want);

        // The default `BookDepthLimit` lets the entry through, and the ponder move and the PV
        // follow the most-played reply.
        let mut c = cfg();
        c.depth_limit = 16;
        let r = probe_book(one(&book), false, &pos(STARTPOS_B), &c, &mut Prng::new(1));
        assert!(r.diagnostics.is_empty(), "{:?}", r.diagnostics);
        let hit = r.hit.expect("hit");
        assert_eq!(usi(hit.best), "7g7f");
        assert_eq!(hit.ponder.map(usi).as_deref(), Some("3c3d"));
        assert_eq!(hit.info_lines[0].pv.len(), 2);

        // Counts reach the options that weigh them: 737 of 14232 is under 10%.
        c.narrow_book = true;
        for seed in 1..20 {
            let r = probe_book(
                one(&book),
                false,
                &pos(AFTER_7G7F),
                &c,
                &mut Prng::new(seed),
            );
            assert_eq!(usi(r.hit.expect("hit").best), "3c3d", "seed {seed}");
        }
    }

    #[test]
    fn apery_misses_and_flipped_hits() {
        // Only an illegal move is stored, as after a key collision.
        let illegal = apery_book(&[(STARTPOS_B, &[("3c3d", 9)])]);
        assert_eq!(found(&illegal, STARTPOS_B, true), None);

        let book = apery_book(&[(STARTPOS_B, &[("7g7f", 3)])]);
        assert_eq!(found(&book, AFTER_7G7F, true), None);
        assert_eq!(found(&book, STARTPOS_W, false), None);
        assert_eq!(
            found(&book, STARTPOS_W, true),
            Some(vec![("3c3d".to_string(), 3)])
        );
    }
}
