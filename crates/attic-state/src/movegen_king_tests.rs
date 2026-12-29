use super::{try_find_king, try_find_king_scan};
use crate::color::Color;
use crate::move_::Move;
use crate::piece::{Piece, PieceKind};
use crate::sfen::parse_sfen;
use crate::square::Square;

const SFENS: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
    "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn piece_set_matches_scan_over_playouts() {
    const MIN_PLIES: usize = 60;
    for (fi, sfen) in SFENS.iter().enumerate() {
        let mut p = parse_sfen(sfen).expect("valid SFEN");
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (fi as u64).wrapping_add(1));
        let mut plies = 0usize;
        loop {
            for c in [Color::Black, Color::White] {
                assert_eq!(
                    try_find_king(p.board(), c),
                    try_find_king_scan(p.board(), c),
                    "fixture {fi} ply {plies}: {c:?} king lookup diverges",
                );
            }
            if plies >= MIN_PLIES {
                break;
            }
            let mut legal = Vec::new();
            p.generate_legal_all(&mut legal);
            if legal.is_empty() {
                break;
            }
            let m: Move = legal[rng.pick(legal.len())];
            p.do_move(m);
            plies += 1;
        }
    }
}

#[test]
fn king_less_board_returns_none() {
    let p = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").expect("valid SFEN");
    let mut board = *p.board();
    let bk = try_find_king(&board, Color::Black).expect("black king present");
    let wk = try_find_king(&board, Color::White).expect("white king present");

    board.set(bk, None);
    assert_eq!(try_find_king(&board, Color::Black), None);
    assert_eq!(try_find_king_scan(&board, Color::Black), None);
    assert_eq!(try_find_king(&board, Color::White), Some(wk));
    assert_eq!(try_find_king_scan(&board, Color::White), Some(wk));

    board.set(wk, None);
    assert_eq!(try_find_king(&board, Color::Black), None);
    assert_eq!(try_find_king(&board, Color::White), None);

    let sq = Square::new(3, 5).unwrap();
    board.set(sq, Some(Piece::new(PieceKind::King, Color::Black)));
    assert_eq!(try_find_king(&board, Color::Black), Some(sq));
    assert_eq!(try_find_king_scan(&board, Color::Black), Some(sq));
}
