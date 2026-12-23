use std::sync::LazyLock;

use attic_state::bitboard::{file_mask, rank_mask};
use attic_state::{Bitboard, Color, PieceKind, Square};

use super::hce_line_luts::{LineLuts, build_line_luts};
use super::{
    IndexTables, NUM_BOARD_FEATURES, NUM_MOBILITY, NUM_PIECE_TYPES, OFFSET_RANGE, drop_legal_rank,
    pt_index, slot,
};

fn index_tables() -> IndexTables {
    let mut board = vec![-1i16; NUM_PIECE_TYPES * OFFSET_RANGE * OFFSET_RANGE];
    let mut hand = vec![-1i16; NUM_PIECE_TYPES * OFFSET_RANGE * OFFSET_RANGE];
    let mut idx: i16 = 0;

    let pawn = pt_index(PieceKind::Pawn, false);
    let lance = pt_index(PieceKind::Lance, false);
    let knight = pt_index(PieceKind::Knight, false);
    let silver = pt_index(PieceKind::Silver, false);
    let gold = pt_index(PieceKind::Gold, false);
    let king = pt_index(PieceKind::King, false);
    let bishop = pt_index(PieceKind::Bishop, false);
    let rook = pt_index(PieceKind::Rook, false);
    let horse = pt_index(PieceKind::Bishop, true);
    let dragon = pt_index(PieceKind::Rook, true);

    {
        let mut add = |pt: usize, df: i32, dr: i32| {
            let at = slot(pt, df, dr);
            if board[at] < 0 {
                board[at] = idx;
                idx += 1;
            }
        };

        add(pawn, 0, -1); // 0
        for d in 1..=8 {
            add(lance, 0, -d); // 1..=8
        }
        add(knight, 1, -2); // 9
        add(silver, 0, -1); // 10
        add(silver, 1, -1); // 11
        add(silver, 1, 1); // 12
        for (df, dr) in [(0, -1), (1, -1), (1, 0), (0, 1)] {
            add(gold, df, dr); // 13..=16
        }
        add(king, 0, -1); // 17
        add(king, 1, -1); // 18
        add(king, 1, 0); // 19
        add(king, 1, 1); // 20
        add(king, 0, 1); // 21
        for d in 1..=8 {
            add(bishop, d, -d); // 22 + 2*(d-1)
            add(bishop, d, d); // 23 + 2*(d-1)
        }
        for d in 1..=8 {
            add(rook, 0, -d); // 38 + 3*(d-1)
            add(rook, 0, d); // 39 + 3*(d-1)
            add(rook, d, 0); // 40 + 3*(d-1)
        }
        for d in 1..=8 {
            add(horse, d, -d); // 62 + 2*(d-1)
            add(horse, d, d); // 63 + 2*(d-1)
        }
        add(horse, 0, -1); // 78
        add(horse, 0, 1); // 79
        add(horse, 1, 0); // 80
        for d in 1..=8 {
            add(dragon, 0, -d); // 81 + 3*(d-1)
            add(dragon, 0, d); // 82 + 3*(d-1)
            add(dragon, d, 0); // 83 + 3*(d-1)
        }
        add(dragon, 1, -1); // 105
        add(dragon, 1, 1); // 106
    }
    assert_eq!(idx as usize, NUM_BOARD_FEATURES, "board feature count");

    // Verify fixed board indices used directly in `extract_mobility_i32`.
    assert_eq!(board[slot(pawn, 0, -1)], 0);
    assert_eq!(board[slot(knight, 1, -2)], 9);
    assert_eq!(board[slot(silver, 0, -1)], 10);
    assert_eq!(board[slot(silver, 1, -1)], 11);
    assert_eq!(board[slot(silver, 1, 1)], 12);
    assert_eq!(board[slot(gold, 0, -1)], 13);
    assert_eq!(board[slot(gold, 1, -1)], 14);
    assert_eq!(board[slot(gold, 1, 0)], 15);
    assert_eq!(board[slot(gold, 0, 1)], 16);
    assert_eq!(board[slot(king, 0, -1)], 17);
    assert_eq!(board[slot(king, 1, -1)], 18);
    assert_eq!(board[slot(king, 1, 0)], 19);
    assert_eq!(board[slot(king, 1, 1)], 20);
    assert_eq!(board[slot(king, 0, 1)], 21);
    assert_eq!(board[slot(horse, 0, -1)], 78);
    assert_eq!(board[slot(horse, 0, 1)], 79);
    assert_eq!(board[slot(horse, 1, 0)], 80);
    assert_eq!(board[slot(dragon, 1, -1)], 105);
    assert_eq!(board[slot(dragon, 1, 1)], 106);

    {
        let mut add = |pt: usize, df: i32, dr: i32| {
            let at = slot(pt, df, dr);
            if hand[at] < 0 {
                hand[at] = idx;
                idx += 1;
            }
        };

        add(pawn, 0, -1);
        for d in 1..=8 {
            add(lance, 0, -d);
        }
        add(knight, 1, -2);
        add(silver, 0, -1);
        add(silver, 1, -1);
        add(silver, 1, 1);
        for (df, dr) in [(0, -1), (1, -1), (1, 0), (0, 1)] {
            add(gold, df, dr);
        }
        for d in 1..=8 {
            add(bishop, d, -d);
            add(bishop, d, d);
        }
        for d in 1..=8 {
            add(rook, 0, -d);
            add(rook, 0, d);
            add(rook, d, 0);
        }
    }
    assert_eq!(idx as usize, NUM_MOBILITY, "total feature count");

    let board_lance_base = board[slot(lance, 0, -1)] as usize;
    let hand_lance_base = hand[slot(lance, 0, -1)] as usize;
    let hand_bishop_base = hand[slot(bishop, 1, -1)] as usize;
    let hand_rook_base = hand[slot(rook, 0, -1)] as usize;
    for d in 1..=8 {
        assert_eq!(
            board[slot(lance, 0, -d)] as usize,
            board_lance_base + (d - 1) as usize
        );
        assert_eq!(
            hand[slot(lance, 0, -d)] as usize,
            hand_lance_base + (d - 1) as usize
        );
        assert_eq!(
            hand[slot(bishop, d, -d)] as usize,
            hand_bishop_base + 2 * (d - 1) as usize
        );
        assert_eq!(
            hand[slot(bishop, d, d)] as usize,
            hand_bishop_base + 2 * (d - 1) as usize + 1
        );
        assert_eq!(
            hand[slot(rook, 0, -d)] as usize,
            hand_rook_base + 3 * (d - 1) as usize
        );
        assert_eq!(
            hand[slot(rook, 0, d)] as usize,
            hand_rook_base + 3 * (d - 1) as usize + 1
        );
        assert_eq!(
            hand[slot(rook, d, 0)] as usize,
            hand_rook_base + 3 * (d - 1) as usize + 2
        );
        assert_eq!(
            board[slot(horse, d, -d)] as usize,
            board[slot(bishop, d, -d)] as usize + 40
        );
        assert_eq!(
            board[slot(horse, d, d)] as usize,
            board[slot(bishop, d, d)] as usize + 40
        );
        assert_eq!(
            board[slot(dragon, 0, -d)] as usize,
            board[slot(rook, 0, -d)] as usize + 43
        );
        assert_eq!(
            board[slot(dragon, 0, d)] as usize,
            board[slot(rook, 0, d)] as usize + 43
        );
        assert_eq!(
            board[slot(dragon, d, 0)] as usize,
            board[slot(rook, d, 0)] as usize + 43
        );
    }

    // Edge bitboard masks.
    let r0 = rank_mask(0);
    let r1 = rank_mask(1);
    let r7 = rank_mask(7);
    let r8 = rank_mask(8);
    let f0 = file_mask(0);
    let f8 = file_mask(8);
    let not_r0 = Bitboard::FULL.and_not(r0);
    let not_r8 = Bitboard::FULL.and_not(r8);
    let not_f0 = Bitboard::FULL.and_not(f0);
    let not_f8 = Bitboard::FULL.and_not(f8);
    let not_r0_f0 = not_r0 & not_f0;
    let not_r0_f8 = not_r0 & not_f8;
    let not_r8_f0 = not_r8 & not_f0;
    let not_r8_f8 = not_r8 & not_f8;
    let not_r01 = Bitboard::FULL.and_not(r0 | r1);
    let not_r78 = Bitboard::FULL.and_not(r7 | r8);
    let not_r01_f0 = not_r01 & not_f0;
    let not_r01_f8 = not_r01 & not_f8;
    let not_r78_f0 = not_r78 & not_f0;
    let not_r78_f8 = not_r78 & not_f8;

    // Flat 81x81 lookup tables for board bishop and rook in Black's orientation.
    let mut board_bishop_at = Box::new([0u8; 81 * 81]);
    let mut board_rook_at = Box::new([0u8; 81 * 81]);
    for sq_i in 0..81u8 {
        let sq = Square::from_index(sq_i).expect("valid square");
        let (sf, sr) = (i32::from(sq.file()), i32::from(sq.rank()));
        for t_i in 0..81u8 {
            let t = Square::from_index(t_i).expect("valid square");
            let df = i32::from(t.file()) - sf;
            let dr = i32::from(t.rank()) - sr;
            let ab = board[slot(bishop, df, dr)];
            if ab >= 0 {
                board_bishop_at[sq_i as usize * 81 + t_i as usize] = ab as u8;
            }
            let ar = board[slot(rook, df, dr)];
            if ar >= 0 {
                board_rook_at[sq_i as usize * 81 + t_i as usize] = ar as u8;
            }
        }
    }

    // Precompute hand step-piece legal masks and per-direction valid_from masks.
    let hand_step_kinds = [
        PieceKind::Pawn,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ];
    let hand_step_offsets: [&[(i32, i32)]; 4] = [
        &[(0, -1)],
        &[(-1, -2), (1, -2)],
        &[(-1, -1), (0, -1), (1, -1), (-1, 1), (1, 1)],
        &[(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (0, 1)],
    ];
    let mut hand_step_legal = [[Bitboard::EMPTY; 4]; 2];
    let mut hand_step_dirs = [[[(0u8, Bitboard::EMPTY); 6]; 4]; 2];
    let mut hand_step_len = [[0usize; 4]; 2];

    for color in [Color::Black, Color::White] {
        let ci = color.index();
        for (ki, &kind) in hand_step_kinds.iter().enumerate() {
            let pt = pt_index(kind, false);
            for sq_i in 0..81u8 {
                let sq = Square::from_index(sq_i).expect("valid square");
                if drop_legal_rank(color, kind, i32::from(sq.rank())) {
                    hand_step_legal[ci][ki].set(sq);
                }
            }
            let offs = hand_step_offsets[ki];
            hand_step_len[ci][ki] = offs.len();
            for (di, &(df, dr_rel)) in offs.iter().enumerate() {
                let at = hand[slot(pt, df, dr_rel)];
                assert!(at >= 0, "hand step offset must map to valid feature");
                let dr = if color == Color::Black {
                    dr_rel
                } else {
                    -dr_rel
                };
                let mut valid_from = Bitboard::EMPTY;
                for sq_i in 0..81u8 {
                    let sq = Square::from_index(sq_i).expect("valid square");
                    let tf = i32::from(sq.file()) + df;
                    let tr = i32::from(sq.rank()) + dr;
                    if (0..9).contains(&tf) && (0..9).contains(&tr) {
                        valid_from.set(sq);
                    }
                }
                hand_step_dirs[ci][ki][di] = (at as u8, valid_from);
            }
        }
    }

    let LineLuts {
        hand_lance_b,
        hand_lance_w,
        line_lo,
        line_hi,
        line9_both,
        diags,
    } = build_line_luts();

    IndexTables {
        not_r0,
        not_r8,
        not_f0,
        not_f8,
        not_r0_f0,
        not_r0_f8,
        not_r8_f0,
        not_r8_f8,
        not_r01_f0,
        not_r01_f8,
        not_r78_f0,
        not_r78_f8,
        board_lance_base,
        board_bishop_at,
        board_rook_at,
        hand_step_legal,
        hand_step_dirs,
        hand_step_len,
        hand_lance_base,
        hand_lance_b,
        hand_lance_w,
        line_lo,
        line_hi,
        line9_both,
        diags,
        hand_bishop_base,
        hand_rook_base,
    }
}

pub(super) static TABLES: LazyLock<IndexTables> = LazyLock::new(index_tables);
