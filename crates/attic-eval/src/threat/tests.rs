use super::*;
use attic_state::parse_sfen;

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

#[test]
fn every_class_makes_the_documented_number_of_moves() {
    // `Tables::build` asserts this for all 18 patterns; building them is the test.
    let t = Tables::build();
    assert_eq!(
        t.block_start[1][8][1][8] as usize + ATTACKS_PER_CLASS[8],
        EDGE_ROWS
    );
    assert_eq!(ATTACKS_PER_CLASS.iter().sum::<usize>() * 36, EDGE_ROWS);
}

#[test]
fn pattern_rows_are_a_bijection_onto_the_class_block() {
    let t = tables();
    for pattern in 0..18 {
        let class = pattern % 9;
        let mut seen = vec![false; ATTACKS_PER_CLASS[class]];
        for from in 0..81 {
            for to in 0..81 {
                let v = t.pattern_row[(pattern * 81 + from) * 81 + to];
                if v != u16::MAX {
                    assert!(!std::mem::replace(&mut seen[v as usize], true));
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "pattern {pattern}");
    }
}

#[test]
fn frames_turn_for_white_and_mirror_on_request() {
    let t = tables();
    assert_eq!(t.frame[0][0][10], 10);
    assert_eq!(t.frame[1][0][10], 70);
    assert_eq!(t.frame[0][1][10], mirror(10) as u8);
    assert_eq!(t.frame[1][1][10], mirror(70) as u8);
    assert_eq!(mirror(0), 72);
    assert_eq!(mirror(80), 8);
}

#[test]
fn the_empty_board_move_sets_are_the_shogi_ones() {
    // A lance on the corner square, toward rank one: nothing; toward rank nine: the file.
    assert!(empty_board_targets(1, false, 0).is_empty());
    assert_eq!(empty_board_targets(1, true, 0), (1..9).collect::<Vec<_>>());
    // A knight on the middle file and rank five jumps two ranks, one file either side.
    assert_eq!(
        empty_board_targets(2, false, 4 * 9 + 4),
        vec![3 * 9 + 2, 5 * 9 + 2]
    );
    // A dragon on the centre reaches 16 + 4 squares.
    assert_eq!(empty_board_targets(8, false, 4 * 9 + 4).len(), 20);
}

#[test]
fn startpos_edges_are_found_in_ascending_key_order() {
    let pos = parse_sfen(STARTPOS).unwrap();
    let lists = build_lists(&pos);
    for list in &lists {
        let keys: Vec<u32> = list.edges[..list.len as usize]
            .iter()
            .map(|e| e >> ROW_BITS)
            .collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]), "{keys:?}");
        assert!(list.edge_count() > 0);
        // No row is repeated.
        let mut rows = list.rows();
        rows.sort_unstable();
        assert!(rows.windows(2).all(|w| w[0] != w[1]));
    }
}

#[test]
fn startpos_is_the_same_for_both_sides_by_symmetry() {
    // The start position is symmetric under the turn that maps Black to White, so each
    // perspective sees the same set of rows.
    let pos = parse_sfen(STARTPOS).unwrap();
    let lists = build_lists(&pos);
    let mut a = lists[0].rows();
    let mut b = lists[1].rows();
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
}

#[test]
fn opponent_pieces_attacking_each_other_are_not_features() {
    // Two White pawns in a file, the front one attacked by the rear? No: a white pawn
    // attacks toward rank nine, so put them so that one attacks the other. Black has
    // nothing but its king. Black's list has no edge; White's has the one.
    let pos = parse_sfen("4k4/9/9/9/4p4/4p4/9/9/4K4 b - 1").unwrap();
    let lists = build_lists(&pos);
    assert_eq!(
        lists[0].edge_count(),
        0,
        "Black does not see White's pawn on White's pawn"
    );
    assert_eq!(lists[1].edge_count(), 1, "White sees its own attack");
}

#[test]
fn a_king_is_neither_attacker_nor_target() {
    let pos = parse_sfen("4k4/4P4/9/9/9/9/9/4p4/4K4 b - 1").unwrap();
    let lists = build_lists(&pos);
    // The pawn on 5b attacks the king on 5a, and the pawn on 5h attacks the king on 5i;
    // neither is an edge.
    assert_eq!(lists[0].edge_count(), 0);
    assert_eq!(lists[1].edge_count(), 0);
}

#[test]
fn a_slider_stops_at_the_first_piece_and_attacks_it() {
    // A Black rook on the file with a White pawn then a White gold behind it.
    let pos = parse_sfen("4k4/9/9/4g4/4p4/9/9/4R4/4K4 b - 1").unwrap();
    let lists = build_lists(&pos);
    // Rook (5h) attacks the pawn (5e) and not the gold (5d) behind it.
    // The pawn attacks toward rank nine: the square 5f; empty. The gold attacks 5e: the
    // pawn, its own side's piece, which Black does not see (both White).
    // Black sees: rook -> pawn. White sees: rook -> pawn, gold -> pawn.
    assert_eq!(lists[0].edge_count(), 1);
    assert_eq!(lists[1].edge_count(), 2);
}

/// [`king_count_bucket`] square by square over the camp, whoever stands there.
fn king_count_bucket_by_squares(pos: &Position, color: Color) -> u32 {
    let hand = pos.hand(color);
    let mut count = 0u32;
    for kind in [
        PieceKind::Pawn,
        PieceKind::Lance,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
    ] {
        count += hand.count(kind) as u32;
    }
    count += 5 * (hand.count(PieceKind::Bishop) as u32 + hand.count(PieceKind::Rook) as u32);
    let board = pos.board();
    for sq in (board.occupied() & promotion_zone(color)).squares() {
        let Some(piece) = board.get(sq) else { continue };
        if piece.color != color || piece.kind == PieceKind::King {
            continue;
        }
        count += if matches!(piece.kind, PieceKind::Bishop | PieceKind::Rook) {
            5
        } else {
            1
        };
    }
    (count >> 2).min(7)
}

#[test]
fn the_king_count_bucket_matches_the_square_scan() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut nonzero = 0;
    for _ in 0..40 {
        let mut pos = parse_sfen(STARTPOS).unwrap();
        for _ in 0..200 {
            for color in [Color::Black, Color::White] {
                let bucket = king_count_bucket(&pos, color);
                assert_eq!(bucket, king_count_bucket_by_squares(&pos, color), "{pos:?}");
                nonzero += usize::from(bucket != 0);
            }
            let mut moves = Vec::new();
            pos.generate_legal_all(&mut moves);
            if moves.is_empty() {
                break;
            }
            let mv = moves[(next() % moves.len() as u64) as usize];
            let _ = pos.do_move(mv);
        }
    }
    assert!(nonzero > 1000, "{nonzero}");
}

/// [`build_lists`] against [`build_lists_reference`] along random games that drop
/// pieces whenever they can, so that the boards fill up and the lists reach the cap,
/// under both the shared pass and the separate one.
#[test]
fn build_lists_matches_the_reference_along_random_games() {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let starts = [
        STARTPOS,
        "l3k3l/9/9/9/9/9/9/9/L3K3L b 2R2B4G4S4N18P 1",
        "l4k2l/9/9/9/9/9/9/9/L2K4L w 2R2B4G4S4N18P 1",
        "4k4/9/4r4/9/9/9/4B4/9/4K4 b RG2gs2n3p 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    ];
    let (mut positions, mut capped, mut separate, mut shared_capped) = (0, 0, 0, 0);
    for round in 0..30 {
        for start in starts {
            let mut pos = parse_sfen(start).unwrap();
            for _ in 0..160 {
                let got = build_lists(&pos);
                let want = build_lists_reference(&pos);
                assert_eq!(got, want, "{pos:?}");
                positions += 1;
                let full = got.iter().any(|l| l.edge_count() == MAX_EDGES);
                capped += usize::from(full);
                let bk = pos.king_square(Color::Black).unwrap().file() >= 5;
                let wk = pos.king_square(Color::White).unwrap().file() <= 3;
                separate += usize::from(bk != wk);
                shared_capped += usize::from(full && bk == wk);

                let mut moves = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let drops: Vec<_> = moves.iter().copied().filter(|m| m.is_drop()).collect();
                let pool = if !drops.is_empty() && (next() % 4 != 0 || round % 2 == 0) {
                    &drops
                } else {
                    &moves
                };
                let mv = pool[(next() % pool.len() as u64) as usize];
                let _ = pos.do_move(mv);
            }
        }
    }
    // Random play rarely fills a list; packed boards do. Every non-king piece stands in
    // ranks three to seven, the kings on their back ranks on any file.
    let kinds = [
        ('p', 18),
        ('l', 4),
        ('n', 4),
        ('s', 4),
        ('g', 4),
        ('b', 2),
        ('r', 2),
    ];
    for _ in 0..3000 {
        let mut cells: [Option<String>; 81] = std::array::from_fn(|_| None);
        let mut free: Vec<usize> = (0..81).filter(|i| (2..7).contains(&(i % 9))).collect();
        // Mostly one side's pieces, mostly promoted: golds everywhere, so that one
        // perspective sees well over the cap.
        let black_share = [2u64, 6, 7][(next() % 3) as usize];
        for (ch, count) in kinds {
            for _ in 0..count {
                if free.is_empty() {
                    continue;
                }
                let sq = free.swap_remove((next() % free.len() as u64) as usize);
                let mut c = if next() % 8 < black_share {
                    ch.to_ascii_uppercase()
                } else {
                    ch
                }
                .to_string();
                // Unpromoted pawns may share a file, which the enumeration does not care
                // about.
                if ch != 'g' && next() % 4 != 0 {
                    c.insert(0, '+');
                }
                cells[sq] = Some(c);
            }
        }
        let bk = (next() % 9) as usize * 9 + 8;
        let wk = (next() % 9) as usize * 9;
        cells[bk] = Some("K".into());
        cells[wk] = Some("k".into());
        let mut sfen = String::new();
        for rank in 0..9 {
            let mut empty = 0;
            for file in (0..9).rev() {
                match &cells[file * 9 + rank] {
                    Some(c) => {
                        if empty > 0 {
                            sfen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        sfen.push_str(c);
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                sfen.push_str(&empty.to_string());
            }
            if rank < 8 {
                sfen.push('/');
            }
        }
        sfen.push_str(" b - 1");
        let pos = parse_sfen(&sfen).unwrap_or_else(|e| panic!("{sfen}: {e:?}"));
        let got = build_lists(&pos);
        assert_eq!(got, build_lists_reference(&pos), "{sfen}");
        positions += 1;
        let full = got.iter().any(|l| l.edge_count() == MAX_EDGES);
        capped += usize::from(full);
        let (b, w) = (bk / 9 >= 5, wk / 9 <= 3);
        separate += usize::from(b != w);
        shared_capped += usize::from(full && b == w);
    }

    assert!(positions > 10_000, "{positions}");
    assert!(capped > 100, "only {capped} positions reached the cap");
    assert!(separate > 100, "only {separate} positions mirrored apart");
    assert!(
        shared_capped > 10,
        "only {shared_capped} capped in a shared pass"
    );
    eprintln!(
        "{positions} positions, {capped} capped ({shared_capped} in a shared pass), {separate} mirrored apart"
    );
}

/// `build_lists` takes a piece's class from the board's attack-pattern slot it sits
/// in, so the two numberings must agree for every piece but the king.
#[test]
fn pattern_slots_are_the_classes() {
    for code in 0..Piece::CODES {
        let piece = Piece::from_code(code);
        if piece.kind == PieceKind::King {
            continue;
        }
        let sq = Square::from_index(40).unwrap();
        let mut pos = parse_sfen("4k4/9/9/9/9/9/9/9/4K4 b - 1").unwrap();
        pos.board_mut().set(sq, Some(piece));
        let board = pos.board();
        let slots: Vec<usize> = (0..10)
            .filter(|&slot| board.pieces_pattern(piece.color, slot).test(sq))
            .collect();
        assert_eq!(slots, vec![class_of(piece)], "{piece:?}");
    }
}

fn diff_applies(old: &ThreatList, new: &ThreatList) {
    let mut d = ThreatDiff::new();
    d.between(old, new);
    let mut rows: Vec<u32> = old.rows();
    for r in d.removed() {
        let at = rows
            .iter()
            .position(|x| x == r)
            .expect("removed row was present");
        rows.swap_remove(at);
    }
    rows.extend_from_slice(d.added());
    rows.sort_unstable();
    let mut want = new.rows();
    want.sort_unstable();
    assert_eq!(rows, want);
}

#[test]
fn a_diff_turns_one_list_into_the_other() {
    let sfens = [
        STARTPOS,
        "4k4/9/9/4g4/4p4/9/9/4R4/4K4 b - 1",
        "4k4/9/9/9/4p4/4p4/9/9/4K4 b - 1",
        "lnsgkgsnl/1r5b1/pppp1pppp/4p4/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 1",
    ];
    let lists: Vec<[ThreatList; 2]> = sfens
        .iter()
        .map(|s| build_lists(&parse_sfen(s).unwrap()))
        .collect();
    for a in &lists {
        for b in &lists {
            for p in 0..2 {
                diff_applies(&a[p], &b[p]);
            }
        }
    }
}
