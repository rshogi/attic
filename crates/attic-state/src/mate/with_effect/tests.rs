use crate::move_::{format_usi_move, parse_usi_move};
use crate::position::Position;
use crate::sfen::parse_sfen;

/// What the detector answers, in USI.
fn mate(pos: &Position) -> String {
    pos.mate_1ply_with_effect()
        .map_or("none".to_string(), format_usi_move)
}

/// Whether the side to move is checkmated.
fn is_mated(pos: &Position) -> bool {
    let mut moves = Vec::new();
    pos.generate_legal_all(&mut moves);
    pos.in_check() && moves.is_empty()
}

/// The reference's own answers: every kind of drop and move by both sides, and the positions
/// where the other detector says something else.
#[test]
fn answers_match_yaneuraou() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/mate-with-effect/yaneuraou-10.tsv"
    );
    let rows = std::fs::read_to_string(path).expect("the fixture is in the repository");
    let (mut mates, mut differ) = (0, 0);
    for row in rows.lines() {
        let (want, sfen) = row.split_once('\t').expect("answer, tab, SFEN");
        let mut pos = parse_sfen(sfen).expect("the SFEN parses");
        assert_eq!(mate(&pos), want, "{sfen}");
        let answer = pos.mate_1ply_with_effect();
        differ += usize::from(answer != pos.mate_1ply());
        if let Some(mv) = answer {
            pos.do_move(mv);
            assert!(is_mated(&pos), "{want} does not mate in {sfen}");
            mates += 1;
        }
    }
    assert!(mates > 300, "only {mates} mates");
    assert!(
        differ > 200,
        "only {differ} answers tell the detectors apart"
    );
}

/// Gold before rook, where the other detector tries the rook first.
#[test]
fn a_gold_is_dropped_before_a_rook() {
    let pos = parse_sfen("4k4/9/4P4/9/9/9/9/9/4K4 b RG 1").unwrap();
    assert_eq!(mate(&pos), "G*5b");
}

/// The gold on 5a attacks 4b, but the rook on 9a pins it. Its attack still counts, so the mate
/// goes unseen.
#[test]
fn a_pinned_defender_still_defends() {
    let free = parse_sfen("5k3/9/5P3/9/9/9/9/9/4K4 b G 1").unwrap();
    assert_eq!(mate(&free), "G*4b");
    let mut guarded = parse_sfen("R3gk3/9/5P3/9/9/9/9/9/4K4 b G 1").unwrap();
    assert_eq!(mate(&guarded), "none");
    let drop = parse_usi_move("G*4b", &guarded).unwrap();
    guarded.do_move(drop);
    assert!(is_mated(&guarded), "the pinned gold cannot take");
}

/// The pawn's only support on 2c is the rook it uncovers. 10.00beta has a pass for such mates
/// that never finds one; see the module head.
#[test]
fn a_mate_supported_from_behind_is_missed_as_in_the_reference() {
    let sfen = "1n3gbnl/1rs2gk2/l2p1p1pp/p1p2spP1/4p4/PSPPP1P2/1P1G1PNRP/3KG4/LNB3S1L b P 37";
    let mut pos = parse_sfen(sfen).unwrap();
    assert_eq!(mate(&pos), "none");
    let push = parse_usi_move("2d2c+", &pos).unwrap();
    pos.do_move(push);
    assert!(is_mated(&pos));
}

#[test]
fn a_position_without_a_mate_or_a_king_has_none() {
    assert_eq!(mate(&Position::startpos()), "none");
    assert_eq!(mate(&Position::empty()), "none");
}
