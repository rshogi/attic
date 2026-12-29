//! Bit-exact parity of the threat32 position state with the YaneuraOu
//! 10.00beta threat32 build (`YANEURAOU_ENGINE_NAGISA_V5`,
//! `HASH_KEY_BITS == 128`, `ENABLE_QUICK_DRAW=1`, `MAX_REPETITION_PLY=20`).
//!
//! `cpp_golden.txt` was dumped by a small harness linked against that build's
//! object files: for each game it prints, after setup and after every move,
//! null move and undo,
//!
//! ```text
//! <op> <usi> <key hi64> <key lo64> <nagisaShuffle> <pawn_key> <minor_piece_key>
//!      <non_pawn_key(WHITE)> <non_pawn_key(BLACK)> <is_repetition(16)>
//! ```
//!
//! (`op` = `I` setup, `M` move, `N` null move, `U` undo; the partial keys are
//! the reference accessors' 64-bit values, `raw ^ sideToMove`),
//! and every few plies `S <usi> <mask>`, where bit `i` of `mask` is
//! `see_ge(move, THRESHOLDS[i])` for every legal move. The games are a set of
//! scripted lines — a 20-ply cycle only the 20-ply window detects, a cycle
//! broken by a null move, captures, promotions and drops — plus random walks
//! biased toward quiet non-pawn moves so the shuffle count saturates, with
//! null moves and undos mixed in.
//!
//! To regenerate: build `cpp_golden_gen.cpp` against the threat32 objects
//! (every `.o` but `main.o`, same `-D` flags as `YaneuraOu-by-gcc`, including
//! `-DYANEURAOU_ENGINE_NAGISA_V5 -DENABLE_QUICK_DRAW=1 -DMAX_REPETITION_PLY=20`)
//! and run `gen < cpp_golden_games.txt > cpp_golden.txt`.

use crate::move_::{Move, parse_usi_move};
use crate::position::{Position, RepetitionState, Undo};
use crate::sfen::parse_sfen;

const GOLDEN: &str = include_str!("cpp_golden.txt");

/// The thresholds the harness swept, in mask-bit order.
const THRESHOLDS: [i32; 11] = [-1000, -300, -90, -1, 0, 1, 90, 173, 300, 683, 1000];

enum Played {
    Move(Move, Undo),
    Null,
}

fn rep_code(r: RepetitionState) -> u32 {
    match r {
        RepetitionState::None => 0,
        RepetitionState::Win => 1,
        RepetitionState::Lose => 2,
        RepetitionState::Draw => 3,
        RepetitionState::Superior => 4,
        RepetitionState::Inferior => 5,
    }
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap_or_else(|e| panic!("bad hex {s:?}: {e}"))
}

fn check_state(pos: &Position, f: &[&str], line: usize) {
    let ctx = || format!("golden line {line}: {}", f.join(" "));
    let hi = hex(f[2]);
    let lo = hex(f[3]);
    let shuffle: usize = f[4].parse().unwrap();
    let key128 = ((hi as u128) << 64) | lo as u128;
    assert_eq!(pos.key(), lo, "key lo64, {}", ctx());
    assert_eq!(pos.threat32_key128(), key128, "key128, {}", ctx());
    assert_eq!(pos.threat32_shuffle(), shuffle, "shuffle, {}", ctx());
    let tt = pos.threat32_tt_key();
    let (salt_lo, salt_hi) = crate::threat32::THREAT32_SHUFFLE_SALTS[shuffle];
    assert_eq!(tt as u64, lo ^ salt_lo, "tt lo64 (index), {}", ctx());
    assert_eq!(
        (tt >> 64) as u64,
        hi ^ salt_hi,
        "tt hi64 (signature), {}",
        ctx()
    );
    assert_eq!(
        tt as u64 & 1,
        pos.side_to_move().index() as u64,
        "tt lo bit 0 must be the side to move, {}",
        ctx()
    );
    // The reference's accessors return `key ^ sideToMove`; this port returns
    // the raw key and attic-search keeps the side as its own index. Every
    // 10.00beta key has bit 0 clear, so the two forms carry the same bits.
    let side = pos.side_to_move().index() as u64;
    let partial = [
        ("pawn_key", pos.pawn_key(), f[5]),
        ("minor_piece_key", pos.minor_piece_key(), f[6]),
        (
            "non_pawn_key(WHITE)",
            pos.non_pawn_key(crate::color::Color::White),
            f[7],
        ),
        (
            "non_pawn_key(BLACK)",
            pos.non_pawn_key(crate::color::Color::Black),
            f[8],
        ),
    ];
    for (name, raw, want) in partial {
        assert_eq!(raw & 1, 0, "{name} bit 0, {}", ctx());
        assert_eq!(raw ^ side, hex(want), "{name}, {}", ctx());
    }
    let rep: u32 = f[9].parse().unwrap();
    assert_eq!(
        rep_code(pos.is_repetition(16)),
        rep,
        "is_repetition, {}",
        ctx()
    );
}

#[test]
fn position_state_matches_the_reference_build() {
    let mut pos: Option<Position> = None;
    let mut stack: Vec<Played> = Vec::new();
    let (mut games, mut states, mut sees, mut saturated, mut reps) = (0, 0, 0, 0, 0);
    for (i, raw) in GOLDEN.lines().enumerate() {
        let line = i + 1;
        let f: Vec<&str> = raw.split_whitespace().collect();
        match f[0] {
            "G" => {
                let sfen = raw[2..].trim();
                pos = Some(parse_sfen(sfen).unwrap_or_else(|e| panic!("line {line}: {e:?}")));
                stack.clear();
                games += 1;
            }
            "E" => pos = None,
            "S" => {
                let p = pos.as_ref().expect("S inside a game");
                let m = parse_usi_move(f[1], p).unwrap_or_else(|e| panic!("line {line}: {e:?}"));
                let mask = u32::from_str_radix(f[2], 16).unwrap();
                for (bit, &t) in THRESHOLDS.iter().enumerate() {
                    assert_eq!(
                        p.see_ge(m, t),
                        mask >> bit & 1 == 1,
                        "see_ge({}, {t}) at golden line {line}",
                        f[1]
                    );
                }
                sees += 1;
            }
            op => {
                let p = pos.as_mut().expect("state line inside a game");
                match op {
                    "I" => {}
                    "M" => {
                        let m = parse_usi_move(f[1], p)
                            .unwrap_or_else(|e| panic!("line {line}: {e:?}"));
                        let undo = p.do_move(m);
                        stack.push(Played::Move(m, undo));
                    }
                    "N" => {
                        p.do_null_move();
                        stack.push(Played::Null);
                    }
                    "U" => match stack.pop().expect("undo with nothing played") {
                        Played::Move(m, undo) => p.undo_move(m, undo),
                        Played::Null => p.undo_null_move(),
                    },
                    other => panic!("line {line}: unknown op {other:?}"),
                }
                check_state(p, &f, line);
                states += 1;
                saturated += usize::from(f[4] == "24");
                reps += usize::from(f[9] != "0");
            }
        }
    }
    // Guard against a truncated fixture silently passing.
    assert_eq!(games, 11);
    assert!(states > 700, "{states}");
    assert!(sees > 5000, "{sees}");
    assert!(saturated > 50, "{saturated}");
    assert!(reps >= 9, "{reps}");
}

/// The 20-ply cycle of the first scripted game is a repetition only because
/// the window is 20 plies: a 16-ply window would miss it.
#[test]
fn twenty_ply_cycle_is_a_draw() {
    let mut p = Position::startpos();
    let line = "2h3h 8b7b 3h4h 7b8b 4h5h 8b7b 5h6h 7b8b 6h2h 8b7b \
                2h3h 7b8b 3h4h 8b7b 4h5h 7b8b 5h6h 8b7b 6h2h 7b8b";
    let moves: Vec<&str> = line.split_whitespace().collect();
    for (i, s) in moves.iter().enumerate() {
        let m = parse_usi_move(s, &p).unwrap();
        p.do_move(m);
        let want = if i + 1 == moves.len() {
            RepetitionState::Draw
        } else {
            RepetitionState::None
        };
        assert_eq!(p.is_repetition(1), want, "after ply {}", i + 1);
    }
    assert_eq!(p.key(), Position::startpos().key());
    // Same position, but 20 quiet plies on: the TT key differs by the salt.
    assert_eq!(p.threat32_shuffle(), 20);
    assert_eq!(p.threat32_key128(), Position::startpos().threat32_key128());
    assert_ne!(p.threat32_tt_key(), Position::startpos().threat32_tt_key());
}

/// The shuffle count saturates at 24, a null move keeps it, undo restores it,
/// and a pawn move, capture or drop resets it.
#[test]
fn shuffle_counter_lifecycle() {
    let mut p = Position::startpos();
    assert_eq!(p.threat32_shuffle(), 0);
    let mut undos = Vec::new();
    for i in 0..30 {
        let s = ["2h3h", "8b7b", "3h2h", "7b8b"][i % 4];
        let m = parse_usi_move(s, &p).unwrap();
        undos.push((m, p.do_move(m)));
        assert_eq!(p.threat32_shuffle(), (i + 1).min(24));
    }
    p.do_null_move();
    assert_eq!(p.threat32_shuffle(), 24);
    p.undo_null_move();
    for i in (0..30).rev() {
        let (m, u) = undos.pop().unwrap();
        p.undo_move(m, u);
        assert_eq!(p.threat32_shuffle(), i.min(24));
    }
    assert_eq!(p.threat32_tt_key(), Position::startpos().threat32_tt_key());
    let m = parse_usi_move("2h3h", &p).unwrap();
    p.do_move(m);
    let m = parse_usi_move("3c3d", &p).unwrap();
    p.do_move(m);
    assert_eq!(p.threat32_shuffle(), 0, "a pawn move resets");
}

/// [`Position::refresh_keys`] (the sfen path) and the incremental update agree
/// on the high word too.
#[test]
fn high_word_survives_a_sfen_round_trip() {
    let mut p = Position::startpos();
    for s in ["7g7f", "3c3d", "8h2b+", "3a2b", "B*4e", "2b3c", "4e3d+"] {
        let m = parse_usi_move(s, &p).unwrap();
        p.do_move(m);
        let fresh = parse_sfen(&crate::sfen::format_sfen(&p)).unwrap();
        assert_eq!(fresh.threat32_key128(), p.threat32_key128(), "after {s}");
        // A fresh setup has no history, so only the salt can differ.
        assert_eq!(fresh.threat32_shuffle(), 0);
    }
}
