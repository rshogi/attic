//! The incremental accumulator against a rebuild and against the full evaluation.
//!
//! A synthetic model stands in for the real one: the two large row tables are allocated
//! zeroed (untouched pages cost nothing) and only the rows a test's positions use are
//! filled, each by a pure function of its row number, so a row reads the same whenever
//! it is filled. Some columns take full-range values so the sums wrap.
//!
//! With `ATTIC_THREAT32_MODEL` set (an `EvalDir` or its `nn.bin`), the same walks run
//! on the real model too; run that in release mode.

use attic_state::{Move, Position, STARTPOS_SFEN, format_sfen, parse_sfen, parse_usi_move};

use super::api::{Accumulator, FinnyCache, MoveDelta};
use super::incremental::{MAX_ATTACKS, State, Stats, Status, sorted_rows};
use super::model::{
    ATTACK_CLASSES, AUX_ROWS, Dense, Model, NETWORKS, PIECE_DIMS, PRIMARY_ROWS, SQ_NB, WIDTH,
};
use super::{Threat32Network, evaluate, evaluate_with};

#[path = "incremental_cache_tests.rs"]
mod cache;
#[path = "incremental_dirty_tests.rs"]
mod dirty;
#[path = "incremental_progress_tests.rs"]
mod progress;
#[path = "incremental_scalar_tests.rs"]
mod scalar;

/// 170 attacks between non-king pieces: past Sirius's cap of 128.
const CROWDED: &str = "k8/9/1+P+P+P+P+P+P2/1+P+P+P+P+P+P2/1+P+P+P+P+P+P2/1+L+L+L+L+N+N2/\
                       1+N+N+S+S+S+S2/1GGGG+R+R2/8K b 2B 1";

fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn small(x: u64, span: u64) -> i64 {
    (mix(x) % (2 * span + 1)) as i64 - span as i64
}

fn synthetic() -> Threat32Network {
    let dense = |b: u64| Dense {
        b0: std::array::from_fn(|o| small(b << 20 | o as u64, 2000) as i32),
        w0: (0..32 * WIDTH)
            .map(|k| small(b << 40 | k as u64, 5) as i8)
            .collect(),
        b1: std::array::from_fn(|o| small(b << 24 | o as u64, 2000) as i32),
        w1: (0..32 * 64)
            .map(|k| small(b << 44 | k as u64, 20) as i8)
            .collect(),
        b2: small(b, 5000) as i32,
        w2: std::array::from_fn(|i| small(b << 48 | i as u64, 30) as i8),
    };
    let mut model = Model {
        id: super::model::next_model_id(),
        bias: (0..WIDTH).map(|c| small(c as u64 + 7, 40) as i16).collect(),
        primary: super::model::Table::zeroed(PRIMARY_ROWS * WIDTH),
        auxiliary: super::model::Table::zeroed(AUX_ROWS * WIDTH),
        networks: (0..NETWORKS as u64).map(dense).collect(),
        // Irregular mantissas, so the f32 sum depends on its order.
        units: Vec::new(),
        king_piece: (0..SQ_NB * PIECE_DIMS)
            .map(|k| small(k as u64 ^ 0x5555, 1_000_000) as f32 * 1.37e-7)
            .collect(),
        // Every row in range: Black's base plus 16 bits, White's base minus 16 bits.
        bases: (0..2048usize)
            .map(|k| match k % 2 {
                0 => ((k / 2 * 97) % 150_000) as i32,
                _ => 65_535 + ((k / 2 * 89) % 150_000) as i32,
            })
            .collect(),
        relations: (0..ATTACK_CLASSES * SQ_NB * SQ_NB)
            .map(|k| mix(k as u64 ^ 0xAAAA) as u32)
            .collect(),
        attack_class: std::array::from_fn(|c| (c % ATTACK_CLASSES) as i32),
    };
    model.prepare_progress();
    Threat32Network {
        model,
        packed: false,
    }
}

fn weight(row: u64, col: usize, span: u64) -> i64 {
    // One column in eight spans the whole type, so the sums wrap.
    if col.is_multiple_of(8) {
        mix(row << 11 | col as u64) as i64
    } else {
        small(row << 11 | col as u64, span)
    }
}

/// Fills every row `pos` uses (idempotent: a row's values depend only on its number).
fn prime(net: &mut Threat32Network, pos: &Position) {
    let Some(rows) = sorted_rows(&net.model, pos) else {
        return;
    };
    let m = &mut net.model;
    for (primary, attacks) in &rows {
        for &r in primary {
            for c in 0..WIDTH {
                m.primary[r as usize * WIDTH + c] = weight(u64::from(r), c, 300) as i16;
            }
        }
        for &r in attacks {
            for c in 0..WIDTH {
                m.auxiliary[r as usize * WIDTH + c] = weight(u64::from(r) | 1 << 40, c, 60) as i8;
            }
        }
    }
}

fn assert_same(got: &State, want: &State, what: &str) {
    assert_eq!(got.status, want.status, "{what}: status");
    if want.status != Status::Valid {
        return;
    }
    assert_eq!(got.kings, want.kings, "{what}: kings");
    assert_eq!(
        got.progress.to_bits(),
        want.progress.to_bits(),
        "{what}: progress"
    );
    assert_eq!(got.snapshot, want.snapshot, "{what}: snapshot");
    for p in 0..2 {
        assert!(got.accs[p] == want.accs[p], "{what}: perspective {p}'s sum");
    }
}

fn refreshed(net: &Threat32Network, pos: &Position) -> Accumulator {
    let mut acc = Accumulator::new();
    acc.refresh(net, pos);
    acc
}

fn usi(pos: &Position, mv: &str) -> Move {
    parse_usi_move(mv, pos).unwrap_or_else(|e| panic!("{mv}: {e:?}"))
}

/// The derive's statistics for `mv` from `pos`, after checking the child against a
/// rebuild and the oracle.
fn derive_one(net: &mut Threat32Network, pos: &mut Position, mv: Move) -> Stats {
    prime(net, pos);
    let parent = refreshed(net, pos);
    let undo = pos.do_move(mv);
    prime(net, pos);
    let mut child = Box::new(State::EMPTY);
    let stats = State::derive(parent.state(), &mut child, &net.model, pos);
    assert_same(&child, refreshed(net, pos).state(), &format_sfen(pos));
    assert_eq!(child.evaluate(&net.model, pos), evaluate(net, pos));
    pos.undo_move(mv, undo);
    stats
}

#[test]
fn a_quiet_move_uses_both_differences() {
    let mut net = synthetic();
    let mut pos = parse_sfen(STARTPOS_SFEN).unwrap();
    // 7g7f: a pawn's row moves (one out, one in); the 8h bishop's ray now ends on
    // White's pawn on 3c instead of its own pawn on 7g, and the 8i knight no longer
    // reaches a piece on 7g (two attacks out, one in). No king moves, so no rebuild.
    let mv = usi(&pos, "7g7f");
    let stats = derive_one(&mut net, &mut pos, mv);
    assert_eq!(
        stats,
        Stats {
            rebuilt: [false; 2],
            primary: [2, 2],
            attacks: [3, 3],
        }
    );
}

#[test]
fn a_king_move_rebuilds_only_its_own_perspective() {
    let mut net = synthetic();
    let mut pos = parse_sfen(STARTPOS_SFEN).unwrap();
    let mv = usi(&pos, "5i5h");
    let stats = derive_one(&mut net, &mut pos, mv);
    assert_eq!(stats.rebuilt, [true, false]);
    // White's view: Black's king row moves.
    assert_eq!(stats.primary[1], 2);
}

#[test]
fn the_crowded_fixture_keeps_every_attack() {
    let mut net = synthetic();
    let pos = parse_sfen(CROWDED).unwrap();
    prime(&mut net, &pos);
    let acc = refreshed(&net, &pos);
    let st = acc.state();
    assert_eq!(st.status, Status::Valid);
    for (p, (_, attacks)) in sorted_rows(&net.model, &pos).unwrap().iter().enumerate() {
        assert_eq!(attacks.len(), 170, "perspective {p}");
    }
    const { assert!(170 > 128 && 170 <= MAX_ATTACKS) };
    assert_eq!(evaluate_with(&net, &acc, &pos), evaluate(&net, &pos));
}

/// A random walk from `sfen` through the search's own entry points: every child derived
/// from its parent (and again from an ancestor), checked against a rebuild and the
/// oracle; null moves read through the parent's accumulator; unmakes drop back to an
/// untouched parent.
fn walk(net: &mut Threat32Network, sfen: &str, seed: u64, plies: usize, synthetic: bool) -> usize {
    let mut pos = parse_sfen(sfen).unwrap();
    if synthetic {
        prime(net, &pos);
    }
    let mut stack = vec![(refreshed(net, &pos), Move::none(), None)];
    let mut cache = FinnyCache::new();
    let mut both = 0;
    for ply in 0..plies as u64 {
        let r = mix(seed << 32 | ply);
        let (top, _, _) = stack.last().expect("root");
        assert_eq!(
            evaluate_with(net, top, &pos),
            evaluate(net, &pos),
            "{}",
            format_sfen(&pos)
        );
        if r.is_multiple_of(7) && !pos.in_check() {
            pos.do_null_move();
            assert_eq!(evaluate_with(net, top, &pos), evaluate(net, &pos), "null");
            pos.undo_null_move();
        }
        if r.is_multiple_of(5) && stack.len() > 1 {
            let (_, mv, undo) = stack.pop().expect("a child");
            pos.undo_move(mv, undo.expect("a move"));
            continue;
        }
        let mut moves = Vec::new();
        pos.generate_legal_all(&mut moves);
        if moves.is_empty() {
            break;
        }
        let mv = moves[(r >> 8) as usize % moves.len()];
        let delta = MoveDelta::from_move(&pos, mv);
        let undo = pos.do_move(mv);
        if synthetic {
            prime(net, &pos);
        }
        let parent = &stack.last().expect("root").0;
        let mut child = Accumulator::new();
        Accumulator::derive_into_cached(parent, &mut child, net, &pos, &delta, &mut cache);
        assert_same(
            child.state(),
            refreshed(net, &pos).state(),
            &format_sfen(&pos),
        );
        let mut again = Box::new(State::EMPTY);
        let stats = State::derive(parent.state(), &mut again, &net.model, &pos);
        both += (0..2)
            .filter(|&p| !stats.rebuilt[p] && stats.primary[p] > 0 && stats.attacks[p] > 0)
            .count();
        // The search derives across plies it skipped: from an ancestor up to eight
        // plies up, with and without the cache.
        let up = (r >> 40) as usize % stack.len().min(8);
        let ancestor = &stack[stack.len() - 1 - up].0;
        let mut jumped = Box::new(State::EMPTY);
        State::derive(ancestor.state(), &mut jumped, &net.model, &pos);
        assert_same(
            &jumped,
            child.state(),
            &format!("{} (jump {})", format_sfen(&pos), up + 1),
        );
        let mut jumped = Accumulator::new();
        Accumulator::derive_into_cached(ancestor, &mut jumped, net, &pos, &delta, &mut cache);
        assert_same(jumped.state(), child.state(), "jump through the cache");
        stack.push((child, mv, Some(undo)));
    }
    both
}

#[test]
fn random_walks_match_a_rebuild_and_the_oracle() {
    let mut net = synthetic();
    let mut both = 0;
    for (i, sfen) in [STARTPOS_SFEN, CROWDED].into_iter().enumerate() {
        for seed in 0..6 {
            both += walk(&mut net, sfen, (i as u64) << 8 | seed, 120, true);
        }
    }
    assert!(both > 100, "derives that used both differences: {both}");
}

#[test]
fn update_after_move_leaves_the_parent_and_the_position_unchanged() {
    let mut net = synthetic();
    let mut pos = parse_sfen(CROWDED).unwrap();
    prime(&mut net, &pos);
    let mut moves = Vec::new();
    pos.generate_legal_all(&mut moves);
    let parent = refreshed(&net, &pos);
    let before = (parent.state().clone(), format_sfen(&pos), pos.key());
    for &mv in moves.iter().take(40) {
        let undo = pos.do_move(mv);
        prime(&mut net, &pos);
        let want = refreshed(&net, &pos);
        pos.undo_move(mv, undo);
        let child = parent.update_after_move(&net, &mut pos, mv);
        assert_same(parent.state(), &before.0, "parent");
        assert_eq!((format_sfen(&pos), pos.key()), (before.1.clone(), before.2));
        assert_same(child.state(), want.state(), "child");
    }
}

#[test]
fn invalid_and_empty_parents_rebuild() {
    let mut net = synthetic();
    // Black's pawn attacking White's pawn names a row below zero: the reference's zero.
    net.model.bases[(32 + 17) * 2] = -100_000;
    let mut pos = parse_sfen("4k4/9/9/9/4p4/4P4/9/9/4K4 b - 1").unwrap();
    let invalid = refreshed(&net, &pos);
    assert_eq!(invalid.state().status, Status::Invalid);
    assert_eq!(evaluate_with(&net, &invalid, &pos), 0);
    assert_eq!(evaluate(&net, &pos), 0);
    // Capturing the pawn ends the attack; the child of the invalid parent is rebuilt.
    let mv = usi(&pos, "5f5e");
    let undo = pos.do_move(mv);
    prime(&mut net, &pos);
    pos.undo_move(mv, undo);
    let child = invalid.update_after_move(&net, &mut pos, mv);
    let _ = pos.do_move(mv);
    assert_same(
        child.state(),
        refreshed(&net, &pos).state(),
        "after an invalid parent",
    );
    assert_eq!(child.state().status, Status::Valid);
    assert_eq!(evaluate_with(&net, &child, &pos), evaluate(&net, &pos));
    // An accumulator never filled evaluates from the position, and derives as a rebuild.
    let empty = Accumulator::new();
    assert_eq!(evaluate_with(&net, &empty, &pos), evaluate(&net, &pos));
    let mut fresh = Box::new(State::EMPTY);
    let stats = State::derive(empty.state(), &mut fresh, &net.model, &pos);
    assert_eq!(stats.rebuilt, [true, true]);
    assert_same(
        &fresh,
        refreshed(&net, &pos).state(),
        "after an empty parent",
    );
}

#[test]
fn the_real_model_matches_the_oracle_along_random_walks() {
    let Some(path) = std::env::var_os("ATTIC_THREAT32_MODEL") else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipped");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let nn = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    let mut net = super::load_network(&nn).expect("load the model");
    let mut both = 0;
    for (i, sfen) in [STARTPOS_SFEN, CROWDED].into_iter().enumerate() {
        for seed in 0..8 {
            both += walk(&mut net, sfen, (i as u64) << 8 | seed, 200, false);
        }
    }
    assert!(both > 100, "{both}");
}
