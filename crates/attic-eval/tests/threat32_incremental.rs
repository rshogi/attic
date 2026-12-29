//! Threat32: an accumulator carried down a line of moves must evaluate exactly as a full
//! evaluation of the position it reaches.
//!
//! Every ply of a deterministic pseudo-random game is derived with
//! `Accumulator::derive_into_cached` from its parent's accumulator (one `FinnyCache` kept
//! for the whole run), and `evaluate_with` on the result is compared with an independent
//! `evaluate` of the position, with `evaluate_with` on a fresh `refresh`, and with
//! `evaluate` of the position rebuilt from its SFEN. The lines are steered towards the
//! cases an incremental update gets wrong: drops, captures, promotions, either king
//! moving (including across the mirror line), a piece leaving a slider's line, null moves
//! (the side changes, the board does not), siblings derived from one parent, and undo.
//!
//! Gated on `ATTIC_THREAT32_MODEL` (the `EvalDir` holding `nn.bin`, or the file itself);
//! without it the test prints a notice and passes. `ATTIC_THREAT32_PLIES` (default 120)
//! is the number of plies per game. Run in release mode:
//!
//! ```text
//! ATTIC_THREAT32_MODEL=/path/to/eval-dir \
//!   cargo test --release -p attic-eval --no-default-features --features sfnn_halfkahm2_threat_1024_32_32_progress8 \
//!   --test threat32_incremental -- --nocapture
//! ```
//!
//! While the accumulator carries nothing (`threat32/api.rs`), every comparison is trivially
//! true, so with the model set the test fails if the accumulator is zero-sized.

#![cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]

use std::path::PathBuf;

use attic_eval::{
    Accumulator, FinnyCache, MoveDelta, NnueNetwork, evaluate, evaluate_with, load_network,
};
use attic_state::{
    Color, Move, Piece, PieceKind, Position, Square, Undo, format_sfen, format_usi_move, parse_sfen,
};

/// Start positions: the initial one, then ones with open lines, pieces in hand, promotion
/// zones in play, exposed kings and a bare-kings endgame.
const STARTS: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "4k4/9/4r4/9/9/9/4K3B/9/9 b RG2gs2n3p 1",
    "k8/1P7/G8/1N2P4/9/9/9/9/8K b 2PG2pg 1",
    "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    "4k4/3P3+PL/2N2PR2/1L2BNS2/4N4/9/9/9/4K4 b - 1",
    "9/4k4/9/9/9/9/9/4K4/9 b 9P9p 1",
    "ln1g1g1nl/1ks2r3/1pppp1bpp/p3spp2/9/P1P1P1P1P/1PBPSP3/2K1G2R1/LNSG3NL b Pp 1",
    "3gk4/9/4p4/9/4r4/9/4P4/9/4K1B2 w RBG2S2N2L7Pgsnlp 1",
    "l2g1g1nl/2sk1s3/p1npppbpp/6p2/1r7/2P1P3P/PPS2PPP1/2GK1SR2/LN3G1NL w BPnp 1",
    "9/9/4k4/9/9/9/4K4/9/9 b RBGS 1",
];

fn model_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("ATTIC_THREAT32_MODEL")?);
    Some(if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    })
}

/// A small deterministic xorshift64*.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11
    }

    fn pick(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[derive(Default, Debug)]
struct Coverage {
    plies: usize,
    drops: usize,
    captures: usize,
    promotions: usize,
    king_moves: usize,
    mirror_crossings: [usize; 2],
    discoveries: usize,
    siblings: usize,
    nulls: usize,
    after_null: usize,
    undos: usize,
    checks: usize,
}

/// Whether a king of `color` on `file` (0 = file 1) sits in the half the mirroring reads
/// flipped: files 6 to 9 for Black (`file >= 5`), files 1 to 4 for White (`file < 4`).
fn in_mirror_half(color: Color, file: u8) -> bool {
    match color {
        Color::Black => file >= 5,
        Color::White => file < 4,
    }
}

fn is_slider(p: Piece) -> bool {
    matches!(
        (p.kind, p.promoted),
        (PieceKind::Lance, false) | (PieceKind::Bishop, _) | (PieceKind::Rook, _)
    )
}

/// Whether `from` is the first piece met from some slider along one of its lines, so that
/// a piece leaving it opens that line (a candidate, not a proof of a new attack).
fn opens_a_line(pos: &Position, from: Square) -> bool {
    const DIRS: [(i8, i8); 8] = [
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ];
    let (f0, r0) = (from.file() as i8, from.rank() as i8);
    DIRS.iter().any(|&(df, dr)| {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..9).contains(&f) && (0..9).contains(&r) {
            let sq = Square::new(f as u8, r as u8).expect("on the board");
            if let Some(p) = pos.board().get(sq) {
                return is_slider(p);
            }
            f += df;
            r += dr;
        }
        false
    })
}

/// One position of a game: the full state beside the accumulator derived to reach it.
struct Frame {
    mv: Move,
    undo: Undo,
    acc: Accumulator,
}

/// The three independent full evaluations `acc` is held to; returns the reference.
fn check(net: &NnueNetwork, acc: &Accumulator, pos: &Position, ctx: &str) -> i32 {
    let full = evaluate(net, pos);
    let got = evaluate_with(net, acc, pos);
    assert_eq!(
        got, full,
        "{ctx}: derived accumulator, not the full evaluation"
    );
    let mut fresh = Accumulator::new();
    fresh.refresh(net, pos);
    assert_eq!(
        evaluate_with(net, &fresh, pos),
        full,
        "{ctx}: refreshed accumulator, not the full evaluation"
    );
    let sfen = format_sfen(pos);
    let rebuilt = parse_sfen(&sfen).unwrap_or_else(|e| panic!("{ctx}: own SFEN {sfen}: {e:?}"));
    assert_eq!(
        evaluate(net, &rebuilt),
        full,
        "{ctx}: the position rebuilt from `{sfen}` evaluates differently"
    );
    full
}

struct Run<'a> {
    net: &'a NnueNetwork,
    cache: FinnyCache,
    cov: Coverage,
}

impl Run<'_> {
    /// Plays `mv` from `pos` with the accumulator derived from `parent`, checks it, and
    /// returns the child; `pos` is left after the move.
    fn step(&mut self, pos: &mut Position, parent: &Accumulator, mv: Move, ctx: &str) -> Frame {
        let ctx = format!("{ctx} `{}`", format_usi_move(mv));
        let moved = (!mv.is_drop()).then(|| pos.board().get(mv.from_sq()));
        let captured = pos.board().get(mv.to_sq()).is_some();
        let from = (!mv.is_drop()).then(|| mv.from_sq());
        let discovery = from.is_some_and(|f| opens_a_line(pos, f));
        let mover = pos.side_to_move();
        let king_half_before = pos
            .king_square(mover)
            .map(|s| in_mirror_half(mover, s.file()));
        let king_move = moved.flatten().is_some_and(|p| p.kind == PieceKind::King);

        let delta = MoveDelta::from_move(pos, mv);
        let undo = pos.do_move(mv);
        let mut acc = Accumulator::new();
        Accumulator::derive_into_cached(parent, &mut acc, self.net, pos, &delta, &mut self.cache);
        check(self.net, &acc, pos, &ctx);

        let c = &mut self.cov;
        c.plies += 1;
        c.drops += usize::from(mv.is_drop());
        c.captures += usize::from(captured);
        c.promotions += usize::from(mv.is_promote());
        c.king_moves += usize::from(king_move);
        c.discoveries += usize::from(discovery && !king_move);
        c.checks += usize::from(pos.in_check());
        if king_move && king_half_before != Some(in_mirror_half(mover, mv.to_sq().file())) {
            c.mirror_crossings[mover.index()] += 1;
        }
        Frame { mv, undo, acc }
    }

    /// The move to play: half the time one of a rarer kind when the position has any.
    fn choose(&self, pos: &Position, legal: &[Move], rng: &mut Rng) -> Move {
        if rng.pick(2) == 0 {
            let rare: Vec<Move> = legal
                .iter()
                .copied()
                .filter(|m| {
                    m.is_drop()
                        || m.is_promote()
                        || pos.board().get(m.to_sq()).is_some()
                        || (!m.is_drop()
                            && pos
                                .board()
                                .get(m.from_sq())
                                .is_some_and(|p| p.kind == PieceKind::King))
                })
                .collect();
            if !rare.is_empty() {
                return rare[rng.pick(rare.len())];
            }
        }
        legal[rng.pick(legal.len())]
    }

    /// Plays up to `siblings` other legal moves from `pos`, each derived from `acc`
    /// alone, and checks that the parent still describes `pos` after every undo.
    fn siblings(&mut self, pos: &mut Position, acc: &Accumulator, legal: &[Move], rng: &mut Rng) {
        for _ in 0..3.min(legal.len()) {
            let mv = legal[rng.pick(legal.len())];
            let frame = self.step(pos, acc, mv, "sibling");
            pos.undo_move(frame.mv, frame.undo);
            self.cov.siblings += 1;
            self.cov.undos += 1;
            check(self.net, acc, pos, "parent after a sibling's undo");
        }
    }

    /// Passes the turn when not in check, checks the unchanged accumulator against the
    /// flipped position, plays one legal move on from there, and takes both back.
    fn null_and_child(&mut self, pos: &mut Position, acc: &Accumulator, rng: &mut Rng) {
        if pos.in_check() {
            return;
        }
        pos.do_null_move();
        check(self.net, acc, pos, "after a null move");
        self.cov.nulls += 1;
        let mut legal = Vec::new();
        pos.generate_legal_all(&mut legal);
        if !legal.is_empty() {
            let mv = self.choose(pos, &legal, rng);
            let frame = self.step(pos, acc, mv, "after null");
            pos.undo_move(frame.mv, frame.undo);
            self.cov.after_null += 1;
            self.cov.undos += 1;
            check(self.net, acc, pos, "null position after its child's undo");
        }
        pos.undo_null_move();
        check(self.net, acc, pos, "after the null move's undo");
    }

    /// One game of `plies` plies from `start`, unwinding in random-depth bursts.
    fn game(&mut self, start: &str, seed: u64, plies: usize) {
        let mut pos = parse_sfen(start).expect("start SFEN parses");
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut root = Accumulator::new();
        root.refresh(self.net, &pos);
        check(self.net, &root, &pos, "root");
        let mut stack: Vec<Frame> = Vec::new();
        let mut legal = Vec::new();

        for ply in 0..plies {
            legal.clear();
            pos.generate_legal_all(&mut legal);
            if legal.is_empty() || stack.len() >= 60 {
                let depth = rng.pick(stack.len() + 1);
                self.unwind(&mut pos, &mut stack, &root, depth, start);
                continue;
            }
            let parent = stack.last().map_or(&root, |f| &f.acc);
            if ply % 3 == 1 {
                self.siblings(&mut pos, parent, &legal, &mut rng);
            }
            if ply % 5 == 2 {
                self.null_and_child(&mut pos, parent, &mut rng);
            }
            let mv = self.choose(&pos, &legal, &mut rng);
            let ctx = format!("`{start}` seed {seed} ply {ply}");
            let frame = self.step(&mut pos, parent, mv, &ctx);
            stack.push(frame);
            if ply % 17 == 16 {
                let n = 1 + rng.pick(6);
                self.unwind(&mut pos, &mut stack, &root, n, start);
            }
        }
        let all = stack.len();
        self.unwind(&mut pos, &mut stack, &root, all, start);
        assert_eq!(format_sfen(&pos), format_sfen(&parse_sfen(start).unwrap()));
    }

    /// Takes back up to `n` moves, checking the parent accumulator at each one.
    fn unwind(
        &mut self,
        pos: &mut Position,
        stack: &mut Vec<Frame>,
        root: &Accumulator,
        n: usize,
        start: &str,
    ) {
        for _ in 0..n.min(stack.len()) {
            let frame = stack.pop().expect("a frame to take back");
            pos.undo_move(frame.mv, frame.undo);
            self.cov.undos += 1;
            let parent = stack.last().map_or(root, |f| &f.acc);
            check(
                self.net,
                parent,
                pos,
                &format!("`{start}` after undoing `{}`", format_usi_move(frame.mv)),
            );
        }
    }
}

#[test]
fn derived_accumulators_evaluate_as_the_full_evaluation() {
    let Some(model) = model_path() else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipping the Threat32 incremental test");
        return;
    };
    let net = load_network(&model).expect("load the Threat32 model");
    let plies = std::env::var("ATTIC_THREAT32_PLIES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    let mut run = Run {
        net: &net,
        cache: FinnyCache::new(),
        cov: Coverage::default(),
    };
    for (i, start) in STARTS.iter().enumerate() {
        for seed in 1..=2u64 {
            run.game(start, (i as u64) << 8 | seed, plies);
        }
    }
    let c = &run.cov;
    eprintln!("Threat32 incremental coverage: {c:?}");
    assert_ne!(
        size_of::<Accumulator>(),
        0,
        "the Threat32 accumulator is still the zero-sized stub: parity proves nothing"
    );
    assert!(c.plies > 1000, "too few plies: {c:?}");
    assert!(
        c.drops > 50 && c.captures > 50 && c.promotions > 20,
        "{c:?}"
    );
    assert!(
        c.king_moves > 50 && c.discoveries > 50 && c.checks > 20,
        "{c:?}"
    );
    assert!(
        c.siblings > 100 && c.nulls > 20 && c.after_null > 10,
        "{c:?}"
    );
    for color in [Color::Black, Color::White] {
        assert!(
            c.mirror_crossings[color.index()] > 0,
            "no {color:?} king crossed the mirror line: {c:?}"
        );
    }
}
