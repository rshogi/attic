//! A-only evaluation benchmark: scalar full refresh, optimized full refresh and optimized
//! lazy incremental update, over identical positions in one binary.
//!
//! ```text
//! cargo run --release -p attic-eval --features aonly_1024_i8_progress8 \
//!   --example aonly_bench -- --model /path/to/nn.bin [--rounds 15] [--plies 48] [--seed 1]
//! ```
//!
//! The positions are the bundled oracle's (or `--positions FILE`, one SFEN per line, any
//! further tab-separated columns ignored) and the seeded random lines played from them.
//! Every mode must produce the same scores, or the run fails. Times include `do_move` and
//! `undo_move`; the `moves only` row shows that share.

#[cfg(feature = "aonly")]
fn main() {
    bench::run();
}

#[cfg(not(feature = "aonly"))]
fn main() {
    eprintln!("aonly_bench needs --features aonly_1024_i8_progress8");
    std::process::exit(2);
}

#[cfg(feature = "aonly")]
mod bench {
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::time::Instant;

    use attic_eval::{Accumulator, MoveDelta, NnueNetwork, evaluate, evaluate_with, load_network};
    use attic_state::{Move, Position, Undo, parse_sfen};

    const ORACLE: &str = include_str!("../tests/data/aonly_oracle.tsv");

    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        MovesOnly,
        ScalarRefresh,
        SimdRefresh,
        SimdLazy,
    }

    const MODES: [Mode; 4] = [
        Mode::MovesOnly,
        Mode::ScalarRefresh,
        Mode::SimdRefresh,
        Mode::SimdLazy,
    ];

    impl Mode {
        fn name(self) -> &'static str {
            match self {
                Mode::MovesOnly => "moves only",
                Mode::ScalarRefresh => "scalar, full refresh",
                Mode::SimdRefresh => "optimized, full refresh",
                Mode::SimdLazy => "optimized, lazy incremental",
            }
        }
    }

    struct Line {
        pos: Position,
        moves: Vec<Move>,
        /// Per ply, the children evaluated as leaves before the line advances.
        leaves: Vec<Vec<Move>>,
    }

    #[derive(Clone, Copy)]
    enum Workload {
        /// Evaluate every `n`th ply of each line.
        Line(usize),
        /// At every ply, evaluate several children and take each back.
        Leaves,
    }

    /// Accumulators and undo tokens, allocated once for all runs.
    struct Stack {
        accs: Vec<Accumulator>,
        deltas: Vec<MoveDelta>,
        undos: Vec<Undo>,
    }

    #[derive(Default, Clone, Copy, PartialEq)]
    struct Tally {
        evals: u64,
        checksum: u64,
    }

    impl Tally {
        fn add(&mut self, score: i32) {
            self.evals += 1;
            self.checksum = self.checksum.wrapping_mul(0x0100_0000_01B3) ^ score as u64;
        }
    }

    struct Ctx<'a> {
        net: &'a NnueNetwork,
        mode: Mode,
        stack: &'a mut Stack,
        tally: Tally,
    }

    impl Ctx<'_> {
        fn make(&mut self, pos: &mut Position, mv: Move, depth: usize) {
            if self.mode == Mode::SimdLazy {
                self.stack.deltas[depth] = MoveDelta::from_move(pos, mv);
                self.stack.undos.push(pos.do_move(mv));
                Accumulator::push_lazy(&mut self.stack.accs[depth], pos);
            } else {
                self.stack.undos.push(pos.do_move(mv));
            }
        }

        fn unmake(&mut self, pos: &mut Position, mv: Move) {
            let undo = self.stack.undos.pop().expect("a move to take back");
            pos.undo_move(mv, undo);
        }

        fn eval(&mut self, pos: &Position, depth: usize) {
            let score = match self.mode {
                Mode::MovesOnly => 0,
                Mode::ScalarRefresh => self.net.evaluate_scalar_for_bench(black_box(pos)),
                Mode::SimdRefresh => evaluate(self.net, black_box(pos)),
                Mode::SimdLazy => {
                    let Stack { accs, deltas, .. } = &mut *self.stack;
                    Accumulator::materialize(&mut accs[..=depth], &deltas[..=depth], self.net, pos);
                    evaluate_with(self.net, &accs[depth], black_box(pos))
                }
            };
            self.tally.add(score);
        }

        fn replay(&mut self, line: &mut Line, workload: Workload) {
            if self.mode == Mode::SimdLazy {
                self.stack.accs[0].refresh(self.net, &line.pos);
            }
            for (i, &mv) in line.moves.iter().enumerate() {
                let depth = i + 1;
                if let Workload::Leaves = workload {
                    for &leaf in &line.leaves[i] {
                        self.make(&mut line.pos, leaf, depth);
                        self.eval(&line.pos, depth);
                        self.unmake(&mut line.pos, leaf);
                    }
                }
                self.make(&mut line.pos, mv, depth);
                if let Workload::Line(every) = workload
                    && depth % every == 0
                {
                    self.eval(&line.pos, depth);
                }
            }
            for &mv in line.moves.iter().rev() {
                self.unmake(&mut line.pos, mv);
            }
        }
    }

    struct Options {
        model: PathBuf,
        positions: Option<PathBuf>,
        rounds: usize,
        plies: usize,
        seed: u64,
    }

    fn usage() -> ! {
        eprintln!(
            "usage: aonly_bench [--model FILE|EVALDIR] [--positions FILE] \
             [--rounds N] [--plies N] [--seed N]   (--model defaults to ATTIC_AONLY_MODEL)"
        );
        std::process::exit(2);
    }

    fn options() -> Options {
        let mut model = std::env::var_os("ATTIC_AONLY_MODEL").map(PathBuf::from);
        let (mut positions, mut rounds, mut plies, mut seed) = (None, 15, 48, 1);
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().unwrap_or_else(|| usage());
            let number = || value.parse::<u64>().unwrap_or_else(|_| usage());
            match flag.as_str() {
                "--model" => model = Some(PathBuf::from(&value)),
                "--positions" => positions = Some(PathBuf::from(&value)),
                "--rounds" => rounds = number().max(1) as usize,
                "--plies" => plies = number().max(1) as usize,
                "--seed" => seed = number(),
                _ => usage(),
            }
        }
        let model = model.unwrap_or_else(|| usage());
        let model = if model.is_dir() {
            model.join("nn.bin")
        } else {
            model
        };
        Options {
            model,
            positions,
            rounds,
            plies,
            seed,
        }
    }

    fn lines(starts: &[Position], plies: usize, seed: u64) -> Vec<Line> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut pick = move |n: usize| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) % n as u64) as usize
        };
        starts
            .iter()
            .map(|start| {
                let mut pos = start.clone();
                let (mut moves, mut leaves) = (Vec::new(), Vec::new());
                let mut legal = Vec::new();
                while moves.len() < plies {
                    legal.clear();
                    pos.generate_legal_all(&mut legal);
                    if legal.is_empty() {
                        break;
                    }
                    leaves.push((0..8).map(|_| legal[pick(legal.len())]).collect());
                    let mv = legal[pick(legal.len())];
                    moves.push(mv);
                    pos.do_move(mv);
                }
                Line {
                    pos: start.clone(),
                    moves,
                    leaves,
                }
            })
            .collect()
    }

    /// Run `pass` in every mode `rounds` times, rotating the order, and print ns per
    /// evaluation. One extra first round warms up and is discarded.
    fn measure(title: &str, rounds: usize, modes: &[Mode], mut pass: impl FnMut(Mode) -> Tally) {
        let mut times = vec![Vec::with_capacity(rounds); modes.len()];
        let mut tallies = vec![Tally::default(); modes.len()];
        for round in 0..=rounds {
            for k in 0..modes.len() {
                let m = (round + k) % modes.len();
                let start = Instant::now();
                let tally = pass(modes[m]);
                let elapsed = start.elapsed().as_nanos() as f64;
                tallies[m] = black_box(tally);
                if round > 0 {
                    times[m].push(elapsed);
                }
            }
        }
        let scalar = modes
            .iter()
            .position(|&m| m == Mode::ScalarRefresh)
            .expect("the scalar reference mode");
        let reference = tallies[scalar];
        for (mode, tally) in modes.iter().zip(&tallies) {
            assert_eq!(tally.evals, reference.evals, "{title}: {}", mode.name());
            assert!(
                *mode == Mode::MovesOnly || tally.checksum == reference.checksum,
                "{title}: {} disagrees with the scalar scores",
                mode.name()
            );
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        let evals = reference.evals.max(1) as f64;
        let base = times[scalar][rounds / 2];
        println!(
            "\n{title}: {} evaluations, checksum {:016x}",
            reference.evals, reference.checksum
        );
        println!(
            "  {:<28} {:>10} {:>10} {:>10} {:>9}",
            "mode", "median ns", "min ns", "max ns", "speedup"
        );
        for (mode, t) in modes.iter().zip(&times) {
            let median = t[rounds / 2];
            let speedup = if *mode == Mode::MovesOnly {
                "-".to_string()
            } else {
                format!("{:.2}x", base / median)
            };
            println!(
                "  {:<28} {:>10.1} {:>10.1} {:>10.1} {speedup:>9}",
                mode.name(),
                median / evals,
                t[0] / evals,
                t[rounds - 1] / evals
            );
        }
    }

    pub fn run() {
        let options = options();
        let net = load_network(&options.model).unwrap_or_else(|e| {
            eprintln!("{}: {e}", options.model.display());
            std::process::exit(1);
        });
        let text = match &options.positions {
            Some(path) => std::fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("{}: {e}", path.display());
                std::process::exit(1);
            }),
            None => ORACLE.to_string(),
        };
        let starts: Vec<Position> = text
            .lines()
            .filter_map(|l| l.split('\t').next())
            .map(|s| s.trim().trim_start_matches("sfen "))
            .filter(|s| !s.is_empty())
            .map(|s| parse_sfen(s).unwrap_or_else(|e| panic!("{s}: {e:?}")))
            .collect();
        assert!(!starts.is_empty(), "no positions");

        let digest: String = net.digest().iter().map(|b| format!("{b:02x}")).collect();
        println!("backend: {}", net.backend_name());
        println!("model digest: {digest}");
        println!(
            "positions: {}, plies per line: {}, rounds: {}, seed: {}",
            starts.len(),
            options.plies,
            options.rounds,
            options.seed
        );
        if cfg!(debug_assertions) {
            println!("WARNING: debug assertions are on; these times are not meaningful");
        }

        // The oracle positions themselves: no moves, so full refresh only.
        const PASSES: usize = 20;
        measure(
            "static positions",
            options.rounds,
            &[Mode::ScalarRefresh, Mode::SimdRefresh],
            |mode| {
                let mut tally = Tally::default();
                for _ in 0..PASSES {
                    for pos in &starts {
                        let pos = black_box(pos);
                        tally.add(match mode {
                            Mode::ScalarRefresh => net.evaluate_scalar_for_bench(pos),
                            _ => evaluate(&net, pos),
                        });
                    }
                }
                tally
            },
        );

        let mut lines = lines(&starts, options.plies, options.seed);
        let mut stack = Stack {
            accs: vec![Accumulator::new(); options.plies + 1],
            deltas: vec![MoveDelta::EMPTY; options.plies + 1],
            undos: Vec::with_capacity(options.plies + 1),
        };
        for (title, workload) in [
            ("lines, every ply evaluated", Workload::Line(1)),
            ("lines, every 4th ply evaluated", Workload::Line(4)),
            ("search-like, 8 leaves per ply", Workload::Leaves),
        ] {
            measure(title, options.rounds, &MODES, |mode| {
                let mut ctx = Ctx {
                    net: &net,
                    mode,
                    stack: &mut stack,
                    tally: Tally::default(),
                };
                for line in &mut lines {
                    ctx.replay(line, workload);
                }
                ctx.tally
            });
        }
    }
}
