//! Teacher-data generation, driving the search in-process.
//!
//! The pipeline this replaces ran one `YaneuraOu` per game over USI, driven
//! from Python. That cost a copy of the 180MB network per game, paid USI text
//! encoding at every node, and funnelled every engine's `info` output through
//! one GIL. Holding the network once per NUMA node and playing many games on
//! native threads removes all three.
//!
//! What one position contributes to the corpus is unchanged: the MultiPV
//! candidates and their scores (the material for a policy distribution), the
//! root score (for the value target), and the move actually played.
//!
//! `attic-gensfen --help` prints the option table and `--version` the commit
//! the binary was built from. Both are on stdout and exit 0.
//!
//! The whole program is [`run`], so another binary can host it as a
//! subcommand; `src/main.rs` is only the `attic-gensfen` wrapper around it.

mod game;
mod governor;
mod options;
mod recover;
mod seen;
mod tree;
mod worker;

use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use attic_numa::{NumaAutoPolicy, NumaConfig};
use attic_search::Search;
use attic_storage::TranspositionTable;

use options::Options;
use seen::Seen;
use tree::Frontier;

/// Generate teacher data from the command line `args`, which excludes the
/// program name (`std::env::args().skip(1)` for a standalone binary).
///
/// Returns the process exit code instead of exiting, so a host binary decides
/// what to do with it: 0 on completion and for `--help` / `--version`, 2 for a
/// command line that does not parse, 1 for a network or recovery source that
/// cannot be read.
pub fn run(args: impl Iterator<Item = String>) -> ExitCode {
    let options = match options::parse(args) {
        Ok(options::Invocation::Run(options)) => *options,
        Ok(options::Invocation::Help) => {
            println!("{}\n\n{}", Options::USAGE, Options::HELP);
            return ExitCode::SUCCESS;
        }
        Ok(options::Invocation::Version) => {
            println!("{}", options::version_line());
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("{message}");
            eprintln!("{}", Options::USAGE);
            eprintln!("run with --help for the full option list");
            return ExitCode::from(2);
        }
    };

    let network_path = options.eval_dir.join("nn.bin");
    let (base, warnings) = match Search::from_network_file_with_warnings(&network_path) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("failed to load {}: {err}", network_path.display());
            return ExitCode::from(1);
        }
    };
    for warning in &warnings {
        eprintln!("warning: {warning}");
    }
    // NAGISA V4's scores were produced at 28. The loader's default is the stock
    // 16 and its `eval_options.txt` carries no FV_SCALE, so the caller is what
    // sets it; leaving it at 16 inflates every score by 28/16.
    attic_search::set_fv_scale(options.fv_scale);

    // `SystemNuma` rather than the engine's bundled-L3 default: the weights are
    // replicated per logical node, and on an 8-domain EPYC the L3 bundling
    // would make far more nodes than there are copies worth holding.
    let numa = NumaConfig::from_system(&NumaAutoPolicy::SystemNuma, true);
    // Never more nodes than workers: `--threads 4` on an 8-node machine must
    // put four workers on four nodes, not one on each of eight. Rounding the
    // per-node count up and then running it on every node is what made
    // `--threads 1` spawn eight.
    let nodes = numa.num_numa_nodes().max(1).min(options.threads.max(1));
    let per_node = options.threads / nodes;
    // The remainder rides on the low-numbered nodes rather than being dropped,
    // so the worker total is exactly what was asked for.
    let extra = options.threads % nodes;

    // Two lines, because a log is the only record of what a corpus was made
    // with: the files carry no settings, and the ones that change what gets
    // written — the random plies above all — are invisible in the output until
    // someone goes looking for them a week later.
    eprintln!(
        "gensfen: {} numa_nodes={nodes} threads={} depth={} nodes_limit={} multipv={} \
         fv_scale={} hash_mb={} seed={}",
        options::version_line(),
        options.threads,
        options.depth,
        options.nodes,
        options.multipv,
        options.fv_scale,
        options.hash_mb,
        options.seed,
    );
    eprintln!(
        "gensfen: format={} max_ply={} entering_king={} resign_cp={} resign_count={} \
         quick_draw={} eval_limit={} random_moves={}@{}..{} games={} positions={} \
         dedup_mb={} dedup_max_ply={} move_margin={} book_ply={} book_width={} book_band={}",
        options.format.name(),
        options.max_ply,
        options::entering_king_name(options.entering_king),
        match options.repetition_rule {
            attic_state::RepetitionRule::QuickDraw => "on",
            attic_state::RepetitionRule::Precomputed => "off",
            attic_state::RepetitionRule::PrecomputedAcrossRoot => "off-across-root",
        },
        options.resign_cp,
        options.resign_count,
        options.eval_limit,
        options.random_move_count,
        options.random_move_minply,
        options.random_move_maxply,
        options.games,
        options.positions,
        options.dedup_mb,
        options.dedup_max_ply,
        options.move_margin,
        options.book_ply,
        options.book_width,
        options.book_band,
    );

    // `--threads` is the ceiling; the governor decides how much of it to use.
    let governor = governor::Governor::spawn(
        options.threads,
        options.headroom,
        std::time::Duration::from_secs(options.governor_secs),
    );

    // Recovery reads the corpus back at the same record width it was written
    // with, which `--format` and `--multipv` are what state — the files carry
    // neither.
    let source = match &options.recover_from {
        None => None,
        Some(dir) => {
            let stride = match options.format {
                options::Format::Psv => 0,
                _ => options.multipv,
            };
            match recover::Source::new(dir, stride) {
                Ok(source) => {
                    eprintln!(
                        "gensfen: recovering {} shards from {}",
                        source.len(),
                        dir.display()
                    );
                    Some(source)
                }
                Err(err) => {
                    eprintln!("{err}");
                    return ExitCode::from(1);
                }
            }
        }
    };
    let source = source.as_ref();

    // The tree's frontier is fleet-wide: one per process, lent to every worker
    // on every NUMA node. A frontier per node would have the nodes expanding
    // the same boards, which is the duplication the tree exists to remove.
    let frontier = (options.book_ply > 0).then(|| {
        let roots = match options.start_sfens.is_empty() {
            true => vec![attic_state::format_sfen(&attic_state::Position::startpos())],
            false => options.start_sfens.clone(),
        };
        eprintln!(
            "gensfen: expanding a book from {} root(s) to move {}",
            roots.len(),
            options.book_ply
        );
        Frontier::new(roots, &options)
    });
    let frontier = frontier.as_ref();

    let games_played = Arc::new(AtomicU64::new(0));
    let positions_written = Arc::new(AtomicU64::new(0));
    let repeats_skipped = Arc::new(AtomicU64::new(0));
    let numa = Arc::new(numa);

    std::thread::scope(|outer| {
        for node in 0..nodes {
            let numa = Arc::clone(&numa);
            let games_played = Arc::clone(&games_played);
            let positions_written = Arc::clone(&positions_written);
            let repeats_skipped = Arc::clone(&repeats_skipped);
            let base = &base;
            let options = &options;

            outer.spawn(move || {
                // Bind before replicating: the copy is allocated by this thread,
                // so binding first is what puts the weights in this node's
                // memory rather than wherever the allocator last touched.
                numa.bind_current_thread_to_numa_node(node);
                let local = base.replicate();

                let here = per_node + usize::from(node < extra);
                let base_slot = node * per_node + node.min(extra);

                // One table per NUMA node, shared by that node's workers, at
                // the same total size as a table each. Node-scoped rather than
                // fleet-wide for the same reason the weights are: a single
                // table would put seven nodes out of eight on the far side of
                // the fabric for every probe.
                //
                // Games here are independent, so cross-worker hits are mostly
                // confined to the shared opening plies — this is a measurement,
                // not an assumption that sharing wins.
                let mut tt = TranspositionTable::new();
                tt.resize(options.hash_mb * here.max(1));
                let tt = &tt;

                // Held per node for the same reason, but for the opposite
                // relationship between workers: the duplicates this catches are
                // *between* games, so a table private to one worker would miss
                // most of them. Sized per node rather than per worker. A tree
                // has no games to repeat, so it does not allocate one.
                let seen = match frontier {
                    Some(_) => None,
                    None => Seen::new(options.dedup_mb),
                };
                let seen = seen.as_ref();

                std::thread::scope(|inner| {
                    for slot in 0..here {
                        let numa = Arc::clone(&numa);
                        let games_played = Arc::clone(&games_played);
                        let positions_written = Arc::clone(&positions_written);
                        let repeats_skipped = Arc::clone(&repeats_skipped);
                        let local = &local;

                        inner.spawn(move || {
                            numa.bind_current_thread_to_numa_node(node);
                            let index = base_slot + slot;
                            let seed = options
                                .seed
                                .wrapping_mul(1_000_003)
                                .wrapping_add(index as u64);
                            match frontier {
                                Some(frontier) => tree::run(
                                    local.network(),
                                    tt,
                                    options,
                                    governor,
                                    frontier,
                                    index,
                                ),
                                None => worker::run(
                                    local.network(),
                                    tt,
                                    options,
                                    governor,
                                    seed,
                                    index,
                                    &games_played,
                                    &positions_written,
                                    &repeats_skipped,
                                    seen,
                                    source,
                                ),
                            }
                        });
                    }
                });
            });
        }
    });

    if let Some(frontier) = frontier {
        let (searched, dropped, refuted) = frontier.counts();
        eprintln!(
            "gensfen: finished, {searched} boards searched, \
             {refuted} refuted by their own search, {dropped} outside the band"
        );
        return ExitCode::SUCCESS;
    }

    eprintln!(
        "gensfen: finished, {} games / {} positions, {} repeats skipped",
        games_played.load(Ordering::Relaxed),
        positions_written.load(Ordering::Relaxed),
        repeats_skipped.load(Ordering::Relaxed)
    );
    ExitCode::SUCCESS
}
