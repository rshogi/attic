//! Greedy 1-ply search with the real SFNN-1536 network.
//!
//! The network file is staged locally and never committed, so when it is absent
//! the test prints a notice and passes and the default `cargo test` run stays
//! green everywhere.

use std::path::PathBuf;

use attic_eval::{NnueNetwork, evaluate};
use attic_search::{NullInfoSink, Search, SearchLimits};
use attic_state::{Move, Position, parse_sfen};

fn nn_bin_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../eval/nn.bin")
}

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

fn legal_moves(p: &Position) -> Vec<Move> {
    let mut moves = Vec::new();
    p.generate_legal_all(&mut moves);
    moves
}

/// Independent full-refresh argmax, sharing no code with `Search::go`'s
/// incremental accumulator path.
fn full_refresh_argmax(net: &NnueNetwork, p: &Position) -> Option<Move> {
    let mut work = p.clone();
    let mut best: Option<Move> = None;
    let mut best_score = i32::MIN;
    for mv in legal_moves(p) {
        let undo = work.do_move(mv);
        let score = -evaluate(net, &work);
        work.undo_move(mv, undo);
        if score > best_score {
            best_score = score;
            best = Some(mv);
        }
    }
    best
}

#[test]
#[cfg_attr(miri, ignore)]
fn startpos_choice_is_legal_deterministic_and_matches_full_refresh() {
    let path = nn_bin_path();
    if !path.exists() {
        eprintln!(
            "skipping startpos_choice_is_legal_deterministic_and_matches_full_refresh: {} is not present (obtained out-of-band)",
            path.display()
        );
        return;
    }

    let search = Search::from_network_file(&path).expect("real nn.bin should load and validate");
    let p = parse_sfen(STARTPOS).expect("valid startpos SFEN");

    let a = search.go(&p, &SearchLimits::default(), &mut NullInfoSink);
    let chosen = a.best_move.expect("startpos has legal moves");

    assert!(
        legal_moves(&p).contains(&chosen),
        "chosen move is not a startpos legal move"
    );

    let b = search.go(&p, &SearchLimits::default(), &mut NullInfoSink);
    assert_eq!(a.best_move, b.best_move);
    assert_eq!(a.score_cp, b.score_cp);
    assert_eq!(a.nodes, b.nodes);

    assert_eq!(
        a.best_move,
        full_refresh_argmax(search.network(), &p),
        "greedy choice diverged from the full-refresh argmax"
    );
}

#[cfg(feature = "sfnn_ka2")]
#[test]
fn network_constructor_loads_tuyoura_progress() {
    let Some(dir) = std::env::var_os("ATTIC_TUYOURA_EVAL") else {
        eprintln!("set ATTIC_TUYOURA_EVAL to the distributed evaluation directory");
        return;
    };
    Search::from_network_file(&PathBuf::from(dir).join("nn.bin")).unwrap();
    assert!(attic_eval::progress::parameters().is_some());
}

/// Which layer stack a NAGISA network really evaluates with, from files in the published
/// layout loaded the way the engine loads them.
#[cfg(all(
    feature = "embedded",
    any(
        feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
        feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
        feature = "sfnn_halfkahm2_2304_15_64_progress8ek"
    )
))]
mod nagisa_stack_selection {
    use std::path::Path;

    use attic_eval::{HIDDEN_SIZE, NUM_FEATURES, evaluate, fv_scale};
    use attic_search::Search;
    use attic_state::parse_sfen;

    const EK: bool = cfg!(not(feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs"));

    /// Black's king on the fifth rank or above and White's on the fifth or below.
    const MUTUAL_ENTERING_KING: [&str; 3] = [
        "4K4/9/9/9/9/9/9/9/4k4 b - 1",
        "4K4/9/9/9/9/9/9/9/4k4 w - 1",
        "9/9/9/9/3K1k3/9/9/9/9 b - 1",
    ];
    /// Neither king, or only one of them, past the middle.
    const ORDINARY: [&str; 4] = [
        super::STARTPOS,
        "4k4/9/9/9/9/9/9/9/4K4 w - 1",
        "4k4/4K4/9/9/9/9/9/9/9 b - 1",
        "9/9/9/9/9/9/9/4k4/4K4 b - 1",
    ];

    /// The score of a position that reads `stack` in the file [`network_bytes`] makes.
    fn score_of(stack: usize) -> i32 {
        100 * (stack as i32 + 1)
    }

    /// A file of `stacks` layer stacks whose header declares as many. Everything is zero but
    /// each stack's output bias, so that a score names the stack it came from.
    fn network_bytes(stacks: usize) -> Vec<u8> {
        let arch =
            format!("Features=HalfKA_hm2(Friend)[73305->{HIDDEN_SIZE}x2]{{LayerStack={stacks}}}");
        let mut out = Vec::new();
        out.extend_from_slice(&0x7AF3_2F16u32.to_le_bytes());
        out.extend_from_slice(&0x3C20_3B32u32.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u32).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        out.extend_from_slice(&0x5F13_4AB8u32.to_le_bytes());
        for count in [HIDDEN_SIZE, HIDDEN_SIZE * NUM_FEATURES] {
            out.extend_from_slice(b"COMPRESSED_LEB128");
            out.extend_from_slice(&(count as u32).to_le_bytes());
            out.resize(out.len() + count, 0);
        }
        for stack in 0..stacks {
            out.extend_from_slice(&0x6333_718Au32.to_le_bytes());
            let hidden = 16 * 4 + 16 * HIDDEN_SIZE + 64 * 4 + 64 * 32;
            out.resize(out.len() + hidden, 0);
            out.extend_from_slice(&(score_of(stack) * fv_scale()).to_le_bytes());
            out.resize(out.len() + 64, 0);
        }
        out
    }

    fn load(dir: &Path, bytes: &[u8]) -> Result<Search, attic_eval::NnueError> {
        let path = dir.join("nn.bin");
        std::fs::write(&path, bytes).unwrap();
        let (search, warnings) = Search::from_network_file_with_warnings(&path)?;
        assert!(warnings.is_empty(), "{warnings:?}");
        Ok(search)
    }

    fn assert_stack(search: &Search, sfens: &[&str], stack: usize) {
        for sfen in sfens {
            let score = evaluate(search.network(), &parse_sfen(sfen).unwrap());
            assert_eq!(score, score_of(stack), "{sfen}");
        }
    }

    /// One test, because the coefficient table is installed once per process.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn mutual_entering_kings_read_the_ninth_stack_only_under_progress8ek() {
        let dir = std::env::temp_dir().join(format!("attic-nagisa-stacks-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // All-zero coefficients: progress is 128 of 256 everywhere, which is bucket 4.
        std::fs::write(dir.join("progress.bin"), vec![0u8; 81 * 1548 * 8]).unwrap();

        // As published: nine stacks. V4 sends mutual entering kings to the last, V3 never.
        let nine = network_bytes(9);
        let search = load(&dir, &nine).expect("the published nine-stack layout loads");
        let kept = if EK || cfg!(not(feature = "yo10")) {
            9
        } else {
            8
        };
        assert_eq!(search.network().stacks.len(), kept);
        assert_stack(&search, &ORDINARY, 4);
        assert_stack(&search, &MUTUAL_ENTERING_KING, if EK { 8 } else { 4 });
        assert_stack(
            &search.replicate(),
            &MUTUAL_ENTERING_KING,
            if EK { 8 } else { 4 },
        );
        drop(search);

        // Converted for 10.00beta: eight stacks, and progress alone picks. V3 under 9.96 has no
        // use for such a file and refuses it.
        let eight = load(&dir, &network_bytes(8));
        if EK || cfg!(feature = "yo10") {
            let search = eight.expect("an eight-stack file loads");
            assert_eq!(search.network().stacks.len(), 8);
            assert_stack(&search, &ORDINARY, 4);
            assert_stack(&search, &MUTUAL_ENTERING_KING, 4);
        } else {
            assert!(eight.is_err(), "9.96 kpabs reads exactly nine stacks");
        }

        // Cut mid-stack, with a trailing byte, and one stack too many.
        assert!(load(&dir, &nine[..nine.len() - 1]).is_err());
        assert!(load(&dir, &[&nine[..], &[0]].concat()).is_err());
        assert!(load(&dir, &network_bytes(10)).is_err());

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
