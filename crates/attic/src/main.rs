#![cfg_attr(target_os = "emscripten", no_main)]

#[cfg(not(target_os = "emscripten"))]
use std::io::stdin;
use std::io::{BufReader, stdout};

#[cfg(target_os = "emscripten")]
mod wasm;
#[cfg(not(target_os = "emscripten"))]
use std::process::ExitCode;
use std::sync::{Arc, Mutex};

#[cfg(not(target_os = "emscripten"))]
use attic::perft;
use attic_protocol::UsiDriver;
#[cfg(not(target_os = "emscripten"))]
use attic_state::{Position, parse_sfen, parse_usi_move};

/// The engine binary allocates through mimalloc rather than the platform
/// allocator. No search result depends on it: node counts, bestmoves and the
/// handshake are byte-identical either way.
///
/// The `not(miri)` gate is required rather than defensive — mimalloc is C behind
/// FFI, which miri cannot execute — so under miri the binary falls back to the
/// default Rust allocator.
#[cfg(not(any(miri, target_os = "emscripten")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(not(target_os = "emscripten"))]
const USAGE: &str = "\
usage:
  engine                                              # run USI event loop on stdin/stdout
  engine perft startpos <depth>
  engine perft sfen <SFEN-LITERAL> <depth>
  engine perft sfen <SFEN-LITERAL> moves <m1> [<m2> ...] <depth>
";

#[cfg(not(target_os = "emscripten"))]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match dispatch(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprint!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(not(target_os = "emscripten"))]
fn dispatch(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return run_usi(stdin());
    }
    let mut it = args.iter().map(String::as_str);
    let cmd = it.next().ok_or("missing subcommand")?;
    match cmd {
        "perft" => perft_cmd(&it.collect::<Vec<_>>()),
        other => Err(format!("unknown subcommand `{other}`")),
    }
}

fn run_usi(reader: impl std::io::Read) -> Result<(), String> {
    // The writer is shared with the search workers, so use the owned Stdout.
    let writer = Arc::new(Mutex::new(stdout()));
    UsiDriver::new(BufReader::new(reader), writer)
        .run()
        .map_err(|e| format!("usi driver i/o error: {e}"))
}

// The proxy startup object invokes this on its application pthread.
#[cfg(target_os = "emscripten")]
#[unsafe(no_mangle)]
pub extern "C" fn attic_run() -> i32 {
    match run_usi(wasm::CommandReader::default()) {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

#[cfg(not(target_os = "emscripten"))]
fn perft_cmd(args: &[&str]) -> Result<(), String> {
    let (mut pos, depth) = match args {
        ["startpos", depth] => (Position::startpos(), parse_depth(depth)?),
        ["sfen", sfen, depth] => {
            let pos = parse_sfen(sfen).map_err(|e| format!("invalid sfen: {e:?}"))?;
            (pos, parse_depth(depth)?)
        }
        ["sfen", sfen, "moves", rest @ ..] => {
            let (depth_str, moves) = rest
                .split_last()
                .ok_or("perft sfen … moves expects at least one move and a depth")?;
            let depth = parse_depth(depth_str)?;
            let mut pos = parse_sfen(sfen).map_err(|e| format!("invalid sfen: {e:?}"))?;
            for m in moves {
                let parsed =
                    parse_usi_move(m, &pos).map_err(|e| format!("invalid usi move {m:?}: {e}"))?;
                pos.do_move(parsed);
            }
            (pos, depth)
        }
        _ => {
            return Err("perft expects `startpos <depth>`, `sfen <SFEN> <depth>`, or `sfen <SFEN> moves <m1> ... <depth>`".into());
        }
    };
    let nodes = perft::perft(&mut pos, depth);
    println!("{nodes}");
    Ok(())
}

#[cfg(not(target_os = "emscripten"))]
fn parse_depth(s: &str) -> Result<u32, String> {
    s.parse::<u32>()
        .map_err(|_| format!("depth must be a non-negative integer, got `{s}`"))
}
