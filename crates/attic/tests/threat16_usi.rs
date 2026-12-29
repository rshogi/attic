//! End-to-end USI verification for the merged-threat 1024x16x64 (11-bucket) shape.
//!
//! Gated on `ATTIC_THREAT16_EVAL_DIR` (the `EvalDir` holding `nn.bin` and `progress.bin`);
//! without it the test prints a notice and passes.

#![cfg(feature = "sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3")]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use attic_state::{Position, parse_usi_move};

fn session(eval_dir: &Path, fv_scale: i32) -> (String, String, i32) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_attic"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().expect("stdin piped");
    let mut lines = BufReader::new(child.stdout.take().expect("stdout piped"))
        .lines()
        .map(|l| l.expect("read engine stdout"));

    writeln!(stdin, "usi").expect("write usi");
    let mut default_fv_scale = None;
    for line in &mut lines {
        if line.starts_with("option name FV_SCALE ")
            && let Some(rest) = line.split("default ").nth(1)
        {
            default_fv_scale = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
        if line == "usiok" {
            break;
        }
    }

    write!(
        stdin,
        "setoption name EvalDir value {}\nsetoption name Threads value 1\n\
         setoption name USI_Hash value 16\nsetoption name FV_SCALE value {}\n\
         setoption name USI_OwnBook value false\nisready\n",
        eval_dir.display(),
        fv_scale
    )
    .expect("write options");
    let ack = lines
        .find(|l| l == "readyok" || l.starts_with("info string eval load failed"))
        .expect("a reply to isready");
    assert_eq!(ack, "readyok");

    writeln!(stdin, "position startpos\ngo depth 8").expect("write go");
    let mut nodes = None;
    let best = loop {
        let line = lines.next().expect("bestmove before EOF");
        if line.starts_with("bestmove ") {
            break line;
        }
        let mut words = line.split_whitespace();
        if words.any(|w| w == "nodes") {
            nodes = words.next().map(str::to_string);
        }
    };
    writeln!(stdin, "quit").expect("write quit");
    assert!(child.wait().expect("wait for engine").success());
    (
        nodes.expect("an info line with nodes"),
        best,
        default_fv_scale.expect("FV_SCALE default advertised"),
    )
}

#[test]
#[cfg_attr(miri, ignore)]
fn usi_loads_and_searches_deterministically() {
    let Some(dir) = std::env::var_os("ATTIC_THREAT16_EVAL_DIR").map(PathBuf::from) else {
        eprintln!("ATTIC_THREAT16_EVAL_DIR is not set; skipping the threat16 USI test");
        return;
    };
    let first = session(&dir, 28);
    assert_eq!(first.2, 28, "FV_SCALE default must be 28");

    let mv = first.1.split_whitespace().nth(1).expect("a move");
    let pos = Position::startpos();
    let mv = parse_usi_move(mv, &pos).expect("a well-formed bestmove");
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    assert!(legal.contains(&mv), "{first:?}");

    assert_eq!(first, session(&dir, 28));
}
