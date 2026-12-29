//! The A-only shape over USI: the built binary loads `<EvalDir>/nn.bin`, searches, and
//! searches the same tree again in a second process.
//!
//! Gated on `ATTIC_AONLY_MODEL` (the `EvalDir` holding `nn.bin`, or the file itself);
//! without it the test prints a notice and passes.

#![cfg(feature = "aonly_1024_i8_progress8")]

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use attic_state::{Position, parse_usi_move};

/// `go depth 8` from the start position in a fresh process: the node count of the last
/// `info` line, and the `bestmove` line.
fn session(eval_dir: &Path) -> (String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_attic"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn engine");
    let mut stdin = child.stdin.take().expect("stdin piped");
    let mut lines = BufReader::new(child.stdout.take().expect("stdout piped"))
        .lines()
        .map(|l| l.expect("read engine stdout"));
    write!(
        stdin,
        "usi\nsetoption name EvalDir value {}\nsetoption name Threads value 1\n\
         setoption name USI_OwnBook value false\nisready\n",
        eval_dir.display()
    )
    .expect("write stdin");
    let ack = lines
        .find(|l| l == "readyok" || l.starts_with("info string eval load failed"))
        .expect("a reply to isready");
    assert_eq!(ack, "readyok");

    writeln!(stdin, "position startpos\ngo depth 8").expect("write stdin");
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
    writeln!(stdin, "quit").expect("write stdin");
    assert!(child.wait().expect("wait for engine").success());
    (nodes.expect("an info line with nodes"), best)
}

#[test]
#[cfg_attr(miri, ignore)]
fn searches_the_same_tree_in_every_session() {
    let Some(model) = std::env::var_os("ATTIC_AONLY_MODEL").map(PathBuf::from) else {
        eprintln!("ATTIC_AONLY_MODEL is not set; skipping the A-only USI test");
        return;
    };
    // `EvalDir` names a directory, and the engine reads `nn.bin` in it.
    let dir = if model.is_dir() {
        model
    } else {
        assert_eq!(model.file_name().and_then(|n| n.to_str()), Some("nn.bin"));
        model.parent().expect("the model's directory").to_path_buf()
    };

    let first = session(&dir);
    let mv = first.1.split_whitespace().nth(1).expect("a move");
    let pos = Position::startpos();
    let mv = parse_usi_move(mv, &pos).expect("a well-formed bestmove");
    let mut legal = Vec::new();
    pos.generate_legal_all(&mut legal);
    assert!(legal.contains(&mv), "{first:?}");
    assert_eq!(first, session(&dir));
}
