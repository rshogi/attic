//! `info` line assertions for the `go` replies that never search.

/// YaneuraOu prints the mated root's score before resigning: one depth-0 line
/// with `pv resign`, right before the last `bestmove resign`. `time`, `nps` and
/// `hashfull` are machine-dependent and dropped.
pub fn assert_mated_root_info(out: &str) {
    let lines: Vec<&str> = out.lines().collect();
    let resign_at = lines
        .iter()
        .rposition(|l| *l == "bestmove resign")
        .expect("bestmove resign line");
    let normalised: Vec<String> = lines[resign_at - 1..=resign_at]
        .iter()
        .map(|l| drop_machine_fields(l))
        .collect();
    let seldepth = if cfg!(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8") {
        " seldepth 0"
    } else {
        ""
    };
    assert_eq!(
        normalised,
        [
            format!("info depth 0{seldepth} multipv 1 score mate -1 nodes 0 pv resign"),
            "bestmove resign".to_string(),
        ],
        "mated root must print its depth-0 mate line before resigning:\n{out}"
    );
}

/// 10.00beta prints one depth-0 `mate 1` line for a declaration win; 9.96
/// prints none.
pub fn assert_declaration_info(out: &str) {
    let mut info = out.lines().filter(|l| l.starts_with("info depth "));
    if cfg!(feature = "yo10") {
        assert!(
            info.next()
                .unwrap()
                .starts_with("info depth 0 multipv 1 score mate 1 nodes 0 "),
            "{out}"
        );
    }
    assert_eq!(info.next(), None, "{out}");
}

/// Drop the `time`, `nps` and `hashfull` fields of an `info` line.
fn drop_machine_fields(line: &str) -> String {
    let mut kept: Vec<&str> = Vec::new();
    let mut tokens = line.split_whitespace();
    while let Some(tok) = tokens.next() {
        if matches!(tok, "time" | "nps" | "hashfull") {
            tokens.next();
            continue;
        }
        kept.push(tok);
    }
    kept.join(" ")
}
