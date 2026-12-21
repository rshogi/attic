//! Threat32's raw static evaluation against the reference engine's, exactly.
//!
//! Gated on two environment variables, because the model is ~370 MB and the oracle is
//! taken from a local reference build; neither is in the repository:
//!
//! * `ATTIC_THREAT32_MODEL` (required): the `EvalDir` holding `nn.bin`, or the
//!   `nn.bin` path itself. Any layout: the NNUE `nn.bin` with its four sidecars
//!   (`progress.bin`, `aux-bases.bin`, `aux-relations.bin`, `piece-attack-map.bin`), the
//!   single-file NNUE `nn.bin` (`;Tables=1`, the tables inside it), or the legacy
//!   NAGISA-NNBIN container. Without it the test prints a notice and passes.
//! * `ATTIC_THREAT32_EVAL` (optional): a JSONL oracle, one object a line with `sfen`
//!   (`<board> <side> <hand> <ply>`, optionally prefixed by `sfen `) and `native`, the
//!   reference's static evaluation from the side to move. Other fields (`index`,
//!   `port`, which may be `null`, `equal`) are ignored. Without it the 21,884 positions
//!   of `tests/fixtures/yaneuraou-parity/positions-ordered.tsv` are evaluated with no
//!   oracle, which checks only that every one evaluates.
//!
//! Run in release mode; a debug build is very slow on this model:
//!
//! ```text
//! ATTIC_THREAT32_MODEL=/path/to/eval-dir \
//! ATTIC_THREAT32_EVAL=/path/to/eval-21884.jsonl \
//!   cargo test --release -p attic-eval --no-default-features --features sfnn_halfkahm2_threat_1024_32_32_progress8 \
//!   --test threat32_parity -- --nocapture
//! ```

#![cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]

use std::path::{Path, PathBuf};

use attic_eval::threat32::layer_stack_index;
use attic_eval::{NnueNetwork, evaluate, load_network_with_warnings};
use attic_state::parse_sfen;

fn model_path() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("ATTIC_THREAT32_MODEL")?);
    Some(if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    })
}

/// `(label, sfen, expected)` for every line of the corpus.
fn corpus() -> (String, Vec<(String, String, Option<i32>)>) {
    match std::env::var_os("ATTIC_THREAT32_EVAL") {
        Some(path) => {
            let text = std::fs::read_to_string(&path).expect("read ATTIC_THREAT32_EVAL");
            let rows = text
                .lines()
                .filter(|l| !l.trim().is_empty())
                .enumerate()
                .map(|(n, line)| {
                    let v: serde_json::Value = serde_json::from_str(line)
                        .unwrap_or_else(|e| panic!("line {}: {e}", n + 1));
                    let label = v
                        .get("index")
                        .map_or_else(|| format!("line {}", n + 1), |i| format!("index {i}"));
                    let sfen = v["sfen"].as_str().expect("sfen is a string").to_owned();
                    let native = v["native"].as_i64().expect("native is an integer");
                    (
                        label,
                        sfen,
                        Some(i32::try_from(native).expect("native fits i32")),
                    )
                })
                .collect();
            (Path::new(&path).display().to_string(), rows)
        }
        None => {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/yaneuraou-parity/positions-ordered.tsv");
            let text = std::fs::read_to_string(&path).expect("read the in-repo corpus");
            let rows = text
                .lines()
                .filter_map(|l| l.split_once('\t'))
                .map(|(id, sfen)| (format!("id {id}"), sfen.to_owned(), None))
                .collect();
            (format!("{} (no oracle)", path.display()), rows)
        }
    }
}

fn strip(sfen: &str) -> &str {
    sfen.strip_prefix("sfen ").unwrap_or(sfen).trim()
}

#[test]
fn static_eval_matches_the_reference() {
    let Some(model) = model_path() else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipping Threat32 parity");
        return;
    };
    let (net, warnings): (NnueNetwork, _) =
        load_network_with_warnings(&model).expect("load the Threat32 model");
    for w in &warnings {
        eprintln!("warning: {w}");
    }
    let (source, rows) = corpus();

    let (mut accepted, mut rejected, mut compared, mut mismatched) = (0usize, 0usize, 0, 0);
    let mut buckets = [0usize; 9];
    let mut failures = Vec::new();
    for (label, sfen, expected) in &rows {
        let Ok(pos) = parse_sfen(strip(sfen)) else {
            rejected += 1;
            failures.push(format!("{label}: rejected sfen {sfen}"));
            continue;
        };
        accepted += 1;
        let got = evaluate(&net, &pos);
        buckets[layer_stack_index(&net, &pos).unwrap_or(8)] += 1;
        if let Some(want) = expected {
            compared += 1;
            if got != *want {
                mismatched += 1;
                failures.push(format!("{label}: got {got}, reference {want}: {sfen}"));
            }
        }
    }

    eprintln!("Threat32 parity: {source}");
    eprintln!(
        "  lines {}, accepted SFENs {accepted}, rejected {rejected}, compared {compared}, \
         matched {}, mismatched {mismatched}",
        rows.len(),
        compared - mismatched
    );
    eprintln!(
        "  positions per progress bucket {:?}, early zero {}",
        &buckets[..8],
        buckets[8]
    );
    for f in failures.iter().take(20) {
        eprintln!("  {f}");
    }
    assert!(
        failures.is_empty(),
        "{} failures (first 20 above)",
        failures.len()
    );
}
