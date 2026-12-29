//! A-only: the static evaluation and the bucket must equal the reference implementation's,
//! position for position, through every public evaluation path (the optimized full
//! evaluation, the scalar one, and a refreshed accumulator).
//!
//! Gated on `ATTIC_AONLY_MODEL`. The bundled oracle is used only when the model's SHA-256
//! is the one it was generated from; `ATTIC_AONLY_ORACLE` supplies another for another
//! model.
//!
//! ```text
//! ATTIC_AONLY_MODEL=/path/to/nn.bin \
//!   cargo test --release -p attic-eval --features aonly_1024_i8_progress8 \
//!   --test aonly_parity -- --nocapture
//! ```

#![cfg(feature = "aonly")]

mod aonly_common;

use aonly_common::{
    MODEL_SHA256, ORACLE, ORACLE_ENV, ORACLE_ROWS, ORACLE_SHA256, model, rows, sha256_hex,
};
use attic_eval::{Accumulator, NnueNetwork, evaluate, evaluate_with, layer_stack_index};
use attic_state::parse_sfen;

/// Needs no model: the fixture is the file the provenance note describes.
#[test]
fn bundled_oracle_fixture_is_intact() {
    assert_eq!(sha256_hex(ORACLE.as_bytes()), ORACLE_SHA256);
    let rows = rows(ORACLE);
    assert_eq!(rows.len(), ORACLE_ROWS);
    let mut buckets = [0usize; 8];
    for row in &rows {
        parse_sfen(row.sfen).unwrap_or_else(|e| panic!("{}: {e:?}", row.sfen));
        buckets[row.bucket] += 1;
    }
    assert!(buckets.iter().all(|&n| n > 0), "{buckets:?}");
}

#[test]
fn real_model_matches_the_oracle() {
    let Some(model) = model() else {
        return;
    };
    let own = std::env::var_os(ORACLE_ENV)
        .map(|path| std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{ORACLE_ENV}: {e}")));
    let text = match &own {
        Some(text) => text.as_str(),
        None if model.sha256 == MODEL_SHA256 => ORACLE,
        None => {
            eprintln!(
                "the model's SHA-256 is {}, not the bundled oracle's {MODEL_SHA256}; \
                 set {ORACLE_ENV} to compare it. Skipping.",
                model.sha256
            );
            return;
        }
    };
    let rows = rows(text);
    assert!(!rows.is_empty(), "empty oracle");
    let net = &model.net;
    eprintln!("A-only backend: {}", net.backend_name());

    let mut bad = Vec::new();
    for row in &rows {
        let pos = parse_sfen(row.sfen).unwrap_or_else(|e| panic!("{}: {e:?}", row.sfen));
        let mut acc = Accumulator::new();
        acc.refresh(net, &pos);
        let got = [
            evaluate(net, &pos),
            net.evaluate_scalar_for_bench(&pos),
            evaluate_with(net, &acc, &pos),
        ];
        let bucket = layer_stack_index(net, &pos);
        if got != [row.score; 3] || bucket != row.bucket {
            bad.push(format!(
                "{}: oracle {} (bucket {}), got optimized/scalar/accumulator {got:?} (bucket {bucket})",
                row.sfen, row.score, row.bucket
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {} positions differ:\n{}",
        bad.len(),
        rows.len(),
        bad[..bad.len().min(10)].join("\n")
    );
    eprintln!("{0}/{0} positions match score and bucket", rows.len());
}

/// The other ways to hold the same network agree with the loaded one.
#[test]
fn from_bytes_and_replicate_are_the_same_network() {
    let Some(model) = model() else {
        return;
    };
    let parsed = NnueNetwork::from_bytes(&model.bytes).expect("from_bytes");
    let replica = model.net.replicate();
    assert_eq!(parsed.digest(), model.net.digest());
    assert_eq!(replica.digest(), model.net.digest());
    for row in rows(ORACLE) {
        let pos = parse_sfen(row.sfen).expect("oracle SFEN");
        let want = evaluate(&model.net, &pos);
        assert_eq!(evaluate(&parsed, &pos), want, "{}", row.sfen);
        assert_eq!(evaluate(&replica, &pos), want, "{}", row.sfen);
    }
}
