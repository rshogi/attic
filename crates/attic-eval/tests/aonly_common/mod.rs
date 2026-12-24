//! Shared by `aonly_parity.rs` and `aonly_incremental.rs`: the model gate and the bundled
//! oracle (see `../data/aonly_oracle.PROVENANCE.md`). No weights are in the repository.

#![allow(dead_code)]

use std::fmt::Write as _;
use std::path::PathBuf;

use attic_eval::{NnueNetwork, load_network};
use sha2::{Digest, Sha256};

/// The model file, or the `EvalDir` holding `nn.bin`. Unset: the real-model tests skip.
pub const MODEL_ENV: &str = "ATTIC_AONLY_MODEL";
/// An oracle of the caller's own for the model given, instead of the bundled one.
pub const ORACLE_ENV: &str = "ATTIC_AONLY_ORACLE";
/// The model the bundled oracle was generated from.
pub const MODEL_SHA256: &str = "787739972eabb5a1c42c471d178ac0c97b688dce35c72b4291e7e1eeefa9786f";
pub const ORACLE: &str = include_str!("../data/aonly_oracle.tsv");
pub const ORACLE_SHA256: &str = "31cc990bf175060e0f3e57cca65df7b27d3866d60223f9d15118da8333d90cf7";
pub const ORACLE_ROWS: usize = 199;

pub struct Model {
    pub net: NnueNetwork,
    pub bytes: Vec<u8>,
    pub sha256: String,
}

/// The model named by [`MODEL_ENV`], or `None` with a notice when it is not set. A set
/// variable that does not name a loadable model is a failure, not a skip.
pub fn model() -> Option<Model> {
    let Some(path) = std::env::var_os(MODEL_ENV).map(PathBuf::from) else {
        eprintln!("{MODEL_ENV} is not set; skipping the real-model A-only test");
        return None;
    };
    let path = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let net = load_network(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let sha256 = sha256_hex(&bytes);
    Some(Model { net, bytes, sha256 })
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::new(), |mut s, b| {
            write!(s, "{b:02x}").expect("writing to a String");
            s
        })
}

pub struct Row<'a> {
    pub sfen: &'a str,
    pub score: i32,
    pub bucket: usize,
}

pub fn rows(text: &str) -> Vec<Row<'_>> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut fields = line.split('\t');
            let sfen = fields.next().expect("SFEN column");
            let score = fields.next().and_then(|f| f.parse().ok());
            let bucket = fields.next().and_then(|f| f.trim().parse().ok());
            Row {
                sfen: sfen.strip_prefix("sfen ").unwrap_or(sfen),
                score: score.unwrap_or_else(|| panic!("bad score: {line}")),
                bucket: bucket.unwrap_or_else(|| panic!("bad bucket: {line}")),
            }
        })
        .collect()
}
