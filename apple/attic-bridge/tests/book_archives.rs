//! Opt-in conversion of the published books.
//!
//! ```sh
//! cargo test --release --features hce_mobility_107_57 --test book_archives -- --ignored --nocapture
//! ```
//!
//! Reads `100T-shock-book.zip`, `700T-shock-book.zip`,
//! `new_petabook_20250505c.7z`, `standard_book.zip`, `yaneura_book1_V101.zip`,
//! `yaneura_book3.zip`, `wcsc33.db` and `wcsoc2020.db` from `$ARTEMIS_BOOKS_DIR`
//! (default `/tmp/artemis-books`; missing files are skipped), converts each through the C ABI, checks the whole
//! `.ybb` structurally, and probes a key-hashed sample of positions (every
//! duplicate of a sampled key is caught, so merging is checked exactly) with
//! `Book::open_on_the_fly` against an independent re-read of the archive.

mod book_support;

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use book_support::{
    Call, Model, RAW_DB, SEVEN_ZIP, TempDir, ZIP, assert_matches_model, assert_well_formed, convert_with_stats,
    model_from,
};

/// Keep roughly one key in this many for the probe sample.
const SAMPLE_MODULUS: u32 = 257;

fn books_dir() -> PathBuf {
    std::env::var_os("ARTEMIS_BOOKS_DIR").map_or_else(|| PathBuf::from("/tmp/artemis-books"), PathBuf::from)
}

fn sampled(key: &[u8; 32]) -> bool {
    let hash = key.iter().fold(0x811c_9dc5u32, |h, &b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
    hash % SAMPLE_MODULUS == 0
}

/// ZIP book entry names, as published.
const ZIP_ENTRIES: [&[u8]; 4] = [b"user_book1.db", b"standard_book.db", b"yaneura_book1.db", b"yaneura_book3.db"];

/// Independent re-read of the text book into the sampled model.
fn reference_model(archive: &Path, format: u32) -> Model {
    let file = BufReader::new(File::open(archive).unwrap());
    if format == RAW_DB {
        return model_from(file, sampled);
    }
    if format == ZIP {
        let mut zip = zip::ZipArchive::new(file).unwrap();
        let index = (0..zip.len()).find(|&i| ZIP_ENTRIES.contains(&zip.by_index_raw(i).unwrap().name_raw())).unwrap();
        let entry = zip.by_index(index).unwrap();
        return model_from(BufReader::with_capacity(1 << 20, entry), sampled);
    }
    let mut reader = sevenz_rust2::ArchiveReader::new(file, sevenz_rust2::Password::empty()).unwrap();
    let mut model = None;
    reader
        .for_each_entries(|entry, data| {
            if entry.name() == "user_book1.db" {
                model = Some(model_from(BufReader::with_capacity(1 << 20, data as &mut dyn Read), sampled));
            }
            Ok(true)
        })
        .unwrap();
    model.unwrap()
}

fn convert_one(name: &str, format: u32) {
    let archive = books_dir().join(name);
    if !archive.exists() {
        eprintln!("skipping {name}: not found at {}", archive.display());
        return;
    }
    let out_dir = TempDir::new("archive-out");
    let scratch = TempDir::new("archive-scratch");
    let output = out_dir.join("book.ybb");

    let started = Instant::now();
    let (stats, calls) = convert_with_stats(&archive, format, &scratch.0, &output);
    let elapsed = started.elapsed();
    let stats = stats.unwrap_or_else(|e| panic!("{name}: {e:?}"));
    assert_eq!(scratch.entries(), 0, "{name}: scratch cleaned up");
    let (records, moves) = assert_well_formed(&output);
    assert_eq!((records, moves), (stats.records, stats.written_moves));
    let size = std::fs::metadata(&output).unwrap().len();

    let started = Instant::now();
    let model = reference_model(&archive, format);
    let model_time = started.elapsed();
    assert!(!model.is_empty(), "{name}: sample is empty");
    let started = Instant::now();
    assert_matches_model(&output, &model, false);
    let probe_time = started.elapsed();

    let parsed = stats.bytes_parsed;
    eprintln!("{name}: {stats:?}");
    eprintln!(
        "{name}: {records} positions, {moves} moves, {size} B ybb from {parsed} B db in {:.2?} \
         ({:.1} MB/s); {} callbacks ({}); sample {} keys re-read in {model_time:.2?}, probed in {probe_time:.2?}",
        elapsed,
        parsed as f64 / 1e6 / elapsed.as_secs_f64(),
        calls.len(),
        phase_summary(&calls),
        model.len(),
    );
}

fn phase_summary(calls: &[Call]) -> String {
    (1..=3).map(|p| format!("p{p}:{}", calls.iter().filter(|c| c.phase == p).count())).collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn shock_book_100t_zip() {
    convert_one("100T-shock-book.zip", ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn shock_book_700t_zip() {
    convert_one("700T-shock-book.zip", ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn petabook_7z() {
    convert_one("new_petabook_20250505c.7z", SEVEN_ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn standard_book_zip() {
    convert_one("standard_book.zip", ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn yaneura_book1_zip() {
    convert_one("yaneura_book1_V101.zip", ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn yaneura_book3_zip() {
    convert_one("yaneura_book3.zip", ZIP);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn wcsc33_raw_db() {
    convert_one("wcsc33.db", RAW_DB);
}

#[test]
#[ignore = "opt-in: needs the published archives in $ARTEMIS_BOOKS_DIR; run with --release"]
fn wcsoc2020_raw_db() {
    convert_one("wcsoc2020.db", RAW_DB);
}
