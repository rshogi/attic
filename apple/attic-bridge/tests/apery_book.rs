//! Format 3: wrapping a raw Apery `book.bin`, and the engine playing from it.
//!
//! The published book is opt-in:
//!
//! ```sh
//! ARTEMIS_APERY_BOOK=/tmp/art-mafu/book.bin \
//!   cargo test --release --features hce_mobility_107_57 --test apery_book -- --ignored --nocapture
//! ```
//!
//! `ARTEMIS_APERY_OUTPUT`, if set, keeps the wrapped book at that path.

mod book_support;
#[cfg(feature = "hce_mobility_107_57")]
mod common;

use std::path::{Path, PathBuf};

use attic_storage::Book;
use book_support::{Call, TempDir, convert, convert_with_stats};

const APERY: u32 = 3;
/// Apery keys of the initial position and of the one after 7g7f.
const STARTPOS: u64 = 17_203_344_753_176_706_581;
const AFTER_7G7F: u64 = 0x3e7b_1f82_5672_20d5;
/// `fromToPro` of 7g7f, 3c3d and 8c8d.
const M_7G7F: u16 = 59 | 60 << 7;
const M_3C3D: u16 = 21 | 20 << 7;
const M_8C8D: u16 = 66 | 65 << 7;

fn raw_book(records: &[(u64, u16, u16)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (key, mv, count) in records {
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&mv.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&0i32.to_le_bytes());
    }
    out
}

/// 7g7f, then 8c8d (stored first, played less) or 3c3d.
fn small_book() -> Vec<u8> {
    raw_book(&[(AFTER_7G7F, M_8C8D, 737), (AFTER_7G7F, M_3C3D, 13495), (STARTPOS, M_7G7F, 19957)])
}

fn assert_wraps(output: &Path, raw: &[u8]) {
    let wrapped = std::fs::read(output).unwrap();
    let (header, body) = wrapped.split_at(32);
    assert_eq!(&header[..16], b"ART-APERY-BOOK1\0");
    assert_eq!(header[16..24], (raw.len() as u64 / 16).to_le_bytes());
    assert_eq!(header[24..], [0; 8]);
    assert!(body == raw, "original bytes unchanged");
}

#[test]
fn wraps_the_original_bytes_behind_the_header() {
    let dir = TempDir::new("apery");
    let scratch = TempDir::new("scratch");
    let (input, output) = (dir.join("book.bin"), dir.join("user_book1.ybb"));
    std::fs::write(&input, small_book()).unwrap();
    let (code, calls) = convert(&input, APERY, &scratch.0, &output, None);
    assert_eq!(code, 0);
    assert_wraps(&output, &small_book());
    let call = |phase, done, total| Call { phase, done, total };
    assert_eq!(calls, [call(1, 0, 48), call(1, 48, 48), call(3, 0, 32), call(3, 32, 32)]);
    let stats = convert_with_stats(&input, APERY, &scratch.0, &output).0.unwrap();
    assert_eq!((stats.records, stats.written_moves), (2, 3));
    assert_eq!(scratch.entries(), 0);
}

#[test]
fn cancels_at_every_report_and_leaves_no_output() {
    let dir = TempDir::new("apery-cancel");
    let scratch = TempDir::new("scratch");
    let (input, output) = (dir.join("book.bin"), dir.join("user_book1.ybb"));
    let records: Vec<_> = (0..60_000u64).map(|key| (key, M_7G7F, 1)).collect();
    std::fs::write(&input, raw_book(&records)).unwrap();
    let (code, calls) = convert(&input, APERY, &scratch.0, &output, None);
    assert_eq!(code, 0);
    assert!(calls.len() > 6, "reports while copying: {calls:?}");
    assert!(calls.iter().all(|c| c.done <= c.total));
    std::fs::remove_file(&output).unwrap();
    for n in 1..=calls.len() as u64 {
        let (code, seen) = convert(&input, APERY, &scratch.0, &output, Some(n));
        assert_eq!((code, seen.len() as u64), (1, n));
        assert!(!output.exists(), "cancel at call {n}");
    }
}

#[test]
fn malformed_books_are_rejected_without_output() {
    let dir = TempDir::new("apery-bad");
    let scratch = TempDir::new("scratch");
    let output = dir.join("user_book1.ybb");
    let good = small_book();
    let cases: [(&str, Vec<u8>); 6] = [
        ("empty", Vec::new()),
        ("partial record", good[..good.len() - 1].to_vec()),
        ("unsorted", raw_book(&[(2, M_7G7F, 1), (1, M_7G7F, 1)])),
        ("bad move", raw_book(&[(1, 0, 1)])),
        ("too many moves", raw_book(&vec![(1, M_7G7F, 1); 594])),
        ("zip", book_support::zip_archive(b"#YANEURAOU-DB2016 1.00\n")),
    ];
    for (name, bytes) in cases {
        let input = dir.join("book.bin");
        std::fs::write(&input, bytes).unwrap();
        assert_eq!(convert(&input, APERY, &scratch.0, &output, None).0, 2, "{name}");
        assert!(!output.exists(), "{name}");
    }
    assert_eq!(convert(&dir.join("missing.bin"), APERY, &scratch.0, &output, None).0, 3);
}

/// Play from the wrapped book in `dir` over USI, with `BookOnTheFly` as given
/// and every other book option (`BookDepthLimit 16`, `IgnoreBookPly false`)
/// at its default.
#[cfg(feature = "hce_mobility_107_57")]
fn assert_engine_plays_the_book(dir: &Path, on_the_fly: bool, moves: usize) {
    let engine = common::Engine::create(1);
    engine.send("usi");
    engine.wait_exact("usiok");
    engine.send("setoption name USI_OwnBook value true");
    engine.send(&format!("setoption name BookDir value {}", dir.display()));
    engine.send("setoption name BookFile value user_book1.ybb");
    engine.send(&format!("setoption name BookOnTheFly value {on_the_fly}"));
    engine.send("isready");
    engine.wait_exact("readyok");
    engine.wait_exact(&format!("info string book loaded : {moves} moves"));

    engine.send("position startpos");
    engine.send("go btime 0 wtime 0 byoyomi 1000");
    let best = engine.wait_line(|l| l.starts_with("bestmove "));
    assert_eq!(best, "bestmove 7g7f ponder 3c3d");

    // The ply is not the one the book was made at.
    let sfen = "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 12";
    engine.send(&format!("position {sfen}"));
    engine.send("go btime 0 wtime 0 byoyomi 1000");
    let best = engine.wait_line(|l| l.starts_with("bestmove 8c8d") || l.starts_with("bestmove 3c3d"));
    let replies: Vec<String> = engine
        .lines()
        .iter()
        .skip_while(|l| !l.starts_with("bestmove 7g7f"))
        .filter(|l| l.contains(" multipv "))
        .take(2) // the chosen line is repeated last
        .map(|l| l.split(" pv ").nth(1).unwrap().split(' ').next().unwrap().to_string())
        .collect();
    assert_eq!(replies, ["3c3d", "8c8d"], "most played first; {best}");
    assert_eq!(engine.destroy().exits, [0]);
}

#[cfg(feature = "hce_mobility_107_57")]
#[test]
fn the_engine_plays_a_wrapped_book_in_both_modes() {
    let dir = TempDir::new("apery-engine");
    let scratch = TempDir::new("scratch");
    let input = scratch.join("book.bin");
    std::fs::write(&input, small_book()).unwrap();
    assert_eq!(convert(&input, APERY, &scratch.0, &dir.join("user_book1.ybb"), None).0, 0);
    for on_the_fly in [false, true] {
        assert_engine_plays_the_book(&dir.0, on_the_fly, 3);
    }
}

#[test]
#[ignore = "opt-in: needs the published book at $ARTEMIS_APERY_BOOK; run with --release"]
fn published_book() {
    let input = PathBuf::from(std::env::var_os("ARTEMIS_APERY_BOOK").expect("ARTEMIS_APERY_BOOK"));
    let dir = TempDir::new("apery-published");
    let scratch = TempDir::new("scratch");
    let output = dir.join("user_book1.ybb");
    let started = std::time::Instant::now();
    let (stats, calls) = convert_with_stats(&input, APERY, &scratch.0, &output);
    let elapsed = started.elapsed();
    let stats = stats.unwrap();
    let raw = std::fs::read(&input).unwrap();
    assert_wraps(&output, &raw);

    // Every key and every move of the file is found.
    let mut expected: Vec<(u64, Vec<(u16, u16)>)> = Vec::new();
    for r in raw.as_chunks::<16>().0 {
        let key = u64::from_le_bytes(r[..8].try_into().unwrap());
        let (mv, count) = (u16::from_le_bytes([r[8], r[9]]), u16::from_le_bytes([r[10], r[11]]));
        let from = mv >> 7 & 0x7f;
        let move16 =
            if from > 80 { mv & 0x7f | (from - 80) << 7 | 1 << 14 } else { mv & 0x3fff | (mv >> 14 & 1) << 15 };
        match expected.last_mut() {
            Some((last, moves)) if *last == key => moves.push((move16, count)),
            _ => expected.push((key, vec![(move16, count)])),
        }
    }
    assert_eq!((stats.records, stats.moves), (expected.len() as u64, raw.len() as u64 / 16));
    // Seeking for all of them takes a while; the on-the-fly pass samples.
    for (book, step) in [(Book::open_in_memory(&output).unwrap(), 1), (Book::open_on_the_fly(&output).unwrap(), 17)] {
        for (key, moves) in expected.iter().step_by(step) {
            let got = book.probe_apery(*key).unwrap().expect("key present");
            assert!(got.iter().map(|m| (m.move16, m.count)).eq(moves.iter().copied()), "{key:#x}");
        }
    }
    #[cfg(feature = "hce_mobility_107_57")]
    for on_the_fly in [false, true] {
        assert_engine_plays_the_book(&dir.0, on_the_fly, stats.moves as usize);
    }
    eprintln!("{stats:?}\n{} bytes in {elapsed:.2?}, {} callbacks", raw.len() + 32, calls.len());
    if let Some(keep) = std::env::var_os("ARTEMIS_APERY_OUTPUT") {
        std::fs::copy(&output, keep).unwrap();
    }
}
