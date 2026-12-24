//! `artemis_attic_convert_book_archive` against generated ZIP / 7z fixtures.

mod book_support;

use std::fmt::Write as _;

use artemis_attic::book::{ArchiveFormat, ConvertError, ConvertOptions, Progress, convert_book_archive};
use attic_state::{parse_sfen, sfen_pack};
use attic_storage::Book;
use book_support::{SEVEN_ZIP, TempDir, ZIP, assert_matches_model, assert_well_formed, convert, model};

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// Exercises every grammar rule: CRLF, `none` ponder, optional count, value /
/// depth clamps, zero ply, duplicates across plies, and skipped garbage.
fn sample_db() -> String {
    let lines = [
        "#YANEURAOU-DB2016 1.00",
        "7g7f 3c3d 100 10 5", // orphan move before any sfen: skipped
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "7g7f 3c3d 50 12 7",
        "2g2f none 99999 70000",
        "5i5h none -40 -3 1",
        "bogus move line",
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 0", // same key, ply 0
        "7g7f none 60 12 0",
        "2g2f 8c8d -99999 3",
        "6i7h none 1 1",
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
        "3c3d 7f7e -30 8 1",
        "8c8d none -35 8",
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b P 1", // 19 pawns: rejected
        "7g7f none 1 1",
        "sfen this is not a position",
        "2g2f none 1 1",
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 9", // no moves: dropped
    ];
    let mut db = lines.join("\r\n");
    db.push_str("\r\n");
    db.push_str(&"x".repeat(10_000)); // overlong line, dropped
    db.push('\n');
    db
}

#[test]
fn zip_and_seven_zip_fixtures_convert_identically() {
    let db = sample_db();
    let expected = model(&db);
    assert_eq!(expected.len(), 2);
    let dir = TempDir::new("fixture");
    let mut outputs = Vec::new();
    for (format, bytes) in
        [(ZIP, book_support::zip_archive(db.as_bytes())), (SEVEN_ZIP, book_support::seven_zip_archive(db.as_bytes()))]
    {
        let archive = dir.join(&format!("book-{format}"));
        std::fs::write(&archive, bytes).unwrap();
        let scratch = TempDir::new("scratch");
        let output = dir.join(&format!("book-{format}.ybb"));
        let (code, calls) = convert(&archive, format, &scratch.0, &output, None);
        assert_eq!(code, 0);
        assert_eq!(scratch.entries(), 0, "run files cleaned up");
        assert_eq!(assert_well_formed(&output), (2, 6));
        assert_matches_model(&output, &expected, true);
        let phases: Vec<u32> = calls.iter().map(|c| c.phase).collect();
        assert!(phases.is_sorted() && phases.first() == Some(&1) && phases.last() == Some(&3), "{phases:?}");
        assert!(calls.iter().all(|c| c.done <= c.total));
        assert_eq!(calls.last().map(|c| c.done == c.total), Some(true));
        outputs.push(std::fs::read(&output).unwrap());
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn merged_records_take_min_ply_and_strongest_duplicates() {
    let db = sample_db();
    let dir = TempDir::new("merge");
    let archive = dir.join("book.zip");
    std::fs::write(&archive, book_support::zip_archive(db.as_bytes())).unwrap();
    let output = dir.join("book.ybb");
    let scratch = TempDir::new("scratch");
    assert_eq!(convert(&archive, ZIP, &scratch.0, &output, None).0, 0);
    let book = Book::open_on_the_fly(&output).unwrap();
    let start = sfen_pack(&parse_sfen(STARTPOS).unwrap());
    assert!(book.probe(&start, 1, false).unwrap().is_none(), "stored at ply 0");
    let moves = book.probe(&start, 0, false).unwrap().unwrap();
    let summary: Vec<(i16, u16)> = moves.iter().map(|m| (m.value, m.depth)).collect();
    // 2g2f: depth 65535 beats depth 3; 7g7f: depth 12 tie, value 60 beats 50; 5i5h depth clamps to 0.
    assert_eq!(summary, vec![(32000, 65535), (60, 12), (1, 1), (-40, 0)]);
}

/// `count` distinct positions: kings on 5a/5i plus one pawn per side.
fn many_positions_db(count: usize) -> String {
    let mut db = String::from("#YANEURAOU-DB2016 1.00\n");
    let mut made = 0;
    'outer: for black in 0..81usize {
        for white in 0..81usize {
            let (bk, wk) = (8 * 9 + 4, 4); // 5i, 5a in (rank*9 + 9-file) cells
            if black == white || [bk, wk].contains(&black) || [bk, wk].contains(&white) {
                continue;
            }
            let mut cells = ['.'; 81];
            (cells[bk], cells[wk], cells[black], cells[white]) = ('K', 'k', 'P', 'p');
            let ply = (made % 3) as u32;
            writeln!(db, "sfen {} b - {ply}\n5i4h none {} {}\n5i6h none 0 1", board(&cells), made % 700, made % 9)
                .unwrap();
            // Every 5th position repeats later with another move (cross-run duplicates).
            if made % 5 == 0 {
                writeln!(db, "sfen {} b - {}\n5i5h none 7 2", board(&cells), ply + 10).unwrap();
            }
            made += 1;
            if made == count {
                break 'outer;
            }
        }
    }
    db
}

fn board(cells: &[char; 81]) -> String {
    let mut out = String::new();
    for rank in cells.chunks(9) {
        let mut empty = 0;
        for &c in rank {
            if c == '.' {
                empty += 1;
            } else {
                if empty > 0 {
                    write!(out, "{empty}").unwrap();
                    empty = 0;
                }
                out.push(c);
            }
        }
        if empty > 0 {
            write!(out, "{empty}").unwrap();
        }
        out.push('/');
    }
    out.pop();
    out
}

#[test]
fn many_runs_and_multi_pass_merge_match_the_model() {
    let db = many_positions_db(3000);
    let expected = model(&db);
    assert_eq!(expected.len(), 3000);
    let dir = TempDir::new("runs");
    let archive = dir.join("book.7z");
    std::fs::write(&archive, book_support::seven_zip_archive(db.as_bytes())).unwrap();
    let scratch = TempDir::new("scratch");
    let output = dir.join("book.ybb");
    let options = ConvertOptions { run_budget_bytes: 4096, max_fan_in: 3 };
    let stats =
        convert_book_archive(&archive, ArchiveFormat::SevenZip, &scratch.0, &output, options, &Progress::none())
            .unwrap();
    assert!(stats.runs > 9, "forces at least two merge passes: {stats:?}");
    assert_eq!(stats.records, 3000);
    assert_eq!(scratch.entries(), 0);
    assert_well_formed(&output);
    assert_matches_model(&output, &expected, true);

    // The default single-run path produces the same bytes.
    let single = dir.join("single.ybb");
    convert_book_archive(
        &archive,
        ArchiveFormat::SevenZip,
        &scratch.0,
        &single,
        ConvertOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(std::fs::read(&output).unwrap(), std::fs::read(&single).unwrap());
}

#[test]
fn cancellation_stops_promptly_in_every_phase_and_cleans_up() {
    let db = many_positions_db(6000);
    let dir = TempDir::new("cancel");
    let archive = dir.join("book.zip");
    std::fs::write(&archive, book_support::zip_archive(db.as_bytes())).unwrap();
    let scratch = TempDir::new("scratch");
    let output = dir.join("book.ybb");
    let (code, calls) = convert(&archive, ZIP, &scratch.0, &output, None);
    assert_eq!(code, 0);
    assert!(calls.iter().any(|c| c.phase == 2) && calls.iter().any(|c| c.phase == 3));
    std::fs::remove_file(&output).unwrap();
    for n in 1..=calls.len() as u64 {
        let (code, seen) = convert(&archive, ZIP, &scratch.0, &output, Some(n));
        assert_eq!(code, 1, "cancel at call {n}");
        assert_eq!(seen.len() as u64, n, "no callback after cancelling");
        assert!(!output.exists(), "partial output removed (cancel at {:?})", seen.last());
        assert_eq!(scratch.entries(), 0);
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    let dir = TempDir::new("invalid");
    let scratch = TempDir::new("scratch");
    let output = dir.join("out.ybb");
    let zip = dir.join("book.zip");
    std::fs::write(&zip, book_support::zip_archive(sample_db().as_bytes())).unwrap();

    assert_eq!(convert(&zip, 5, &scratch.0, &output, None).0, 2, "unknown format");
    assert_eq!(convert(&zip, SEVEN_ZIP, &scratch.0, &output, None).0, 2, "wrong format");
    assert_eq!(convert(&zip, ZIP, &dir.join("missing"), &output, None).0, 2, "no scratch dir");
    assert_eq!(convert(&dir.join("missing.zip"), ZIP, &scratch.0, &output, None).0, 3, "missing archive");
    assert_eq!(convert(&zip, ZIP, &scratch.0, &dir.join("no/such/dir.ybb"), None).0, 3, "unwritable output");

    let garbage = dir.join("garbage.bin");
    std::fs::write(&garbage, b"definitely not an archive").unwrap();
    assert_eq!(convert(&garbage, ZIP, &scratch.0, &output, None).0, 2);
    assert_eq!(convert(&garbage, SEVEN_ZIP, &scratch.0, &output, None).0, 2);

    let no_positions = dir.join("empty.zip");
    std::fs::write(&no_positions, book_support::zip_archive(b"#YANEURAOU-DB2016 1.00\r\nsfen nonsense\r\n")).unwrap();
    assert_eq!(convert(&no_positions, ZIP, &scratch.0, &output, None).0, 2);

    // A flipped byte inside the deflated entry: CRC or inflate failure, never a panic.
    let mut corrupt = book_support::zip_archive(many_positions_db(500).as_bytes());
    let mid = corrupt.len() / 2;
    corrupt[mid] ^= 0x55;
    let corrupt_path = dir.join("corrupt.zip");
    std::fs::write(&corrupt_path, corrupt).unwrap();
    assert_eq!(convert(&corrupt_path, ZIP, &scratch.0, &output, None).0, 2);
    assert!(!output.exists());
    assert_eq!(scratch.entries(), 0);
    assert_eq!(ConvertError::Io.code(), 3);
}
