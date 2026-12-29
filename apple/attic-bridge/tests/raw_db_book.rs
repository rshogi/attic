//! Raw YaneuraOu DB2016 text books (format 4) and the ZIP entry whitelist.

mod book_support;

use book_support::{
    RAW_DB, SEVEN_ZIP, TempDir, ZIP, assert_matches_model, assert_well_formed, convert, model, seven_zip_archive,
    zip_archive, zip_of,
};

const HEADER: &str = "#YANEURAOU-DB2016 1.00\r\n";
const START: &str = "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1\r\n";

/// The shape of the HoneyWaffle books, minus their BOM: CRLF, banner and
/// Japanese comments, commented-out moves, and prose missing its `#`.
fn commented_db() -> String {
    [
        HEADER,
        "################################\r\n#初手\r\n",
        START,
        "#-37\r\n7g7f 3c3d 0 36 1\r\n#2g2f 8c8d 0 36 1\r\n#76歩34歩 2018/08/05,depth36で探索。\r\n",
        "飛25歩88角成同銀 2018/08/04,depth36で探索。\r\n",
        "sfen lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2\r\n3c3d 2g2f 0 36 1\r\n",
    ]
    .concat()
}

/// A one-position book whose only move is `best`.
fn single(best: &str) -> String {
    format!("{HEADER}{START}{best} none 1 1 1\r\n")
}

/// Convert `input` and return the code, plus the output if it succeeded.
fn run(input: &[u8], format: u32) -> (i32, Option<Vec<u8>>) {
    let (dir, scratch) = (TempDir::new("raw"), TempDir::new("raw-scratch"));
    let (path, output) = (dir.join("input"), dir.join("book.ybb"));
    std::fs::write(&path, input).unwrap();
    let (code, _) = convert(&path, format, &scratch.0, &output, None);
    assert_eq!(scratch.entries(), 0, "scratch cleaned up");
    assert_eq!(output.exists(), code == 0, "output only on success");
    (code, std::fs::read(&output).ok())
}

#[test]
fn raw_db_with_bom_and_comments_matches_the_model_and_the_zip_path() {
    let db = commented_db();
    let with_bom = format!("\u{feff}{db}");
    let expected = model(&db);
    assert_eq!(expected.len(), 2);
    assert!(expected.values().all(|(_, moves)| moves.len() == 1), "commented-out moves are not book moves");

    let (dir, scratch) = (TempDir::new("raw"), TempDir::new("raw-scratch"));
    let (input, output) = (dir.join("wcsc33.db"), dir.join("book.ybb"));
    std::fs::write(&input, &with_bom).unwrap();
    let (code, calls) = convert(&input, RAW_DB, &scratch.0, &output, None);
    assert_eq!(code, 0);
    assert_eq!(assert_well_formed(&output), (2, 2));
    assert_matches_model(&output, &expected, true);
    let size = with_bom.len() as u64;
    let parse: Vec<_> = calls.iter().filter(|c| c.phase == 1).map(|c| (c.done, c.total)).collect();
    assert_eq!(parse, vec![(0, size), (size, size)], "progress counts the whole file");
    assert!(calls.iter().any(|c| c.phase == 2) && calls.last().is_some_and(|c| c.phase == 3));

    let bytes = std::fs::read(&output).unwrap();
    assert_eq!(run(db.as_bytes(), RAW_DB), (0, Some(bytes.clone())), "the BOM is optional");
    assert_eq!(run(&zip_archive(with_bom.as_bytes()), ZIP), (0, Some(bytes)), "same book as from a ZIP");
    assert_eq!(std::fs::read(&input).unwrap(), with_bom.as_bytes(), "input untouched");
}

#[test]
fn raw_db_needs_the_header_and_a_usable_position() {
    let body = format!("{START}7g7f none 1 1 1\r\n");
    let cases: [(&str, Vec<u8>); 8] = [
        ("empty", Vec::new()),
        ("BOM only", b"\xEF\xBB\xBF".to_vec()),
        ("truncated header", b"#YANEURAOU-DB20".to_vec()),
        ("no header", body.clone().into_bytes()),
        ("two BOMs", format!("\u{feff}\u{feff}{HEADER}{body}").into_bytes()),
        ("header only", HEADER.as_bytes().to_vec()),
        ("all commented out", format!("{HEADER}#{START}#7g7f none 1 1 1\r\n").into_bytes()),
        ("a ZIP", zip_archive(format!("{HEADER}{body}").as_bytes())),
    ];
    for (name, input) in cases {
        assert_eq!(run(&input, RAW_DB), (2, None), "{name}");
    }
    // A raw `.db` is only accepted under its own format code.
    let db = format!("{HEADER}{body}");
    for format in [ZIP, SEVEN_ZIP, 3, 5] {
        assert_eq!(run(db.as_bytes(), format), (2, None), "format {format}");
    }
}

#[test]
fn raw_db_missing_file_is_io_and_cancellation_cleans_up() {
    let (dir, scratch) = (TempDir::new("raw"), TempDir::new("raw-scratch"));
    let (input, output) = (dir.join("book.db"), dir.join("book.ybb"));
    assert_eq!(convert(&input, RAW_DB, &scratch.0, &output, None).0, 3);
    std::fs::write(&input, commented_db()).unwrap();
    let (_, calls) = convert(&input, RAW_DB, &scratch.0, &output, None);
    std::fs::remove_file(&output).unwrap();
    for n in 1..=calls.len() as u64 {
        assert_eq!(convert(&input, RAW_DB, &scratch.0, &output, Some(n)).0, 1, "cancel at call {n}");
        assert!(!output.exists());
        assert_eq!(scratch.entries(), 0);
    }
}

#[test]
fn zip_accepts_the_whitelisted_names_only() {
    let db = single("7g7f");
    let expected = run(db.as_bytes(), RAW_DB);
    assert_eq!(expected.0, 0);
    for name in ["user_book1.db", "standard_book.db", "yaneura_book1.db", "yaneura_book3.db", "book/standard_book.db"] {
        assert_eq!(run(&zip_of(&[("readme.txt", b"x"), (name, db.as_bytes())]), ZIP), expected, "{name}");
    }
    for name in ["user_book2.db", "yaneura_book2.db", "standard_book.db.bak", "my_standard_book.db", "book.db"] {
        assert_eq!(run(&zip_of(&[(name, db.as_bytes())]), ZIP), (2, None), "{name}");
    }
}

#[test]
fn zip_prefers_user_book1_wherever_it_sits() {
    let (user, standard, book1) = (single("7g7f"), single("2g2f"), single("5g5f"));
    let archive = zip_of(&[
        ("yaneura_book1.db", book1.as_bytes()),
        ("standard_book.db", standard.as_bytes()),
        ("user_book1.db", user.as_bytes()),
    ]);
    assert_eq!(run(&archive, ZIP), run(user.as_bytes(), RAW_DB));
    let archive = zip_of(&[("yaneura_book1.db", book1.as_bytes()), ("standard_book.db", standard.as_bytes())]);
    assert_eq!(run(&archive, ZIP), run(standard.as_bytes(), RAW_DB));
}

#[test]
fn seven_zip_still_takes_user_book1() {
    let db = single("7g7f");
    assert_eq!(run(&seven_zip_archive(db.as_bytes()), SEVEN_ZIP), run(db.as_bytes(), RAW_DB));
}
