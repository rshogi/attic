use super::super::tests::{build_ybb, key};
use super::*;

/// Wrap `(key, fromToPro, count, score)` records, already sorted, as an Apery book.
fn build_apery(records: &[(u64, u16, u16, i32)]) -> Vec<u8> {
    let mut out = APERY_MAGIC.to_vec();
    out.extend_from_slice(&(records.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    for (key, mv, count, score) in records {
        out.extend_from_slice(&key.to_le_bytes());
        out.extend_from_slice(&mv.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&score.to_le_bytes());
    }
    out
}

/// `bytes` opened both ways, the second through a temporary file.
fn both_modes(tag: &str, bytes: &[u8]) -> [Book; 2] {
    let path = std::env::temp_dir().join(format!("attic-{tag}-{}.ybb", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let on_the_fly = Book::open_on_the_fly(&path).unwrap();
    // The handles stay readable once the name is gone.
    let _ = std::fs::remove_file(&path);
    [Book::from_memory(bytes.to_vec()).unwrap(), on_the_fly]
}

#[test]
#[cfg_attr(miri, ignore)]
fn apery_records_decode_alike_in_both_modes() {
    let (board, promoted, drop) = (59 | 60 << 7, 10 | 70 << 7 | 1 << 14, 40 | 87 << 7);
    let book = build_apery(&[
        (5, board, 7, -40000),
        (9, board, 19957, 0),
        (9, promoted, 1, 12),
        (9, drop, 65535, 40000),
        (u64::MAX, board, 1, 0),
    ]);
    for book in both_modes("apery", &book) {
        assert!(book.is_apery());
        assert_eq!(book.record_count(), 5);
        let got = book.probe_apery(9).unwrap().unwrap();
        let fields: Vec<_> = got
            .iter()
            .map(|m| (m.move16, m.count, m.value, m.depth))
            .collect();
        assert_eq!(
            fields,
            vec![
                (59 | 60 << 7, 19957, 0, 256),
                (10 | 70 << 7 | 1 << 15, 1, 12, 256),
                (40 | 7 << 7 | 1 << 14, 65535, 31753, 256),
            ]
        );
        assert_eq!(book.probe_apery(5).unwrap().unwrap()[0].value, -31753);
        assert_eq!(book.probe_apery(u64::MAX).unwrap().unwrap().len(), 1);
        for absent in [0, 6, u64::MAX - 1] {
            assert_eq!(book.probe_apery(absent).unwrap(), None);
        }
        assert_eq!(book.probe(&key(9), 1, true).unwrap(), None);
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn malformed_apery_content_is_total() {
    // Bit 15, an off-board square, a drop code past gold, a promoting drop, from == to.
    let bad = [
        1 << 15 | 1,
        81 | 1 << 7,
        1 | 88 << 7,
        1 | 81 << 7 | 1 << 14,
        3 | 3 << 7,
    ];
    let records: Vec<_> = bad.iter().map(|&mv| (1, mv, 1, 0)).collect();
    let full = build_apery(&records);
    for book in both_modes("apery-bad", &full) {
        assert_eq!(book.probe_apery(1).unwrap(), Some(Vec::new()));
    }

    // More records under one key than any position has moves are cut short.
    let flood = build_apery(&vec![(1, 1 | 2 << 7, 1, 0); APERY_MAX_MOVES + 50]);
    let flood = Book::from_memory(flood).unwrap();
    assert_eq!(
        flood.probe_apery(1).unwrap().unwrap().len(),
        APERY_MAX_MOVES
    );

    let short = &full[..full.len() - 1];
    assert!(matches!(
        Book::from_memory(short.to_vec()),
        Err(BookError::TruncatedIndex)
    ));
    let mut flagged = full.clone();
    flagged[24] = 1;
    assert!(matches!(
        Book::from_memory(flagged),
        Err(BookError::UnknownFlags(1))
    ));
    let mut huge = full.clone();
    huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(
        Book::from_memory(huge),
        Err(BookError::RecordCountOverflow)
    ));

    let empty = Book::from_memory(build_apery(&[])).unwrap();
    assert_eq!(empty.probe_apery(1).unwrap(), None);
    let ybb = Book::from_memory(build_ybb(&[], true)).unwrap();
    assert!(!ybb.is_apery());
    assert_eq!(ybb.probe_apery(1).unwrap(), None);
}
