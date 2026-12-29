use super::*;

/// `(move16, value, depth)`.
type RawMove = (u16, i16, u16);
/// `(packed key, ply, moves)`.
type RawRecord = ([u8; 32], u16, Vec<RawMove>);

/// Build a minimal well-formed `.ybb`, sorting the records by packed key as
/// the format requires. `depth` is written iff `with_depth`.
pub(super) fn build_ybb(records: &[RawRecord], with_depth: bool) -> Vec<u8> {
    let mut sorted = records.to_vec();
    sorted.sort_by_key(|r| r.0);

    let flags: u64 = if with_depth { FLAG_MOVE_DEPTH } else { 0 };

    let mut header = Vec::new();
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&(sorted.len() as u64).to_le_bytes());
    header.extend_from_slice(&flags.to_le_bytes());

    let mut index = Vec::new();
    let mut moves = Vec::new();
    for (packed, ply, mvs) in &sorted {
        let moves_offset = moves.len() as u64;
        index.extend_from_slice(packed);
        index.extend_from_slice(&moves_offset.to_le_bytes());
        index.extend_from_slice(&ply.to_le_bytes());
        index.extend_from_slice(&(mvs.len() as u16).to_le_bytes());
        for (m, v, d) in mvs {
            moves.extend_from_slice(&m.to_le_bytes());
            moves.extend_from_slice(&(*v as u16).to_le_bytes());
            if with_depth {
                moves.extend_from_slice(&d.to_le_bytes());
            }
        }
    }
    assert_eq!(index.len(), sorted.len() * INDEX_RECORD_SIZE as usize);
    let mut out = header;
    out.extend_from_slice(&index);
    out.extend_from_slice(&moves);
    out
}

pub(super) fn key(first: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    k[0] = first;
    k
}

#[test]
fn probes_hits_and_misses_with_depth() {
    let recs = vec![
        (
            key(3),
            1u16,
            vec![(0x1111u16, 42i16, 20u16), (0x2222, -13, 18)],
        ),
        (key(1), 1, vec![(0x3333, 0, 0)]),
        (key(7), 5, vec![(0x4444, 100, 7)]),
    ];
    let bytes = build_ybb(&recs, true);
    let book = Book::from_memory(bytes).unwrap();
    assert_eq!(book.record_count(), 3);
    assert!(book.has_move_depth());

    let hit = book.probe(&key(3), 1, false).unwrap().unwrap();
    assert_eq!(
        hit,
        vec![
            BookMove {
                move16: 0x1111,
                value: 42,
                depth: 20,
                count: 0
            },
            BookMove {
                move16: 0x2222,
                value: -13,
                depth: 18,
                count: 0
            },
        ]
    );

    assert!(book.probe(&key(3), 2, false).unwrap().is_none());
    assert!(book.probe(&key(3), 2, true).unwrap().is_some());
    assert!(book.probe(&key(9), 1, false).unwrap().is_none());
    assert!(book.probe(&key(0), 1, false).unwrap().is_none());
}

#[test]
fn without_depth_flag_depth_is_zero() {
    let recs = vec![(key(5), 3, vec![(0xABCDu16, -1i16, 0u16)])];
    let bytes = build_ybb(&recs, false);
    let book = Book::from_memory(bytes).unwrap();
    assert!(!book.has_move_depth());
    let hit = book.probe(&key(5), 3, false).unwrap().unwrap();
    assert_eq!(
        hit,
        vec![BookMove {
            move16: 0xABCD,
            value: -1,
            depth: 0,
            count: 0
        }]
    );
}

#[test]
fn bad_magic_and_flags_rejected() {
    let mut bytes = build_ybb(&[(key(1), 1, vec![(1, 0, 0)])], true);
    bytes[0] = b'X';
    assert!(matches!(Book::from_memory(bytes), Err(BookError::BadMagic)));

    let mut bytes = build_ybb(&[(key(1), 1, vec![(1, 0, 0)])], true);
    bytes[24] = 0x02;
    assert!(matches!(
        Book::from_memory(bytes),
        Err(BookError::UnknownFlags(_))
    ));
}

#[test]
fn short_header_and_index_rejected() {
    assert!(matches!(
        Book::from_memory(vec![0u8; 10]),
        Err(BookError::TruncatedHeader)
    ));

    // Valid header claiming 2 records but no index bytes present.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    assert!(matches!(
        Book::from_memory(bytes),
        Err(BookError::TruncatedIndex)
    ));
}

#[test]
fn truncated_moves_region_is_a_miss_not_a_panic() {
    let recs = vec![(key(1), 1, vec![(0x1111u16, 5i16, 9u16)])];
    let mut bytes = build_ybb(&recs, true);
    // Header and index stay intact, so the open succeeds, but the moves read
    // runs off the end.
    bytes.truncate(bytes.len() - 2);
    let book = Book::from_memory(bytes).unwrap();
    assert!(book.probe(&key(1), 1, false).unwrap().is_none());
}
