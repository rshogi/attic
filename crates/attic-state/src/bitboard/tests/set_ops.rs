use super::*;

#[test]
fn empty_and_single_square() {
    assert!(Bitboard::empty().is_empty());
    assert_eq!(Bitboard::empty().popcount(), 0);
    for sq in all_squares() {
        let bb = Bitboard::from_square(sq);
        assert!(!bb.is_empty());
        assert_eq!(bb.popcount(), 1);
        assert!(bb.test(sq));
        assert_eq!(bb.squares().next(), Some(sq));
    }
}

#[test]
fn set_and_clear_round_trip() {
    let mut bb = Bitboard::empty();
    let a = Square::new(3, 5).unwrap();
    let b = Square::new(8, 0).unwrap();
    bb.set(a);
    bb.set(b);
    assert!(bb.test(a) && bb.test(b));
    assert_eq!(bb.popcount(), 2);
    bb.clear(a);
    assert!(!bb.test(a) && bb.test(b));
    assert_eq!(bb.popcount(), 1);
}

#[test]
fn from_raw_masks_high_bits() {
    let bb = Bitboard::from_raw(u128::MAX);
    assert_eq!(bb.raw(), BOARD_MASK);
    assert_eq!(bb.popcount(), Square::COUNT as u32);
}

#[test]
fn bitwise_ops() {
    let a = Bitboard::from_square(Square::new(0, 0).unwrap());
    let b = Bitboard::from_square(Square::new(1, 1).unwrap());
    assert_eq!((a | b).popcount(), 2);
    assert_eq!((a & b).popcount(), 0);
    assert_eq!((a ^ b).popcount(), 2);
    assert_eq!(((a | b) & a), a);
    let full = !Bitboard::empty();
    assert_eq!(full.raw(), BOARD_MASK);
    assert_eq!((!a).popcount(), Square::COUNT as u32 - 1);
    assert!(!(!a).test(Square::new(0, 0).unwrap()));

    let mut c = a;
    c |= b;
    c &= b;
    c ^= b;
    assert!(c.is_empty());
}

#[test]
fn iterator_is_ascending_index_order() {
    let squares = [
        Square::new(8, 8).unwrap(),
        Square::new(0, 0).unwrap(),
        Square::new(4, 3).unwrap(),
        Square::new(1, 7).unwrap(),
    ];
    let mut bb = Bitboard::empty();
    for &sq in &squares {
        bb.set(sq);
    }
    let got: Vec<u8> = bb.squares().map(|s| s.index()).collect();
    let mut want: Vec<u8> = squares.iter().map(|s| s.index()).collect();
    want.sort_unstable();
    assert_eq!(got, want);
    assert_eq!(bb.squares().len(), squares.len());
}
