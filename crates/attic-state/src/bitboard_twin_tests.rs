use super::*;

const MASK: u128 = (1u128 << N) - 1;

#[derive(Clone, Copy, PartialEq, Eq, Default, Hash, Debug)]
pub(super) struct Twin(pub u128);

#[allow(dead_code)]
impl Twin {
    pub const EMPTY: Twin = Twin(0);
    pub const FULL: Twin = Twin(MASK);
    pub fn empty() -> Twin {
        Twin(0)
    }
    pub fn from_square(sq: Square) -> Twin {
        Twin(1u128 << sq.index())
    }
    pub fn from_raw(bits: u128) -> Twin {
        Twin(bits & MASK)
    }
    pub fn raw(self) -> u128 {
        self.0
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
    pub fn test(self, sq: Square) -> bool {
        self.0 & (1u128 << sq.index()) != 0
    }
    pub fn set(&mut self, sq: Square) {
        self.0 |= 1u128 << sq.index();
    }
    pub fn clear(&mut self, sq: Square) {
        self.0 &= !(1u128 << sq.index());
    }
    pub fn popcount(self) -> u32 {
        self.0.count_ones()
    }
    pub fn squares(self) -> TwinIter {
        TwinIter(self.0)
    }
    pub fn single(index: usize) -> Twin {
        Twin((1u128 << index) & MASK)
    }
    pub fn or(self, other: Twin) -> Twin {
        Twin(self.0 | other.0)
    }
    pub fn without_index(self, index: usize) -> Twin {
        Twin(self.0 & !(1u128 << index))
    }
    pub fn contains_index(self, index: usize) -> bool {
        self.0 & (1u128 << index) != 0
    }
    pub fn lowest_index(self) -> u32 {
        self.0.trailing_zeros()
    }
}

impl core::ops::BitOr for Twin {
    type Output = Twin;
    fn bitor(self, rhs: Twin) -> Twin {
        Twin(self.0 | rhs.0)
    }
}
impl core::ops::BitAnd for Twin {
    type Output = Twin;
    fn bitand(self, rhs: Twin) -> Twin {
        Twin(self.0 & rhs.0)
    }
}
impl core::ops::BitXor for Twin {
    type Output = Twin;
    fn bitxor(self, rhs: Twin) -> Twin {
        Twin(self.0 ^ rhs.0)
    }
}
impl core::ops::Not for Twin {
    type Output = Twin;
    fn not(self) -> Twin {
        Twin(!self.0 & MASK)
    }
}
impl core::ops::BitOrAssign for Twin {
    fn bitor_assign(&mut self, rhs: Twin) {
        self.0 |= rhs.0;
    }
}
impl core::ops::BitAndAssign for Twin {
    fn bitand_assign(&mut self, rhs: Twin) {
        self.0 &= rhs.0;
    }
}
impl core::ops::BitXorAssign for Twin {
    fn bitxor_assign(&mut self, rhs: Twin) {
        self.0 ^= rhs.0;
    }
}

pub(super) struct TwinIter(u128);
impl Iterator for TwinIter {
    type Item = Square;
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            return None;
        }
        let i = self.0.trailing_zeros();
        self.0 &= self.0 - 1;
        Some(Square::from_index(i as u8).unwrap())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.0.count_ones() as usize;
        (n, Some(n))
    }
}
impl ExactSizeIterator for TwinIter {}

fn sq(i: usize) -> Square {
    Square::from_index(i as u8).unwrap()
}

/// Every unary observation agrees with the twin.
fn assert_unary_same(bb: Bitboard, tw: Twin) {
    assert_eq!(bb.raw(), tw.raw(), "raw");
    assert_eq!(bb.is_empty(), tw.is_empty(), "is_empty");
    assert_eq!(bb.popcount(), tw.popcount(), "popcount");
    assert_eq!(bb.lowest_index(), tw.lowest_index(), "lowest_index");
    for i in 0..N {
        assert_eq!(bb.test(sq(i)), tw.test(sq(i)), "test {i}");
        assert_eq!(bb.contains_index(i), tw.contains_index(i), "contains {i}");
    }
    let got: Vec<u8> = bb.squares().map(|s| s.index()).collect();
    let want: Vec<u8> = tw.squares().map(|s| s.index()).collect();
    assert_eq!(got, want, "squares order/values for {:#x}", tw.raw());
    assert_eq!(bb.squares().len(), tw.squares().len(), "ExactSize len");
    assert_eq!((!bb).raw(), (!tw).raw(), "not");
}

/// EMPTY, FULL, every single square, the lane-boundary squares, file/rank
/// masks, and fixed-seed xorshift noise.
fn corpus() -> Vec<u128> {
    let mut out = vec![0u128, MASK];
    for i in 0..N {
        out.push(1u128 << i);
    }
    // 62 is the last lane-0 square, 63 the first lane-1 one.
    for &i in &[62usize, 63, 80] {
        out.push(1u128 << i);
        out.push(MASK & !(1u128 << i));
    }
    for f in 0..FILES {
        out.push(file_mask(f as u8).raw());
    }
    for r in 0..RANKS {
        out.push(rank_mask(r as u8).raw());
    }
    let mut state: u128 = 0x1234_5678_9ABC_DEF0_0FED_CBA9_8765_4321;
    for _ in 0..512 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push(state & MASK);
    }
    out
}

#[test]
fn constructors_and_helpers_match_twin() {
    assert_unary_same(Bitboard::EMPTY, Twin::EMPTY);
    assert_unary_same(Bitboard::empty(), Twin::empty());
    assert_unary_same(Bitboard::FULL, Twin::FULL);
    for i in 0..N {
        assert_unary_same(Bitboard::from_square(sq(i)), Twin::from_square(sq(i)));
        assert_unary_same(Bitboard::single(i), Twin::single(i));
    }
    for i in N..(N + 4) {
        assert_unary_same(Bitboard::single(i), Twin::single(i));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn every_value_matches_twin() {
    for bits in corpus() {
        assert_unary_same(Bitboard::from_raw(bits), Twin::from_raw(bits));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn set_clear_and_without_index_match_twin() {
    for bits in corpus() {
        for i in 0..N {
            let mut bb = Bitboard::from_raw(bits);
            let mut tw = Twin::from_raw(bits);
            bb.set(sq(i));
            tw.set(sq(i));
            assert_unary_same(bb, tw);
            bb.clear(sq(i));
            tw.clear(sq(i));
            assert_unary_same(bb, tw);
            assert_unary_same(
                Bitboard::from_raw(bits).without_index(i),
                Twin::from_raw(bits).without_index(i),
            );
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn binary_ops_match_twin() {
    let c = corpus();
    // A fixed subset paired against the whole corpus keeps the cross
    // product bounded.
    let anchors = [0usize, 1, 2, 65, 83, c.len() - 1];
    for &ai in &anchors {
        let a_bits = c[ai];
        for &b_bits in &c {
            let (abb, bbb) = (Bitboard::from_raw(a_bits), Bitboard::from_raw(b_bits));
            let (atw, btw) = (Twin::from_raw(a_bits), Twin::from_raw(b_bits));
            assert_unary_same(abb | bbb, atw | btw);
            assert_unary_same(abb & bbb, atw & btw);
            assert_unary_same(abb ^ bbb, atw ^ btw);
            assert_unary_same(abb.or(bbb), atw.or(btw));
            let (mut abo, mut ato) = (abb, atw);
            abo |= bbb;
            ato |= btw;
            assert_unary_same(abo, ato);
            let (mut aba, mut ata) = (abb, atw);
            aba &= bbb;
            ata &= btw;
            assert_unary_same(aba, ata);
            let (mut abx, mut atx) = (abb, atw);
            abx ^= bbb;
            atx ^= btw;
            assert_unary_same(abx, atx);
        }
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn chained_compositions_match_twin() {
    let c = corpus();
    for w in c.windows(3) {
        let (x, y, z) = (w[0], w[1], w[2]);
        let (xb, yb, zb) = (
            Bitboard::from_raw(x),
            Bitboard::from_raw(y),
            Bitboard::from_raw(z),
        );
        let (xt, yt, zt) = (Twin::from_raw(x), Twin::from_raw(y), Twin::from_raw(z));
        assert_unary_same((xb | yb) & !zb, (xt | yt) & !zt);
        assert_unary_same(!(xb & yb) ^ zb, !(xt & yt) ^ zt);
        assert_unary_same((xb ^ yb) | (yb & zb), (xt ^ yt) | (yt & zt));
    }
}
