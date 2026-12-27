//! threat32 (KifuLens) native-search constants: the 25 shuffle salts of the
//! 128-bit TT key and the capture / promotion value tables its SEE and move
//! ordering read.
//!
//! The values are copied verbatim from the YaneuraOu 10.00beta threat32 port
//! (`nagisa_shuffle_salts.h`, `NagisaCapValue` / `NagisaPromoGain` in
//! `position.cpp` / `movepick.cpp`). They are plain data, so they are compiled
//! into every build; only the `sfnn_halfkahm2_threat_1024_32_32_progress8` feature makes [`crate::Position`]
//! use them (`threat32_tt_key`, `threat32_shuffle`, `see_ge`).

use crate::piece::{Piece, PieceKind};

#[cfg(all(test, feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"))]
mod golden;

/// Number of shuffle salts: `StateInfo::nagisaShuffle` runs `0..=24`.
pub const THREAT32_SHUFFLE_SALT_COUNT: usize = 25;

/// Highest shuffle count: a quiet non-pawn move adds one to
/// `min(previous, 23)`, so the count saturates here.
pub const THREAT32_SHUFFLE_MAX: usize = THREAT32_SHUFFLE_SALT_COUNT - 1;

/// `(lo, hi)` salt XORed into the 128-bit position key by the shuffle count:
/// `lo` into the cluster-index half, `hi` into the stored signature. Entry 0
/// is `(0, 0)`, and every `lo` has bit 0 clear so the side-to-move bit of the
/// index survives.
pub const THREAT32_SHUFFLE_SALTS: [(u64, u64); THREAT32_SHUFFLE_SALT_COUNT] = [
    (0x0000000000000000, 0x0000000000000000), // 0
    (0x93df8bf1fe548ea8, 0x9ca1345009fa5ce2), // 1
    (0x9ad8d2e61bce8b26, 0xbd86ee965a0ec1a6), // 2
    (0x41f05df581c45272, 0x9b9e947afbd8ad66), // 3
    (0x04b17345359a8810, 0x4e85ca3c6dadc9a5), // 4
    (0xacc313b7b88986e6, 0x1ba875c2985005cb), // 5
    (0xe028a5ad0c0fe346, 0xf9d7a58d39fb1bde), // 6
    (0xe2867bdb0cdc3c2e, 0xaa6e02f0fdd008ce), // 7
    (0xf3d331cc560a9036, 0x0c3ca6ea9c239f27), // 8
    (0xda5146d8b0ef1744, 0x1da6f23461742ff9), // 9
    (0x9cf83ce9339c7c58, 0x9bf84700faa477f4), // 10
    (0x1b5d0b9462292300, 0x48cdea6cad69e422), // 11
    (0x88cc3a4be22f4a04, 0x208826e9f1e94f88), // 12
    (0xebf2783cd35d057a, 0x8c27b3638bf9e49d), // 13
    (0x55401cf8a3f22844, 0x7aabcca56d3e07e6), // 14
    (0x92389390b02f5e98, 0x38cfcedb708709a2), // 15
    (0x7017f9c85c10af5c, 0x09abed8bf5931222), // 16
    (0x0002fa11452728f4, 0x533736b22fe3ecc6), // 17
    (0x852428df9fb3a6a8, 0x742e586efd5c0b5d), // 18
    (0x1d2de3a4e560c5ea, 0x4e92bb8879a859d8), // 19
    (0x3ac812d090939c46, 0xde1e1738dfd71378), // 20
    (0xdc6974e49049b790, 0x8a37ec277b11a4d0), // 21
    (0xa089214a656fc8ea, 0x3be57e1140afc853), // 22
    (0xf6991c3a269972e8, 0x50c219e901436e4a), // 23
    (0x6bbd218e5523bed8, 0xbbb4f9ea36c03581), // 24
];

/// The salt for `shuffle` as a `u128` (`hi << 64 | lo`), ready to XOR into a
/// `Position::threat32_key128`-shaped key.
///
/// # Panics
/// Panics if `shuffle > THREAT32_SHUFFLE_MAX`.
#[inline(always)]
pub const fn threat32_shuffle_salt(shuffle: usize) -> u128 {
    let (lo, hi) = THREAT32_SHUFFLE_SALTS[shuffle];
    ((hi as u128) << 64) | lo as u128
}

/// `NagisaCapValue[16]`, indexed by the reference `Piece & 15`
/// (`0` none, `1..=8` `PAWN..KING` in the reference order
/// `PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, GOLD, KING`, `9..=14` the
/// promoted `PAWN..ROOK`, `15` unused).
const THREAT32_CAP_VALUE: [i32; 16] = [
    0, 90, 315, 405, 495, 855, 990, 683, 15000, 263, 312, 376, 573, 945, 1395, 0,
];

/// `NagisaPromoGain[8]`, indexed by the reference `Piece & 7` of the
/// (unpromoted) moving piece: pawn 173, lance 72, knight 40, silver 38, all
/// others 0.
const THREAT32_PROMO_GAIN: [i32; 8] = [0, 173, 72, 40, 38, 0, 0, 0];

/// Reference `PieceType` (`1..=8`) of `kind`.
const fn ref_piece_type(kind: PieceKind) -> usize {
    match kind {
        PieceKind::Pawn => 1,
        PieceKind::Lance => 2,
        PieceKind::Knight => 3,
        PieceKind::Silver => 4,
        PieceKind::Bishop => 5,
        PieceKind::Rook => 6,
        PieceKind::Gold => 7,
        PieceKind::King => 8,
    }
}

/// threat32's capture value of an **unpromoted** `kind`
/// (`NagisaCapValue[kind]`): pawn 90, lance 315, knight 405, silver 495,
/// gold 683, bishop 855, rook 990, king 15000. For a board piece that may be
/// promoted use [`threat32_piece_value`].
#[inline(always)]
pub const fn threat32_capture_value(kind: PieceKind) -> i32 {
    THREAT32_CAP_VALUE[ref_piece_type(kind)]
}

/// threat32's capture value of a board `piece`, promoted ones included
/// (`NagisaCapValue[piece & 15]`): promoted pawn 263, lance 312, knight 376,
/// silver 573, horse 945, dragon 1395. A promoted gold / king does not exist
/// and maps to the unpromoted value.
#[inline(always)]
pub const fn threat32_piece_value(piece: Piece) -> i32 {
    let t = ref_piece_type(piece.kind);
    if piece.promoted && t <= 6 {
        THREAT32_CAP_VALUE[t + 8]
    } else {
        THREAT32_CAP_VALUE[t]
    }
}

/// threat32's promotion gain of an unpromoted `kind`
/// (`NagisaPromoGain[kind & 7]`): pawn 173, lance 72, knight 40, silver 38;
/// bishop, rook, gold and king 0.
#[inline(always)]
pub const fn threat32_promo_gain(kind: PieceKind) -> i32 {
    THREAT32_PROMO_GAIN[ref_piece_type(kind) & 7]
}

/// threat32's capture value from a `Board::threat_codes` byte (`0` empty, `1..=14` / `17..=30`).
#[inline(always)]
pub const fn threat32_code_value(code: u8) -> i32 {
    THREAT32_CAP_VALUE[(code & 15) as usize]
}

/// threat32's promotion gain from an unpromoted `Board::threat_codes` byte.
#[inline(always)]
pub const fn threat32_code_promo_gain(code: u8) -> i32 {
    THREAT32_PROMO_GAIN[(code & 7) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;

    const ALL: [PieceKind; 8] = [
        PieceKind::Pawn,
        PieceKind::Lance,
        PieceKind::Knight,
        PieceKind::Silver,
        PieceKind::Gold,
        PieceKind::Bishop,
        PieceKind::Rook,
        PieceKind::King,
    ];

    /// FNV-1a (64-bit) over the little-endian bytes of `lo[0], hi[0], lo[1],
    /// ...`, the digest `nagisa_shuffle_salts.h` pins as `ShuffleSaltsFnv1a64`.
    #[test]
    fn salts_match_the_reference_digest() {
        let mut h: u64 = 0xcbf29ce484222325;
        for (lo, hi) in THREAT32_SHUFFLE_SALTS {
            for b in lo.to_le_bytes().into_iter().chain(hi.to_le_bytes()) {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        assert_eq!(h, 0xf13127bbe5599dac);
    }

    #[test]
    fn salts_keep_the_side_bit_and_entry_zero_is_identity() {
        assert_eq!(threat32_shuffle_salt(0), 0);
        for (i, (lo, hi)) in THREAT32_SHUFFLE_SALTS.into_iter().enumerate() {
            assert_eq!(lo & 1, 0, "salt {i} would flip the side-to-move bit");
            let s = threat32_shuffle_salt(i);
            assert_eq!(s as u64, lo);
            assert_eq!((s >> 64) as u64, hi);
        }
    }

    #[test]
    fn capture_values_match_the_reference_table() {
        let want = [90, 315, 405, 495, 683, 855, 990, 15000];
        for (kind, v) in ALL.into_iter().zip(want) {
            assert_eq!(threat32_capture_value(kind), v, "{kind:?}");
            assert_eq!(
                threat32_piece_value(Piece::new(kind, Color::White)),
                v,
                "{kind:?}"
            );
        }
        let promoted = [
            (PieceKind::Pawn, 263),
            (PieceKind::Lance, 312),
            (PieceKind::Knight, 376),
            (PieceKind::Silver, 573),
            (PieceKind::Bishop, 945),
            (PieceKind::Rook, 1395),
        ];
        for (kind, v) in promoted {
            let p = Piece::promoted(kind, Color::Black).unwrap();
            assert_eq!(threat32_piece_value(p), v, "+{kind:?}");
        }
    }

    #[test]
    fn promo_gains_match_the_reference_table() {
        let want = [173, 72, 40, 38, 0, 0, 0, 0];
        for (kind, v) in ALL.into_iter().zip(want) {
            assert_eq!(threat32_promo_gain(kind), v, "{kind:?}");
        }
    }
}
