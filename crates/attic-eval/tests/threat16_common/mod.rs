//! Synthetic network builder and shared SFEN fixtures for `threat16` integration tests.

use attic_state::{Move, Position};

pub const TEST_SFENS: &[&str] = &[
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
    "lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
    // Promoted minors (+P, +L, +N, +S) of both sides + mirrored kings
    "k8/1+P+L+N+S4/9/4+B4/4+R4/9/4+p+l+n+s1/9/8K b 2G2S2N2L6P 1",
    "8k/1+P+L+N+S4/9/4+B4/4+R4/9/4+p+l+n+s1/9/K8 w 2G2S2N2L6P 1",
    // Entering-king bucket 9 (Black EK, stm=B) and bucket 8 (Black EK, stm=W)
    "9/2K6/1GGGG+R+B2/9/9/9/9/9/4k4 b 2S2N2L10P 1",
    "9/2K6/1GGGG+R+B2/9/9/9/9/9/4k4 w 2S2N2L10P 1",
    // Entering-king bucket 8 (White EK only, stm=B) and bucket 9 (White EK only, stm=W)
    "9/9/9/9/9/9/1gggg+r+b2/2k6/4K4 b 2s2n2l10p 1",
    "9/9/9/9/9/9/1gggg+r+b2/2k6/4K4 w 2s2n2l10p 1",
    // Mutual entering kings (bucket 10)
    "2K6/1+R+BGGGG2/9/9/9/9/9/1+r+bgggg2/6k2 b 10P10p 1",
    "2K6/1+R+BGGGG2/9/9/9/9/9/1+r+bgggg2/6k2 w 10P10p 1",
    // 27 vs 28 point ek_bonus boundary for Black
    "2K6/1+R+B+R+B4/9/9/9/9/9/9/6k2 b 7P 1",
    "2K6/1+R+B+R+B4/9/9/9/9/9/9/6k2 b 8P 1",
    // 26 vs 27 point ek_bonus boundary for White
    "2K6/9/9/9/9/9/9/1+r+b+r+b4/6k2 w 6p 1",
    "2K6/9/9/9/9/9/9/1+r+b+r+b4/6k2 w 7p 1",
    // Complex tactical midgame positions (both turns)
    "1n1g3+R1/1k2s2b1/p1pp1p1pp/1p2p1p2/7P1/2PP1P3/PP2P1P1P/1B1S1G3/LN1GK2NL b LNPgs2p 1",
    "1n1g3+R1/1k2s2b1/p1pp1p1pp/1p2p1p2/7P1/2PP1P3/PP2P1P1P/1B1S1G3/LN1GK2NL w LNPgs2p 1",
    // Sliders blocked by kings and non-kings
    "l3k3l/4r4/4P4/4K4/1B1+R1+B1r1/9/4p4/4R4/L7L b GS2N2Pgsn2p 1",
    "l3k3l/4r4/4P4/4K4/1B1+R1+B1r1/9/4p4/4R4/L7L w GS2N2Pgsn2p 1",
    // Heavy hands (all 7 piece types for both colors)
    "4k4/9/9/9/9/9/9/9/4K4 b RBG2S2N2L9Prbg2s2n2l9p 1",
    "4k4/9/9/9/9/9/9/9/4K4 w RBG2S2N2L9Prbg2s2n2l9p 1",
    // Lance file blocking/unblocking & kings on the mirror boundary
    "l7l/4k4/l3p3l/9/4P4/9/L3P3L/5K3/L7L b 2G2S2N 1",
    "l7l/5k3/l3p3l/9/4P4/9/L3P3L/4K4/L7L w 2G2S2N 1",
];

pub fn generate_legal_moves(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::new();
    pos.generate_legal_all(&mut moves);
    moves
}

fn encode_leb128_i16(vals: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &raw in vals {
        let mut v = i32::from(raw);
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0) {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    out
}

/// Builds a high-entropy synthetic network in memory (including wide 16-bit outlier rows).
pub fn build_synthetic_network() -> (Vec<u8>, Vec<u8>) {
    const FT_WIDTH: usize = 1024;
    const PIECE_ROWS: usize = 45 * (1629 + 4 * 2 * 81) + 39;
    const THREAT_ROWS: usize = 216_720;
    const NUM_BUCKETS: usize = 11;
    const VERSION: u32 = 0x7af3_2f21;
    const FT_HASH: u32 = 0xdf93_14e1;
    const FC_HASH: u32 = 0x2770_3f1d;

    let mut nn = Vec::with_capacity(330_000_000);
    let arch = b"HalfKaHmMerged+FullThreat-1024x16x64-unit";
    nn.extend_from_slice(&VERSION.to_le_bytes());
    nn.extend_from_slice(&(FT_HASH ^ FC_HASH).to_le_bytes());
    nn.extend_from_slice(&(arch.len() as u32).to_le_bytes());
    nn.extend_from_slice(arch);
    nn.extend_from_slice(&(NUM_BUCKETS as u32).to_le_bytes());
    nn.extend_from_slice(&FT_HASH.to_le_bytes());

    let bias: Vec<i16> = (0..FT_WIDTH)
        .map(|j| (((j * 11 + 5) % 81) as i16) - 10)
        .collect();
    let bias_enc = encode_leb128_i16(&bias);
    nn.extend_from_slice(b"COMPRESSED_LEB128");
    nn.extend_from_slice(&(bias_enc.len() as u32).to_le_bytes());
    nn.extend_from_slice(&bias_enc);

    let narrow_templates: Vec<Vec<u8>> = (0..32)
        .map(|k| {
            let row: Vec<i16> = (0..FT_WIDTH)
                .map(|j| (((k * 17 + j * 13 + (j ^ k) * 7) % 41) as i16) - 20)
                .collect();
            encode_leb128_i16(&row)
        })
        .collect();
    let wide_row_0 = encode_leb128_i16(
        &(0..FT_WIDTH)
            .map(|j| (((j * 19 + 3) % 401) as i16) - 200)
            .collect::<Vec<_>>(),
    );
    let wide_row_ek = encode_leb128_i16(
        &(0..FT_WIDTH)
            .map(|j| (((j * 23 + 17) % 381) as i16) - 190)
            .collect::<Vec<_>>(),
    );

    let mut piece_blob = Vec::with_capacity(PIECE_ROWS * FT_WIDTH + 8192);
    for i in 0..PIECE_ROWS {
        if i == 102_465 || i == 102_503 {
            piece_blob.extend_from_slice(&wide_row_ek);
        } else if i == 0 || i == 1234 {
            piece_blob.extend_from_slice(&wide_row_0);
        } else {
            piece_blob.extend_from_slice(&narrow_templates[(i * 7 + (i >> 6)) & 31]);
        }
    }
    nn.extend_from_slice(b"COMPRESSED_LEB128");
    nn.extend_from_slice(&(piece_blob.len() as u32).to_le_bytes());
    nn.extend_from_slice(&piece_blob);

    let threat_templates: Vec<Vec<u8>> = (0..32)
        .map(|k| {
            (0..FT_WIDTH)
                .map(|j| ((((k * 23 + j * 11 + (j ^ k) * 5) % 31) as i8) - 15) as u8)
                .collect()
        })
        .collect();
    for i in 0..THREAT_ROWS {
        nn.extend_from_slice(&threat_templates[(i * 13 + (i >> 7)) & 31]);
    }

    for b in 0..NUM_BUCKETS {
        nn.extend_from_slice(&FC_HASH.to_le_bytes());
        for j in 0..16i32 {
            let v = (b as i32 + 1) * 137 + j * 53 - 400;
            nn.extend_from_slice(&v.to_le_bytes());
        }
        for j in 0..16usize {
            for i in 0..FT_WIDTH {
                let v = (((b * 19 + j * 7 + i * 3 + (i ^ j)) % 45) as i8) - 22;
                nn.push(v as u8);
            }
        }
        for j in 0..64i32 {
            let v = (b as i32 + 1) * 97 + j * 41 - 600;
            nn.extend_from_slice(&v.to_le_bytes());
        }
        for j in 0..64usize {
            for i in 0..32usize {
                let v = (((b * 29 + j * 11 + i * 5) % 45) as i8) - 22;
                nn.push(v as u8);
            }
        }
        let b3 = (b as i32 + 1) * 313 - 1200;
        nn.extend_from_slice(&b3.to_le_bytes());
        for j in 0..160usize {
            let v = (((b * 37 + j * 13) % 51) as i8) - 25;
            nn.push(v as u8);
        }
    }

    let mut prog = Vec::with_capacity(81 * 1548 * 8);
    for i in 0..(81 * 1548) {
        let v = (((i * 37 + (i / 1548) * 13) % 257) - 128) as f64 / 1024.0;
        prog.extend_from_slice(&v.to_le_bytes());
    }

    (nn, prog)
}
