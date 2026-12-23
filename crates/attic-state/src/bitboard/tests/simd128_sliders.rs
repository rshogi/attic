use super::*;

/// On WebAssembly SIMD128 the rank and diagonal kernels are the `v128`
/// ones; the two-lane forms every other target runs must agree with them
/// bit for bit.
#[test]
fn simd128_sliders_match_the_lane_forms() {
    let mut state: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
    let mut rng = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state & BOARD_MASK
    };
    let mut occs = sample_occupancies();
    for _ in 0..20_000 {
        occs.push(rng());
    }
    for occ in occs {
        let occ_bb = Bitboard::from_raw(occ);
        for from in all_squares() {
            let s = from.index() as usize;
            assert_eq!(
                rook_rank(s, occ_bb),
                rook_rank_lanes(occ_bb, QUGIY_ROOK_MASK[s][0].p, QUGIY_ROOK_MASK[s][1].p),
                "rook rank from {from:?} occ {occ:#x}",
            );
            assert_eq!(
                bishop_attacks(from, occ_bb),
                bishop_attacks_lanes(occ_bb, QUGIY_BISHOP_MASK[s][0].p, QUGIY_BISHOP_MASK[s][1].p),
                "bishop from {from:?} occ {occ:#x}",
            );
            assert_eq!(
                lane_byte_reverse(occ_bb.p),
                [occ_bb.p[1].swap_bytes(), occ_bb.p[0].swap_bytes()],
            );
        }
    }
}
