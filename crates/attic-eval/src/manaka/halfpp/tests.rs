//! The tables against the main table they are built from, and the kernels against a reference that adds the
//! same halves one at a time in the order each kernel adds them.

use super::blend_lists::totals_scalar;
use super::split::find_avx2;
use super::*;
use crate::manaka::reader::half_to_f32;
use crate::tokens::MAX_ACTIVE_FEATURES;

/// The main table of a random file: finite halves, so that a read of the wrong row is a different
/// number, laid out as `PairTable::from_le_bytes` lays it out (each row, then the row of its turn to the
/// other frame).
fn table() -> Vec<u16> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let file: Vec<u16> = (0..PAIR_ROWS * PAIR)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // A half in [-2, 2): the sign, an exponent from 0b01110 to 0b10000, any mantissa.
            let bits = (state >> 33) as u16;
            (bits & 0x83FF) | ((14 + (bits >> 10) % 3) << 10)
        })
        .collect();
    let mut halves = vec![0u16; PAIR_ROWS * ROW];
    let mut row = 0;
    for lo in 0..TOKENS as FeatureIndex {
        for hi in lo + 1..TOKENS as FeatureIndex {
            let turned = pair_row(other_frame(lo), other_frame(hi)) * PAIR;
            halves[row * ROW..row * ROW + PAIR]
                .copy_from_slice(&file[row * PAIR..(row + 1) * PAIR]);
            halves[row * ROW + PAIR..(row + 1) * ROW].copy_from_slice(&file[turned..turned + PAIR]);
            row += 1;
        }
    }
    halves
}

/// The blocks `quad` would hold of this table, for the reference.
fn quad_of(halves: &[u16]) -> Vec<u16> {
    let mut quad = vec![0u16; PAIR_ROWS * 2 * ROW];
    let mut row = 0;
    for lo in 0..TOKENS as FeatureIndex {
        for hi in lo + 1..TOKENS as FeatureIndex {
            let reflected = pair_row(mirror_row(lo), mirror_row(hi)) * ROW;
            quad[row * 2 * ROW..row * 2 * ROW + ROW]
                .copy_from_slice(&halves[row * ROW..(row + 1) * ROW]);
            quad[row * 2 * ROW + ROW..(row + 1) * 2 * ROW]
                .copy_from_slice(&halves[reflected..reflected + ROW]);
            row += 1;
        }
    }
    quad
}

/// The totals a frame that reads every pair but those of the other side's gets, from the blocks of
/// `quad`, added in the order the kernel adds them.
fn reference(
    quad: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    let wt = usize::from(is_white(token));
    let lines = folded.map(|f| usize::from(f) * ROW);
    let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
    let (mut same_even, mut same_odd) = ([0.0f32; PAIR], [0.0f32; PAIR]);
    let (mut opposite, mut alike) = (0, 0);
    for &other in others {
        let row = pair_row(token, other) * 2 * ROW;
        if is_white(other) == is_white(token) {
            // Both pieces are the same side's, so the frame of the other side skips the pair.
            let total = if alike % 2 == 0 {
                &mut same_even
            } else {
                &mut same_odd
            };
            alike += 1;
            for channel in 0..PAIR {
                total[channel] += half_to_f32(quad[row + lines[wt] + wt * PAIR + channel]).unwrap();
            }
        } else {
            let total = if opposite % 2 == 0 {
                &mut even
            } else {
                &mut odd
            };
            opposite += 1;
            for slot in 0..ROW {
                total[slot] += half_to_f32(quad[row + lines[slot / PAIR] + slot]).unwrap();
            }
        }
    }
    let mut out: [f32; ROW] = std::array::from_fn(|slot| even[slot] + odd[slot]);
    for channel in 0..PAIR {
        out[wt * PAIR + channel] += same_even[channel] + same_odd[channel];
    }
    out
}

/// The totals of the one-loop kernel: every other adds its chunk to the frames that read the pair, in
/// the two totals in turn over all of them.
fn reference_blend(
    quad: &[u16],
    token: FeatureIndex,
    others: &[FeatureIndex],
    folded: [bool; 2],
) -> [f32; ROW] {
    let (mut even, mut odd) = ([0.0f32; ROW], [0.0f32; ROW]);
    for (i, &other) in others.iter().enumerate() {
        let total = if i % 2 == 0 { &mut even } else { &mut odd };
        let lines = folded.map(|f| usize::from(f) * ROW);
        let row = pair_row(token, other) * 2 * ROW;
        for slot in 0..ROW {
            let frame = usize::from(slot >= PAIR);
            // The frame reads the pair unless both pieces are the other frame's.
            let skipped = is_white(token) == (frame == 0) && is_white(other) == (frame == 0);
            if !skipped {
                total[slot] += half_to_f32(quad[row + lines[frame] + slot]).unwrap();
            }
        }
    }
    std::array::from_fn(|slot| even[slot] + odd[slot])
}

#[test]
fn the_tables_give_each_frame_the_pairs_it_reads_and_the_avx2_path_gives_the_same_bits() {
    let halves = table();
    let quad = quad_of(&halves);
    let lists = HalfPairs::build(&halves, HalfMode::Lists);
    let blend = HalfPairs::build(&halves, HalfMode::Blend);
    let split_tables = HalfPairs::build(&halves, HalfMode::Split);
    let mut state = 7u64;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % bound
    };
    for count in 0..=39 {
        for round in 0..60 {
            let token = next(TOKENS) as FeatureIndex;
            let mut others: Vec<FeatureIndex> = Vec::new();
            while others.len() < count {
                let other = next(TOKENS) as FeatureIndex;
                if other != token && !others.contains(&other) {
                    others.push(other);
                }
            }
            let folded = [round & 1 == 1, round & 2 == 2];
            let two_lists = reference(&quad, token, &others, folded);
            let one_loop = reference_blend(&quad, token, &others, folded);
            let plain = totals_scalar(lists.blocks(), token, &others, folded);
            let got = lists.totals(token, &others, folded);
            let blended = blend.totals(token, &others, folded);
            // The split kernel over lists built from `others` in their order holds the others of each owner
            // in the order the two-list kernel reads them, so it gives the same bits, in every frame it
            // updates.
            let split = Split::from_tokens(&others);
            for update in [[true, true], [true, false], [false, true]] {
                let got = split_tables
                    .as_split()
                    .expect("split tables")
                    .totals(token, &split, folded, update);
                for slot in 0..ROW {
                    if update[slot / PAIR] {
                        assert_eq!(
                            got[slot].to_bits(),
                            two_lists[slot].to_bits(),
                            "split {update:?}, slot {slot}, {count} others"
                        );
                    }
                }
            }
            for slot in 0..ROW {
                assert_eq!(
                    plain[slot].to_bits(),
                    two_lists[slot].to_bits(),
                    "scalar, slot {slot}, {count} others"
                );
                assert_eq!(
                    got[slot].to_bits(),
                    two_lists[slot].to_bits(),
                    "two lists, slot {slot}, {count} others"
                );
                assert_eq!(
                    blended[slot].to_bits(),
                    one_loop[slot].to_bits(),
                    "one loop, slot {slot}, {count} others"
                );
            }
        }
    }
}

/// `find_avx2` is `iter().position` over the first `len` entries, whatever the entries after them hold.
#[test]
fn the_list_search_finds_what_position_finds_and_nothing_past_the_length() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |n: u64| {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) % n
    };
    for _ in 0..20_000 {
        let mut list = [0u16; MAX_ACTIVE_FEATURES];
        // Few distinct values, so that a key is often present, often twice, and often only past `len`.
        for entry in &mut list {
            *entry = next(48) as u16;
        }
        let len = next(MAX_ACTIVE_FEATURES as u64 + 1) as usize;
        let key = next(48) as u16;
        let want = list[..len].iter().position(|&entry| entry == key);
        // SAFETY: the module is compiled only for an AVX2 build.
        let got = unsafe { find_avx2(&list, len, key) };
        assert_eq!(got, want, "len {len}, key {key}, {list:?}");
    }
}

/// The lists turn back into the tokens they were made from, as the black frame numbers them: a split
/// accumulator, which keeps no other list, reads the board from them when a king crosses the fifth file.
#[test]
fn the_lists_give_back_the_tokens_they_hold() {
    let mut state = 0x853C_49E6_748F_EA9Bu64;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % bound
    };
    for count in 0..=MAX_ACTIVE_FEATURES {
        for _ in 0..50 {
            let mut tokens: Vec<FeatureIndex> = Vec::new();
            while tokens.len() < count {
                let token = next(TOKENS) as FeatureIndex;
                if !tokens.contains(&token) {
                    tokens.push(token);
                }
            }
            let mut got = Split::from_tokens(&tokens)
                .black_tokens()
                .as_slice()
                .to_vec();
            got.sort_unstable();
            tokens.sort_unstable();
            assert_eq!(got, tokens, "{count} tokens");
        }
    }
}
