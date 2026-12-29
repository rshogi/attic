//! Ports of the reference's standalone `tests/nagisa_tt/nagisa_tt_test.cpp`,
//! run against one bare [`Cluster`], plus checks on the 128-bit key split.

use super::*;
use crate::tt::mul_hi64;

const UPPER: Bound = Bound::Upper;
const LOWER: Bound = Bound::Lower;
const EXACT: Bound = Bound::Exact;

/// The reference's `write(e, key, value, proven, pv, bound, depth, move16,
/// eval, generation)`, argument for argument, on entry `i`.
#[allow(clippy::too_many_arguments)]
fn write(
    c: &Cluster,
    i: usize,
    key: u64,
    value: Value,
    proven: bool,
    pv: bool,
    bound: Bound,
    depth: Depth,
    move16: u16,
    eval: Value,
    generation: u8,
) {
    c.save(
        i, key, value, pv, bound, depth, move16, eval, generation, proven,
    );
}

fn probe_all(c: &Cluster, key: u64, generation: u8) -> (bool, TTData, usize) {
    c.probe(key, generation, |_| true)
}

fn raw(c: &Cluster, i: usize) -> i16 {
    c.entry[i].value16.load(REL)
}

#[test]
fn layout() {
    assert_eq!(size_of::<TTEntry>(), 16);
    assert_eq!(size_of::<Cluster>(), 64);
    assert_eq!(align_of::<Cluster>(), 64);
    assert_eq!(CLUSTER_SIZE, 4);
}

#[test]
fn empty_probe() {
    let c = Cluster::default();
    let (hit, data, index) = probe_all(&c, 0x1234_5678_9abc_def1, 0);
    assert!(!hit);
    assert_eq!(index, 0);
    assert_eq!(data, TTData::none());
}

#[test]
fn roundtrip() {
    let c = Cluster::default();
    let k = 0xfedc_ba98_7654_3211;
    write(&c, 2, k, -1234, false, true, LOWER, 17, 0x1234, 77, 5);
    let (hit, d, index) = probe_all(&c, k, 5);
    assert!(hit);
    assert_eq!(index, 2);
    assert_eq!((d.value, d.eval, d.depth), (-1234, 77, 17));
    assert_eq!(
        (d.bound, d.is_pv, d.move16, d.proven),
        (LOWER, true, 0x1234, false)
    );

    // Qsearch / unsearched depths still occupy the entry.
    write(&c, 3, k ^ 2, 5, false, false, UPPER, -2, 0, 5, 5);
    assert!(c.entry[3].is_occupied());
    assert!(probe_all(&c, k ^ 2, 5).0);
}

#[test]
fn full_key() {
    let c = Cluster::default();
    // Same low 21 bits (the default layout's tag), different high bits.
    let (a, b) = (0x0000_0000_0015_5555, 0x7000_0000_0015_5555);
    write(&c, 0, a, 100, false, false, EXACT, 8, 0x11, 0, 0);
    assert!(probe_all(&c, a, 0).0);
    assert!(!probe_all(&c, b, 0).0);
    write(&c, 1, b, -100, false, false, EXACT, 8, 0x22, 0, 0);
    let (ra, rb) = (probe_all(&c, a, 0), probe_all(&c, b, 0));
    assert!(ra.0 && rb.0);
    assert_eq!((ra.1.value, rb.1.value), (100, -100));
}

#[test]
fn sentinels() {
    assert_eq!(encode_value(PROVEN_WIN_VALUE, true), RAW_PROVEN_WIN);
    assert_eq!(encode_value(PROVEN_LOSS_VALUE, true), RAW_PROVEN_LOSS);
    assert_eq!(encode_value(PROVEN_WIN_VALUE, false), 0x7cff);
    assert_eq!(encode_value(PROVEN_LOSS_VALUE, false), -32000); // 0x8300
    assert_eq!(encode_value(31990, true), 31990);
    assert_eq!(decode_value(RAW_PROVEN_WIN), PROVEN_WIN_VALUE);
    assert_eq!(decode_value(RAW_PROVEN_LOSS), PROVEN_LOSS_VALUE);

    let c = Cluster::default();
    let k = 0x1111_2222_3333_4441;
    write(
        &c,
        0,
        k,
        PROVEN_WIN_VALUE,
        true,
        false,
        EXACT,
        3,
        0x2a,
        0,
        0,
    );
    let (hit, d, _) = probe_all(&c, k, 0);
    assert!(hit && d.proven);
    assert_eq!(d.value, PROVEN_WIN_VALUE);
    assert_eq!(raw(&c, 0), RAW_PROVEN_WIN);

    write(
        &c,
        1,
        k ^ 0x100,
        PROVEN_WIN_VALUE,
        false,
        false,
        EXACT,
        3,
        0x2a,
        0,
        0,
    );
    let (hit, d, _) = probe_all(&c, k ^ 0x100, 0);
    assert!(hit && !d.proven);
    assert_eq!(d.value, PROVEN_WIN_VALUE);

    write(
        &c,
        2,
        k ^ 0x200,
        PROVEN_LOSS_VALUE,
        true,
        false,
        EXACT,
        1,
        0,
        0,
        0,
    );
    let (hit, d, _) = probe_all(&c, k ^ 0x200, 0);
    assert!(hit && d.proven);
    assert_eq!(d.value, PROVEN_LOSS_VALUE);
    assert_eq!(raw(&c, 2), RAW_PROVEN_LOSS);
}

#[test]
fn proven_kept() {
    let c = Cluster::default();
    let k = 0x0abc_0abc_0abc_0abd;
    write(
        &c,
        0,
        k,
        PROVEN_WIN_VALUE,
        true,
        false,
        EXACT,
        2,
        0x77,
        0,
        0,
    );
    // A deeper ordinary result for the same key does not erase the proof.
    write(&c, 0, k, 250, false, true, EXACT, 30, 0x55, 10, 0);
    let d = probe_all(&c, k, 0).1;
    assert!(d.proven);
    assert_eq!((d.value, d.move16, d.depth), (PROVEN_WIN_VALUE, 0x77, 2));
    // Nor does a newer generation.
    write(&c, 0, k, 250, false, true, EXACT, 30, 0x55, 10, 7);
    assert!(probe_all(&c, k, 7).1.proven);
    // Nor a new proof of the same key.
    write(
        &c,
        0,
        k,
        PROVEN_LOSS_VALUE,
        true,
        false,
        EXACT,
        4,
        0x11,
        0,
        7,
    );
    let d = probe_all(&c, k, 7).1;
    assert!(d.proven);
    assert_eq!((d.value, d.move16, d.depth), (PROVEN_WIN_VALUE, 0x77, 2));
    // A different key replaces it.
    write(&c, 0, k ^ 0x40, 12, false, false, UPPER, 1, 0, 0, 7);
    assert!(!probe_all(&c, k, 7).0);
    // A proof replaces a deep ordinary entry of the same key.
    write(&c, 0, k, 500, false, false, LOWER, 40, 0x99, 0, 7);
    write(
        &c,
        0,
        k,
        PROVEN_WIN_VALUE,
        true,
        false,
        EXACT,
        1,
        0x33,
        0,
        7,
    );
    let d = probe_all(&c, k, 7).1;
    assert!(d.proven);
    assert_eq!((d.depth, d.move16), (1, 0x33));
}

#[test]
fn write_rule() {
    let c = Cluster::default();
    let k = 0x5555_aaaa_5555_aaab;
    write(&c, 0, k, 300, false, false, LOWER, 20, 0x10, 1, 3);
    // Shallow non-exact same-key same-generation: data kept, move updated.
    write(&c, 0, k, -50, false, false, UPPER, 2, 0x20, 2, 3);
    let d = probe_all(&c, k, 3).1;
    assert_eq!(
        (d.value, d.depth, d.bound, d.move16),
        (300, 20, LOWER, 0x20)
    );
    // A zero move does not clear the stored move.
    write(&c, 0, k, -50, false, false, UPPER, 2, 0, 2, 3);
    assert_eq!(probe_all(&c, k, 3).1.move16, 0x20);
    // Replaced when depth − DEPTH_NONE + 2·pv > depth8 − 4: 16 + 3 + 2 > 23 − 4.
    write(&c, 0, k, 60, false, true, UPPER, 16, 0, 3, 3);
    let d = probe_all(&c, k, 3).1;
    assert_eq!((d.value, d.depth, d.is_pv, d.move16), (60, 16, true, 0x20));
    // Exact always replaces.
    write(&c, 0, k, 7, false, false, EXACT, 1, 0x30, 0, 3);
    let d = probe_all(&c, k, 3).1;
    assert_eq!((d.value, d.depth, d.bound), (7, 1, EXACT));
    // A newer generation always replaces.
    write(&c, 0, k, 300, false, false, LOWER, 20, 0x10, 1, 3);
    write(&c, 0, k, -9, false, false, UPPER, 1, 0, 0, 4);
    assert_eq!(probe_all(&c, k, 4).1.value, -9);
}

#[test]
fn decisive_decay() {
    let c = Cluster::default();
    let k = 0x0123_0123_0123_0123;
    write(&c, 0, k, 31900, false, false, LOWER, 20, 0x10, 0, 1); // decisive, not proven
    write(&c, 0, k, 0, false, false, UPPER, 1, 0, 0, 1); // refused
    assert_eq!(probe_all(&c, k, 1).1.depth, 19);
    write(&c, 0, k, 100, false, false, LOWER, 20, 0x10, 0, 1); // not decisive
    write(&c, 0, k, 0, false, false, UPPER, 1, 0, 0, 1);
    assert_eq!(probe_all(&c, k, 1).1.depth, 20);
}

#[test]
fn replacement() {
    let generation = 9;
    let c = Cluster::default();
    write(&c, 0, 0x101, 0, false, false, EXACT, 10, 0, 0, generation);
    write(&c, 1, 0x203, 0, false, false, EXACT, 4, 0, 0, generation);
    write(&c, 2, 0x305, 0, false, false, EXACT, 12, 0, 0, generation);
    write(&c, 3, 0x407, 0, false, false, EXACT, 9, 0, 0, generation);
    assert_eq!(probe_all(&c, 0x999, generation).2, 1, "shallowest");
    // Entry 2 written two generations ago: 15 − 16 = −1 < 7 (entry 1).
    write(
        &c,
        2,
        0x305,
        0,
        false,
        false,
        EXACT,
        12,
        0,
        0,
        generation - 2,
    );
    assert_eq!(probe_all(&c, 0x999, generation).2, 2);

    // A proven shallow entry is protected by +32.
    let c = Cluster::default();
    write(
        &c,
        0,
        0x101,
        PROVEN_WIN_VALUE,
        true,
        false,
        EXACT,
        1,
        0,
        0,
        generation,
    );
    write(&c, 1, 0x203, 0, false, false, EXACT, 20, 0, 0, generation);
    write(&c, 2, 0x305, 0, false, false, EXACT, 21, 0, 0, generation);
    write(&c, 3, 0x407, 0, false, false, EXACT, 22, 0, 0, generation);
    assert_eq!(probe_all(&c, 0x999, generation).2, 1);

    // The bonus applies only to an occupied entry: an empty slot carrying a
    // stale proven value16 stays the preferred victim.
    let c = Cluster::default();
    write(&c, 0, 0x101, 0, false, false, EXACT, 5, 0, 0, generation);
    c.entry[1].gen_bound8.store(generation, REL);
    c.entry[1].value16.store(RAW_PROVEN_WIN, REL);
    assert!(!c.entry[1].is_occupied());
    write(&c, 2, 0x305, 0, false, false, EXACT, 1, 0, 0, generation);
    write(&c, 3, 0x407, 0, false, false, EXACT, 1, 0, 0, generation);
    assert_eq!(probe_all(&c, 0x999, generation).2, 1);

    // Empty entries tie; the lowest index wins.
    let c = Cluster::default();
    assert_eq!(probe_all(&c, 0x999, generation).2, 0);
}

#[test]
fn move_rejection() {
    let c = Cluster::default();
    let k = 0x4444_4444_4444_4445;
    write(&c, 0, k, 10, false, false, EXACT, 5, 0xbad, 0, 0);
    write(&c, 1, k, 20, false, false, EXACT, 6, 0x600d, 0, 0);
    let (hit, d, index) = c.probe(k, 0, |m| m != 0xbad);
    assert!(hit);
    assert_eq!((index, d.value, d.move16), (1, 20, 0x600d));
    assert!(!c.probe(k, 0, |_| false).0, "every candidate rejected");
}

#[test]
fn signature_zero_matches_only_an_occupied_entry() {
    // A zeroed entry stores signature 0 but is unoccupied, so a zero
    // signature misses until an entry holding it is written.
    let c = Cluster::default();
    assert!(!probe_all(&c, 0, 0).0);
    write(&c, 3, 0, 42, false, false, LOWER, 1, 0, 0, 0);
    let (hit, d, index) = probe_all(&c, 0, 0);
    assert!(hit);
    assert_eq!((index, d.value), (3, 42));
}

#[test]
fn penalize() {
    let c = Cluster::default();
    write(&c, 0, 0x77, 0, false, false, LOWER, 5, 0, 0, 0);
    c.entry[0].penalize(3);
    assert_eq!(probe_all(&c, 0x77, 0).1.depth, 2);
    c.entry[0].penalize(100);
    assert!(!c.entry[0].is_occupied());
}

#[test]
fn key_halves() {
    let key: u128 = 0xfedc_ba98_7654_3210_0123_4567_89ab_cdef;
    assert_eq!(index_half(key), 0x0123_4567_89ab_cdef);
    assert_eq!(signature_half(key), 0xfedc_ba98_7654_3210);
}

/// The reference's `cluster_index(low64, clusterCount)`, written out.
fn reference_cluster_index(key: u64, cluster_count: u64) -> u64 {
    (mul_hi64(key, cluster_count) & !1) | (key & 1)
}

#[test]
fn cluster_index_matches_reference() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    let count = tt.cluster_count() as u64;
    assert_eq!(count, 16_384, "1 MiB / 64 B");
    let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..20_000 {
        // splitmix64
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let lo = z ^ (z >> 31);
        let ci = tt.cluster_index(lo, (lo & 1) as u8) as u64;
        assert_eq!(ci, reference_cluster_index(lo, count));
        assert!(ci < count);
    }
}

#[test]
fn random_model() {
    // Random synthetic operations: a probe hit always points at an entry
    // holding the key, a written key is always present afterwards, and the
    // decoded proven flag matches the raw sentinel.
    let c = Cluster::default();
    let mut s: u64 = 777;
    let mut rng = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..200_000 {
        let key = (rng() % 16).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let generation = (rng() % 4) as u8;
        let (hit, _, index) = probe_all(&c, key, generation);
        if hit {
            assert_eq!(c.entry[index].key.load(REL), key);
        }
        let proven = rng() % 50 == 0;
        let value = if proven {
            if rng() & 1 == 1 {
                PROVEN_WIN_VALUE
            } else {
                PROVEN_LOSS_VALUE
            }
        } else {
            (rng() % 4000) as Value - 2000
        };
        write(
            &c,
            index,
            key,
            value,
            proven,
            rng() & 1 == 1,
            Bound::from_u8(rng() as u8),
            (rng() % 40) as Depth - 2,
            rng() as u16,
            (rng() % 200) as Value - 100,
            generation,
        );
        assert!(
            c.entry
                .iter()
                .any(|e| e.is_occupied() && e.key.load(REL) == key)
        );
        assert_eq!(c.entry[index].read().proven, is_proven_raw(raw(&c, index)));
    }
}
