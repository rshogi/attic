//! Tests for the threat32 table layout (`sfnn_halfkahm2_threat_1024_32_32_progress8`) through the public API:
//! the 128-bit-key `*_threat32` methods, proven sentinels, and the threat32
//! counterparts of the layout-dependent tests in `tt_basic.rs`.
//!
//! # Addressing model
//!
//! With `resize(1)` the table holds `1 MiB / 64 = 2¹⁴` clusters, so the low 64
//! bits of a key choose `mul_hi64(lo, 16384) = lo >> 50` (bit 0 then replaced
//! by the side to move), and the high 64 bits are the stored signature.
//! [`key`] builds a key in cluster `c` for `side` with signature `sig`.

#![cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]

use std::sync::Arc;

use attic_storage::{
    Bound, DEPTH_NONE, THREAT32_PROVEN_LOSS_VALUE, THREAT32_PROVEN_WIN_VALUE, TTData,
    TranspositionTable, VALUE_NONE,
};

const WIN: i32 = THREAT32_PROVEN_WIN_VALUE;
const LOSS: i32 = THREAT32_PROVEN_LOSS_VALUE;

/// A 128-bit key whose low half lands in cluster `(c & !1) | side`, with bit 0
/// equal to `side`, and whose high half is `sig`. Requires `c < 2¹⁴`.
fn key(c: u64, side: u8, sig: u64) -> u128 {
    assert!(c < (1 << 14));
    let lo = (c << 50) | side as u64;
    (sig as u128) << 64 | lo as u128
}

fn any(_: u16) -> bool {
    true
}

fn sized() -> TranspositionTable {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    tt
}

/// Probe `k` and store through the returned writer at the current generation.
#[allow(clippy::too_many_arguments)]
fn store(
    tt: &TranspositionTable,
    k: u128,
    side: u8,
    value: i32,
    proven: bool,
    pv: bool,
    bound: Bound,
    depth: i32,
    mv: u16,
    eval: i32,
) {
    let generation = tt.generation();
    let (_, _, w) = tt.probe_threat32(k, side, any);
    w.write_threat32(k, value, pv, bound, depth, mv, eval, generation, proven);
}

fn plain(tt: &TranspositionTable, k: u128, side: u8, depth: i32, mv: u16) {
    store(tt, k, side, 0, false, false, Bound::Lower, depth, mv, 0);
}

fn hit(tt: &TranspositionTable, k: u128, side: u8) -> bool {
    tt.probe_threat32(k, side, any).0
}

fn miss_sentinel() -> TTData {
    TTData {
        move16: 0,
        value: VALUE_NONE,
        eval: VALUE_NONE,
        depth: DEPTH_NONE,
        bound: Bound::None,
        is_pv: false,
        proven: false,
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn sizes_by_the_64_byte_cluster() {
    let mut tt = TranspositionTable::new();
    tt.resize(1);
    assert_eq!(tt.cluster_count(), 16_384);
    tt.resize(8);
    assert_eq!(tt.cluster_count(), 8 * 16_384);
}

#[test]
#[cfg_attr(miri, ignore)]
fn store_probe_round_trip_every_field() {
    let tt = sized();
    let k = key(100, 1, 0xdead_beef_0000_1234);

    let (found, data, w) = tt.probe_threat32(k, 1, any);
    assert!(!found);
    assert_eq!(data, miss_sentinel());
    w.write_threat32(k, -321, true, Bound::Lower, 17, 0x0abc, -654, 0, false);

    let (found, d, _) = tt.probe_threat32(k, 1, any);
    assert!(found);
    assert_eq!((d.value, d.eval, d.depth), (-321, -654, 17));
    assert_eq!(
        (d.bound, d.is_pv, d.move16, d.proven),
        (Bound::Lower, true, 0x0abc, false)
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn low_half_indexes_high_half_signs() {
    let tt = sized();
    let a = key(42, 0, 0xaaaa_aaaa_aaaa_aaaa);
    store(&tt, a, 0, 77, false, false, Bound::Exact, 8, 0x11, 0);
    assert!(hit(&tt, a, 0));

    // Same cluster, different signature.
    assert!(!hit(&tt, key(42, 0, 0x5555_5555_5555_5555), 0));
    // Same signature, different cluster.
    assert!(!hit(&tt, key(44, 0, 0xaaaa_aaaa_aaaa_aaaa), 0));
    // The opposite side lands in the other cluster of the pair.
    assert!(!hit(&tt, a, 1));
    // Low bits below the cluster index change neither the cluster nor the
    // signature: the same entry is read.
    let (found, d, _) = tt.probe_threat32(a | 0x3fe, 0, any);
    assert!(found);
    assert_eq!(d.value, 77);
}

#[test]
#[cfg_attr(miri, ignore)]
fn signature_is_the_full_high_half() {
    // The counterpart of `tags_are_the_low_21_key_bits`: every signature bit
    // matters.
    let tt = sized();
    let sig = 0x0123_4567_89ab_cdef;
    let k = key(400, 0, sig);
    store(&tt, k, 0, 9, false, false, Bound::Lower, 6, 0, 9);
    for bit in [0, 16, 20, 21, 40, 63] {
        assert!(!hit(&tt, key(400, 0, sig ^ 1 << bit), 0), "bit {bit}");
    }
    assert!(hit(&tt, k, 0));
}

#[test]
#[cfg_attr(miri, ignore)]
fn u64_api_is_the_widened_128_bit_key() {
    let tt = sized();
    let k64: u64 = (300 << 50) | 0x00ab_cdef_1234_5670;
    let k128 = (k64 as u128) << 64 | k64 as u128;

    let generation = tt.generation();
    let (_, _, w) = tt.probe(k64, 0, any);
    w.write(k64, 5, false, Bound::Upper, 4, 0x42, 6, generation);
    let (found, d, _) = tt.probe_threat32(k128, 0, any);
    assert!(found);
    assert_eq!((d.value, d.move16, d.proven), (5, 0x42, false));

    // The default layout's 21-bit tag is no longer a collision.
    assert!(!tt.probe(k64 ^ 1 << 21, 0, any).0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn replacement_evicts_lowest_priority_of_four() {
    // Four entries per cluster, all at generation 0: priority == depth8.
    //   sig 1 depth 10 (13), sig 2 depth 5 (8) ← lowest, sig 3 depth 20 (23),
    //   sig 4 depth 7 (10).
    let tt = sized();
    let (c, side) = (100, 0);
    for (sig, depth) in [(1, 10), (2, 5), (3, 20), (4, 7)] {
        plain(&tt, key(c, side, sig), side, depth, sig as u16);
    }
    for sig in 1..=4 {
        assert!(hit(&tt, key(c, side, sig), side), "sig {sig}");
    }

    plain(&tt, key(c, side, 5), side, 1, 5);
    assert!(!hit(&tt, key(c, side, 2), side), "sig 2 evicted");
    for sig in [1, 3, 4, 5] {
        assert!(hit(&tt, key(c, side, sig), side), "sig {sig} kept");
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn generation_aging_lowers_replacement_priority() {
    //   P: depth 20 at gen 0 → 23 − 8·3 = −1 ← lowest at generation 3
    //   Q, R, S: depths 3, 8, 6 at gen 3 → 6, 11, 9
    let tt = sized();
    let (c, side) = (200, 1);
    plain(&tt, key(c, side, 1), side, 20, 1);
    for _ in 0..3 {
        tt.new_search();
    }
    for (sig, depth) in [(2, 3), (3, 8), (4, 6)] {
        plain(&tt, key(c, side, sig), side, depth, sig as u16);
    }
    plain(&tt, key(c, side, 5), side, 1, 5);
    assert!(!hit(&tt, key(c, side, 1), side), "aged deep entry evicted");
    for sig in 2..=5 {
        assert!(hit(&tt, key(c, side, sig), side));
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn proven_sentinels_round_trip_and_plain_values_do_not() {
    let tt = sized();
    let (c, side) = (500, 0);
    store(
        &tt,
        key(c, side, 1),
        side,
        WIN,
        true,
        false,
        Bound::Exact,
        1,
        0x7,
        0,
    );
    store(
        &tt,
        key(c, side, 2),
        side,
        LOSS,
        true,
        false,
        Bound::Exact,
        1,
        0,
        0,
    );
    store(
        &tt,
        key(c, side, 3),
        side,
        WIN,
        false,
        false,
        Bound::Exact,
        1,
        0x7,
        0,
    );
    store(
        &tt,
        key(c, side, 4),
        side,
        31990,
        true,
        false,
        Bound::Exact,
        1,
        0x7,
        0,
    );

    let read = |sig| tt.probe_threat32(key(c, side, sig), side, any).1;
    assert_eq!((read(1).value, read(1).proven), (WIN, true));
    assert_eq!((read(2).value, read(2).proven), (LOSS, true));
    assert_eq!((read(3).value, read(3).proven), (WIN, false));
    assert_eq!((read(4).value, read(4).proven), (31990, false));
}

#[test]
#[cfg_attr(miri, ignore)]
fn proven_entry_ignores_every_later_same_key_write() {
    let tt = sized();
    let k = key(600, 1, 0x0abc);
    store(&tt, k, 1, WIN, true, false, Bound::Exact, 2, 0x77, 0);
    store(&tt, k, 1, 250, false, true, Bound::Exact, 30, 0x55, 10);
    tt.new_search();
    store(&tt, k, 1, 250, false, true, Bound::Exact, 30, 0x55, 10);
    store(&tt, k, 1, LOSS, true, false, Bound::Exact, 4, 0x11, 0);

    let (_, d, slot) = tt.locate_threat32(k, 1, any);
    assert!(d.proven);
    assert_eq!((d.value, d.move16, d.depth), (WIN, 0x77, 2));

    // `penalize` takes no key and still applies.
    tt.penalize_at(slot, 1);
    assert_eq!(tt.probe_threat32(k, 1, any).1.depth, 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn proof_replaces_a_deep_ordinary_same_key_entry() {
    let tt = sized();
    let k = key(610, 0, 0x99);
    store(&tt, k, 0, 500, false, false, Bound::Lower, 40, 0x99, 0);
    let (found, _, slot) = tt.locate_threat32(k, 0, any);
    assert!(found);
    tt.write_at_threat32(
        slot,
        k,
        WIN,
        false,
        Bound::Exact,
        1,
        0x33,
        0,
        tt.generation(),
        true,
    );
    let d = tt.probe_threat32(k, 0, any).1;
    assert!(d.proven);
    assert_eq!((d.depth, d.move16), (1, 0x33));
}

#[test]
#[cfg_attr(miri, ignore)]
fn occupied_proven_entry_is_protected_from_eviction() {
    let tt = sized();
    let (c, side) = (700, 0);
    store(
        &tt,
        key(c, side, 1),
        side,
        WIN,
        true,
        false,
        Bound::Exact,
        1,
        0,
        0,
    );
    for (sig, depth) in [(2, 20), (3, 21), (4, 22)] {
        plain(&tt, key(c, side, sig), side, depth, 0);
    }
    plain(&tt, key(c, side, 5), side, 1, 0);
    assert!(hit(&tt, key(c, side, 1), side), "proof kept (4 + 32)");
    assert!(
        !hit(&tt, key(c, side, 2), side),
        "shallowest plain entry evicted"
    );
}

#[test]
#[cfg_attr(miri, ignore)]
fn move_that_does_not_rebuild_skips_to_a_later_entry() {
    let tt = sized();
    let k = key(800, 1, 0x77);
    let generation = tt.generation();
    let not_0111 = |m: u16| m != 0x0111;
    store(&tt, k, 1, 11, false, false, Bound::Lower, 10, 0x0111, 0);

    let (found, data, w) = tt.probe_threat32(k, 1, not_0111);
    assert!(!found);
    assert_eq!(data, miss_sentinel());
    w.write_threat32(k, 22, false, Bound::Lower, 4, 0x0222, 0, generation, false);

    let (found, d, _) = tt.probe_threat32(k, 1, not_0111);
    assert!(found);
    assert_eq!((d.value, d.move16), (22, 0x0222));
    let (found, d, _) = tt.probe_threat32(k, 1, any);
    assert!(found);
    assert_eq!((d.value, d.move16), (11, 0x0111));
    assert!(!tt.probe_threat32(k, 1, |_| false).0);
}

#[test]
#[cfg_attr(miri, ignore)]
fn hashfull_counts_four_entries_per_cluster() {
    let tt = sized();
    for c in (0..1000u64).step_by(2) {
        for side in 0..2u8 {
            for sig in 1..=4 {
                plain(&tt, key(c, side, sig), side, 1, 0);
            }
        }
    }
    // Clusters 0..1000 are exactly the 500 pairs written, each full.
    assert_eq!(tt.hashfull(0), 1000);
}

#[test]
fn prefetch_on_an_unsized_table_is_a_no_op() {
    let tt = TranspositionTable::new();
    tt.prefetch_threat32(u128::MAX, 1);
    let tt = sized();
    tt.prefetch_threat32(u128::MAX, 1);
}

#[test]
#[cfg_attr(miri, ignore)]
fn concurrent_writers_and_readers_stay_in_bounds() {
    let tt = Arc::new(sized());
    let handles: Vec<_> = (0..4u64)
        .map(|t| {
            let tt = Arc::clone(&tt);
            std::thread::spawn(move || {
                let mut x = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(t + 1);
                for i in 0..20_000u64 {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let side = (x & 1) as u8;
                    let k = (x as u128) << 64 | (x.rotate_left(17) & !1 | side as u64) as u128;
                    let (found, d, w) = tt.probe_threat32(k, side, any);
                    if found {
                        assert!(d.depth > DEPTH_NONE);
                    }
                    let proven = i % 97 == 0;
                    let v = if proven {
                        WIN
                    } else {
                        (x % 2000) as i32 - 1000
                    };
                    w.write_threat32(
                        k,
                        v,
                        false,
                        Bound::Lower,
                        (x % 30) as i32,
                        x as u16,
                        0,
                        tt.generation(),
                        proven,
                    );
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert!(tt.hashfull(31) > 0);
}

#[test]
fn cluster_marks_survive_delayed_writes_and_clear() {
    let mut tt = sized();
    let k = key(2, 0, 0);
    let neighbor = key(4, 0, 77);
    for threads in [1, 2, 1] {
        tt.clear_with_threads(threads, |_| {});
        let (found, _, w) = tt.probe_threat32(k, 0, any);
        assert!(!found);
        plain(&tt, neighbor, 0, 4, 1);
        w.write_threat32(k, 42, false, Bound::Exact, 8, 1, 17, tt.generation(), false);
        assert!(hit(&tt, k, 0) && hit(&tt, neighbor, 0));
        tt.clear();
        assert!(!hit(&tt, k, 0) && !hit(&tt, neighbor, 0));
    }
}
