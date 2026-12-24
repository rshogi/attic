//! Every kernel against the scalar reference, on random and extreme values: the dispatched
//! ones, and on `aarch64` both dot-product variants whatever the build selected.

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::{GROUPS, PooledInput, scalar};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn range(&mut self, low: i64, high: i64) -> i64 {
        low + (self.next() % (high - low + 1) as u64) as i64
    }

    fn weights(&mut self, len: usize) -> Vec<i8> {
        (0..len).map(|_| self.range(-128, 127) as i8).collect()
    }
}

/// `ATTIC_AONLY_EXPECT_BACKEND` states which backend a run is meant to cover, so that a
/// machine without it fails instead of comparing the scalar kernels with themselves.
#[test]
fn backend_is_the_expected_one() {
    let name = super::backend_name();
    let known: &[&str] = cfg_select! {
        target_arch = "aarch64" => { &["neon-dotprod", "neon"] }
        target_arch = "x86_64" => { &["avx2", "scalar"] }
        all(target_arch = "wasm32", target_feature = "simd128") => { &["wasm-simd128"] }
        _ => { &["scalar"] }
    };
    assert!(known.contains(&name), "{name}");
    if let Ok(expected) = std::env::var("ATTIC_AONLY_EXPECT_BACKEND") {
        assert_eq!(name, expected);
    }
}

#[test]
fn update_matches_scalar() {
    let mut rng = Rng(1);
    let columns: Vec<CompactColumn> = (0..40)
        .map(|_| CompactColumn(std::array::from_fn(|_| rng.range(-128, 127) as i8)))
        .collect();
    // The two move shapes, a refresh of 40, uneven counts, and nothing at all. Sources span
    // all of `i16`, so many lanes wrap.
    let counts = [
        (1, 1),
        (2, 2),
        (0, 40),
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 2),
        (3, 3),
        (20, 20),
    ];
    for (removed, added) in counts {
        for _ in 0..20 {
            let src = Column(std::array::from_fn(|_| rng.next() as i16));
            let mut pick = |n: usize| -> Vec<&CompactColumn> {
                (0..n).map(|_| &columns[rng.next() as usize % 40]).collect()
            };
            let (removed, added) = (pick(removed), pick(added));
            let (mut want, mut got) = (Column::ZERO, Column([-1; WIDTH]));
            scalar::update(&mut want, &src, &removed, &added);
            super::update(&mut got, &src, &removed, &added);
            assert!(
                got == want,
                "{} removed, {} added",
                removed.len(),
                added.len()
            );
        }
    }
}

#[test]
fn update_wraps_and_sign_extends() {
    let removed = CompactColumn(std::array::from_fn(|i| if i % 2 == 0 { -127 } else { 127 }));
    let added = CompactColumn(std::array::from_fn(|i| if i % 2 == 0 { 127 } else { -127 }));
    let src = Column(std::array::from_fn(|i| {
        if i % 2 == 0 { i16::MAX } else { i16::MIN }
    }));
    let mut got = Column::ZERO;
    super::update(&mut got, &src, &[&removed], &[&added]);
    for (i, value) in got.0.into_iter().enumerate() {
        let want = if i % 2 == 0 {
            i16::MIN + 253
        } else {
            i16::MAX - 253
        };
        assert_eq!(value, want, "lane {i}");
    }
}

/// Pools into a buffer full of leftovers, checks it against the scalar kernel and against
/// the definition of the group list, and returns it.
fn check_pool(first: &Column, second: &Column) -> PooledInput {
    let mut want = PooledInput::default();
    scalar::pool_nnz([first, second], &mut want);
    let mut got = PooledInput {
        bytes: [0xFF; WIDTH],
        nnz: [0xFFFF; GROUPS + 8],
        nnz_len: 77,
    };
    super::pool_nnz([first, second], &mut got);
    assert!(got.bytes == want.bytes, "bytes");
    assert_eq!(got.nnz(), want.nnz(), "groups");
    let listed: Vec<u16> = (0..GROUPS as u16)
        .filter(|&g| got.bytes[4 * usize::from(g)..][..4] != [0; 4])
        .collect();
    assert_eq!(got.nnz(), listed);
    assert!(got.bytes.iter().all(|&byte| byte <= 127));
    got
}

#[test]
fn pool_matches_scalar() {
    let mut rng = Rng(2);
    for round in 0..600 {
        // From nothing positive to nearly everything.
        let low = -400 + round;
        let mut column = || {
            Column(std::array::from_fn(|_| match rng.next() % 16 {
                0 => rng.next() as i16,
                1 => [-1, 0, 1, 254, 255, 256, i16::MIN, i16::MAX][rng.next() as usize % 8],
                _ => rng.range(low, 300) as i16,
            }))
        };
        check_pool(&column(), &column());
    }
}

#[test]
fn pool_is_exact_for_every_pair_of_factors() {
    let edges = [i16::MIN, -256, -255, -1, 256, 257, 511, i16::MAX];
    let factors: Vec<i16> = (0..=255).chain(edges).collect();
    for &a in &factors {
        let column = Column(std::array::from_fn(|i| {
            if i < WIDTH / 2 {
                a
            } else {
                factors[(i - WIDTH / 2) % factors.len()]
            }
        }));
        let got = check_pool(&column, &column);
        for (i, &byte) in got.bytes[..WIDTH / 2].iter().enumerate() {
            let b = factors[i % factors.len()];
            let want = i32::from(a).clamp(0, 255) * i32::from(b).clamp(0, 255) / 512;
            assert_eq!(i32::from(byte), want, "{a} * {b}");
        }
    }
}

#[test]
fn pool_lists_boundary_groups_and_all_groups() {
    let full = Column([256; WIDTH]);
    let got = check_pool(&full, &full);
    assert_eq!(got.nnz_len, GROUPS);
    assert!(got.bytes == [127; WIDTH]);

    // One byte alone in each group, at each place in it, then the four groups together.
    let place = |columns: &mut [Column; 2], channel: usize| {
        let (half, i) = (channel / (WIDTH / 2), channel % (WIDTH / 2));
        columns[half].0[i] = 255;
        columns[half].0[i + WIDTH / 2] = 3;
    };
    let mut together = [Column::ZERO; 2];
    for group in [0, 127, 128, 255] {
        for byte in 0..4 {
            let mut alone = [Column::ZERO; 2];
            place(&mut alone, 4 * group + byte);
            assert_eq!(check_pool(&alone[0], &alone[1]).nnz(), [group as u16]);
        }
        place(&mut together, 4 * group);
        // Passes through one, two, three (odd) and four groups.
        check_pool(&together[0], &together[1]);
    }
    let got = check_pool(&together[0], &together[1]);
    assert_eq!(got.nnz(), [0, 127, 128, 255]);
    assert!(check_pool(&Column::ZERO, &Column::ZERO).nnz().is_empty());
}

fn check_sparse(weights: &[i8], bias: &[i32; HIDDEN], input: &[u8; WIDTH], nnz: &[u16]) {
    let (mut want, mut got) = ([0; HIDDEN], [1; HIDDEN]);
    scalar::dense_sparse(weights, bias, input, nnz, &mut want);
    super::dense_sparse(weights, bias, input, nnz, &mut got);
    assert_eq!(got, want, "dispatched");
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of every aarch64 target, and `dotprod` is checked.
        unsafe { super::neon::widening::dense_sparse(weights, bias, input, nnz, &mut got) };
        assert_eq!(got, want, "widening");
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { super::neon::sdot::dense_sparse(weights, bias, input, nnz, &mut got) };
            assert_eq!(got, want, "sdot");
        }
    }
}

fn check_all<const IN: usize>(weights: &[i8], bias: &[i32; HIDDEN], input: &[u8; IN]) {
    let (mut want, mut got) = ([0; HIDDEN], [1; HIDDEN]);
    scalar::dense_all(weights, bias, input, &mut want);
    super::dense_all(weights, bias, input, &mut got);
    assert_eq!(got, want, "dispatched");
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: as in `check_sparse`.
        unsafe { super::neon::widening::dense_all(weights, bias, input, &mut got) };
        assert_eq!(got, want, "widening");
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe { super::neon::sdot::dense_all(weights, bias, input, &mut got) };
            assert_eq!(got, want, "sdot");
        }
    }
}

#[test]
fn dense_matches_scalar() {
    let mut rng = Rng(3);
    // Even and odd list lengths, from none to all 256 groups.
    for count in [0, 1, 2, 3, 7, 64, 127, 128, 129, 175, 176, 177, 255, 256].repeat(8) {
        let mut input = [0; WIDTH];
        let skip = rng.next() as usize % GROUPS;
        for k in 0..count {
            let group = &mut input[4 * ((skip + k) % GROUPS)..][..4];
            group.fill_with(|| rng.range(0, 127) as u8);
            group[k % 4] = 127;
        }
        let nnz: Vec<u16> = (0..GROUPS as u16)
            .filter(|&g| input[4 * usize::from(g)..][..4] != [0; 4])
            .collect();
        assert_eq!(nnz.len(), count);
        let weights = rng.weights(WIDTH * HIDDEN);
        let bias = std::array::from_fn(|_| rng.range(-50_000, 50_000) as i32);
        check_sparse(&weights, &bias, &input, &nnz);
        check_all(&weights, &bias, &input);

        // Skipping the zero groups changes nothing.
        let (mut sparse, mut all) = ([0; HIDDEN], [0; HIDDEN]);
        super::dense_sparse(&weights, &bias, &input, &nnz, &mut sparse);
        super::dense_all(&weights, &bias, &input, &mut all);
        assert_eq!(sparse, all);

        let short: [u8; FC1_INPUTS] = std::array::from_fn(|_| rng.range(0, 127) as u8);
        check_all(&weights[..FC1_INPUTS * HIDDEN], &bias, &short);
    }
}

#[test]
fn dense_is_exact_at_the_input_bound_and_wraps() {
    let every: Vec<u16> = (0..GROUPS as u16).collect();
    for weight in [-128, 127] {
        let weights = vec![weight; WIDTH * HIDDEN];
        for bias in [0, i32::MIN + 5, i32::MAX - 5] {
            check_sparse(&weights, &[bias; HIDDEN], &[127; WIDTH], &every);
            check_all(&weights, &[bias; HIDDEN], &[127; WIDTH]);
            check_all(
                &weights[..FC1_INPUTS * HIDDEN],
                &[bias; HIDDEN],
                &[127; FC1_INPUTS],
            );
        }
    }
}

#[test]
#[should_panic(expected = "a dense layer's weights")]
fn dense_rejects_short_weights() {
    let weights = vec![0; WIDTH * HIDDEN - 1];
    super::dense_sparse(&weights, &[0; HIDDEN], &[0; WIDTH], &[], &mut [0; HIDDEN]);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn dense_rejects_a_group_past_the_input() {
    let weights = vec![0; WIDTH * HIDDEN];
    let nnz = [0, GROUPS as u16];
    super::dense_sparse(&weights, &[0; HIDDEN], &[0; WIDTH], &nnz, &mut [0; HIDDEN]);
}

#[test]
fn dot128_matches_scalar() {
    let mut rng = Rng(4);
    let check = |weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]| {
        let want = scalar::dot128(weights, input);
        assert_eq!(super::dot128(weights, input), want, "dispatched");
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: as in `check_sparse`.
            let got = unsafe { super::neon::widening::dot128(weights, input) };
            assert_eq!(got, want, "widening");
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let got = unsafe { super::neon::sdot::dot128(weights, input) };
                assert_eq!(got, want, "sdot");
            }
        }
    };
    for weight in [-128, 127] {
        check(&[weight; FC2_INPUTS], &[127; FC2_INPUTS]);
    }
    for _ in 0..500 {
        let weights = std::array::from_fn(|_| rng.range(-128, 127) as i8);
        check(&weights, &std::array::from_fn(|_| rng.range(0, 127) as u8));
    }
}

fn check_activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN]) {
    let (mut want, mut got) = ([0; FC1_INPUTS], [0xFF; FC1_INPUTS]);
    scalar::activate::<SCALE_BITS>(input, &mut want);
    super::activate::<SCALE_BITS>(input, &mut got);
    assert_eq!(got, want, "scale {SCALE_BITS}, input {input:?}");
}

/// Every value up to and past where an `i16` saturates, which takes in each clamp edge of
/// both scales, and both ends of `i32`.
#[test]
fn activate_matches_scalar() {
    let mut rng = Rng(5);
    let mut values: Vec<i32> = (-70_000..=70_000).collect();
    values.extend((0..32).flat_map(|i| [i32::MIN + i, i32::MAX - i]));
    values.extend((16..31).flat_map(|bit| [1 << bit, -(1 << bit), (1 << bit) - 1]));
    values.extend((0..4_000).map(|_| rng.next() as i32));
    values.resize(values.len().next_multiple_of(HIDDEN), 0);
    for input in values.as_chunks::<HIDDEN>().0 {
        check_activate::<6>(input);
        check_activate::<7>(input);
    }
}

/// A negative input still squares to a positive output.
#[test]
fn activate_goldens() {
    let mut input = [0; HIDDEN];
    (input[0], input[31]) = (-4_096, 16_383);
    let mut out = [0; FC1_INPUTS];
    super::activate::<7>(&input, &mut out);
    assert_eq!((out[0], out[HIDDEN]), (8, 0));
    assert_eq!((out[31], out[HIDDEN + 31]), (127, 127));
    super::activate::<6>(&input, &mut out);
    assert_eq!((out[0], out[HIDDEN]), (32, 0));
}
