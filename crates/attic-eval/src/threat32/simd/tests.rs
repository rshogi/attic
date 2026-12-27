//! Every SIMD kernel against the scalar reference, on random and extreme values. Each
//! backend of the target architecture is checked when the CPU running the tests has
//! its features, whatever the build selected; the dispatching wrappers are checked too.

use super::super::model::{Dense, Model, WIDTH};
use super::{Delta, GROUPS, Input, scalar};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.next() as usize % from.len()]
    }
}

const I16_EDGES: [i16; 12] = [
    0, 1, -1, 126, 127, 128, -128, 8192, -8192, 32767, -32768, 255,
];
const I8_EDGES: [i8; 6] = [0, 1, -1, 127, -128, 64];
const I32_EDGES: [i32; 14] = [
    0,
    1,
    -1,
    63,
    64,
    127 * 64,
    128 * 64,
    8191,
    8192,
    8193,
    -8192,
    -8193,
    i32::MAX,
    i32::MIN,
];

fn i16_value(rng: &mut Rng) -> i16 {
    if rng.next().is_multiple_of(3) {
        rng.pick(&I16_EDGES)
    } else {
        rng.next() as i16
    }
}

fn i8_value(rng: &mut Rng) -> i8 {
    if rng.next().is_multiple_of(3) {
        rng.pick(&I8_EDGES)
    } else {
        rng.next() as i8
    }
}

/// An accumulator whose values sit around the clip range: some below zero, some past
/// 127, and (with `sparsity` out of 8) many groups whose products are all zero.
fn accumulator(rng: &mut Rng, sparsity: u64) -> [i16; WIDTH] {
    std::array::from_fn(|_| match rng.next() % 8 {
        n if n < sparsity => -((rng.next() % 200) as i16),
        _ if rng.next().is_multiple_of(4) => i16_value(rng),
        _ => (rng.next() % 200) as i16,
    })
}

/// Bytes in `[0, 127]`, with `sparsity` out of 8 four-byte groups all zero.
fn input(rng: &mut Rng, sparsity: u64) -> [u8; WIDTH] {
    let mut bytes = [0u8; WIDTH];
    for group in bytes.as_chunks_mut::<4>().0 {
        if rng.next() % 8 >= sparsity {
            for b in group {
                *b = if rng.next().is_multiple_of(2) {
                    rng.pick(&[0, 1, 126, 127])
                } else {
                    (rng.next() % 128) as u8
                };
            }
        }
    }
    bytes
}

fn weights(rng: &mut Rng, len: usize) -> Vec<i8> {
    (0..len).map(|_| i8_value(rng)).collect()
}

fn small_model(rng: &mut Rng, rows: usize) -> Model {
    Model {
        id: super::super::model::next_model_id(),
        bias: (0..WIDTH).map(|_| i16_value(rng)).collect(),
        primary: (0..rows * WIDTH).map(|_| i16_value(rng)).collect(),
        auxiliary: (0..rows * WIDTH).map(|_| i8_value(rng)).collect(),
        networks: Vec::new(),
        units: Vec::new(),
        king_piece: Vec::new(),
        bases: Vec::new(),
        relations: Vec::new(),
        attack_class: [0; 32],
    }
}

fn rows(rng: &mut Rng, count: usize, of: usize) -> Vec<u32> {
    (0..rng.next() as usize % (count + 1))
        .map(|_| (rng.next() % of as u64) as u32)
        .collect()
}

#[test]
fn update_matches_scalar() {
    let mut rng = Rng(1);
    let model = small_model(&mut rng, 12);
    for _ in 0..200 {
        let src: [i16; WIDTH] = std::array::from_fn(|_| i16_value(&mut rng));
        let lists: [Vec<u32>; 4] = std::array::from_fn(|_| rows(&mut rng, 40, 12));
        let d = Delta {
            add_primary: &lists[0],
            sub_primary: &lists[1],
            add_aux: &lists[2],
            sub_aux: &lists[3],
        };
        let (p, a) = (model.primary.as_slice(), model.auxiliary.as_slice());
        let mut want = [0i16; WIDTH];
        scalar::update(&mut want, &src, p, a, &d);
        let mut got = [0i16; WIDTH];
        super::update(&mut got, &src, &model, &d);
        assert_eq!(got, want, "dispatched");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present (just checked) and every row is below 12.
            unsafe { super::avx2::update(&mut got, &src, p, a, &d) };
            assert_eq!(got, want, "avx2");
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is part of every aarch64 target; every row is below 12.
            unsafe { super::neon::update(&mut got, &src, p, a, &d) };
            assert_eq!(got, want, "neon");
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // SAFETY: the module is built with SIMD128; every row is below 12.
            unsafe { super::wasm::update(&mut got, &src, p, a, &d) };
            assert_eq!(got, want, "wasm");
        }
    }
}

#[test]
#[should_panic(expected = "past its table")]
fn update_rejects_a_row_past_the_table() {
    let mut rng = Rng(2);
    let model = small_model(&mut rng, 3);
    let d = Delta {
        add_aux: &[3],
        ..Delta::default()
    };
    super::update(&mut [0; WIDTH], &[0; WIDTH], &model, &d);
}

#[allow(clippy::vec_init_then_push)]
fn check_transform(first: &[i16; WIDTH], second: &[i16; WIDTH]) {
    let mut want = [0u8; WIDTH];
    let mut nnz = [const { std::mem::MaybeUninit::uninit() }; GROUPS];
    let (front, back) = want.split_at_mut(WIDTH / 2);
    let len = scalar::transform(first, front.try_into().unwrap(), &mut nnz, 0, 0);
    let len = scalar::transform(second, back.try_into().unwrap(), &mut nnz, len, 128);
    let reference = Input::from_bytes(&want);
    let nnz_slice = unsafe { std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len) };
    assert_eq!(nnz_slice, reference.nnz(), "scalar's own groups");
    let got = super::transform(first, second);
    assert_eq!(got.bytes(), &want, "dispatched bytes");
    assert_eq!(got.nnz(), reference.nnz(), "dispatched groups");
    type Mu = std::mem::MaybeUninit<u16>;
    type Kernel = unsafe fn(&[i16; WIDTH], &mut [u8; WIDTH / 2], &mut [Mu], usize, u16) -> usize;
    #[allow(unused_mut)]
    let mut kernels: Vec<(&str, Kernel)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        kernels.push(("avx2", super::avx2::transform));
    }
    #[cfg(target_arch = "aarch64")]
    kernels.push(("neon", super::neon::transform));
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    kernels.push(("wasm", super::wasm::transform));
    for (name, kernel) in kernels {
        let mut bytes = [0u8; WIDTH];
        let mut nnz = [const { Mu::uninit() }; GROUPS];
        let (front, back) = bytes.split_at_mut(WIDTH / 2);
        // SAFETY: the CPU has the kernel's features (checked when it was listed), and
        // `nnz` has room for two halves of 128 groups.
        let len = unsafe {
            let len = kernel(first, front.try_into().unwrap(), &mut nnz, 0, 0);
            kernel(second, back.try_into().unwrap(), &mut nnz, len, 128)
        };
        let nnz_slice = unsafe { std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len) };
        assert_eq!(bytes, want, "{name} bytes");
        assert_eq!(nnz_slice, reference.nnz(), "{name} groups");
    }
}

#[test]
fn transform_matches_scalar() {
    let mut rng = Rng(3);
    for sparsity in 0..=8 {
        for _ in 0..40 {
            check_transform(
                &accumulator(&mut rng, sparsity),
                &accumulator(&mut rng, sparsity),
            );
        }
    }
    for edge in I16_EDGES {
        check_transform(&[edge; WIDTH], &[edge; WIDTH]);
        let alternating: [i16; WIDTH] =
            std::array::from_fn(|i| if i % 5 == 0 { edge } else { 127 });
        check_transform(&alternating, &[edge; WIDTH]);
    }
}

type DenseKernel = unsafe fn(&[u8], &[u16], &[i32; 32], &[i8]) -> [i32; 32];

/// The dense kernels this CPU can run.
#[allow(unused_mut, clippy::vec_init_then_push)]
fn dense_kernels() -> Vec<(&'static str, DenseKernel)> {
    let mut kernels: Vec<(&str, DenseKernel)> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::is_x86_feature_detected as has;
        if has!("avx2") {
            kernels.push(("avx2", super::avx2::dense));
        }
        if has!("avx512f") && has!("avx512bw") && has!("avx512vnni") {
            kernels.push(("avx512", super::avx512::dense));
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        kernels.push(("neon", super::neon::dense));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    kernels.push(("wasm", super::wasm::dense));
    kernels
}

fn check_dense(bytes: &[u8], groups: &[u16], biases: &[i32; 32], w: &[i8]) {
    let want = scalar::dense(bytes, groups, biases, w);
    assert_eq!(super::dense(bytes, groups, biases, w), want, "dispatched");
    for (name, kernel) in dense_kernels() {
        // SAFETY: the CPU has the kernel's features; every group is an input group and
        // `w` holds 128 weights for each; every byte is at most 127.
        let got = unsafe { kernel(bytes, groups, biases, w) };
        assert_eq!(got, want, "{name}");
    }
}

#[test]
fn dense_matches_scalar() {
    let mut rng = Rng(4);
    for sparsity in 0..=8 {
        for _ in 0..10 {
            let bytes = input(&mut rng, sparsity);
            let w = weights(&mut rng, 32 * WIDTH);
            let biases = std::array::from_fn(|_| {
                rng.pick(&I32_EDGES).wrapping_add(rng.next() as i32 % 1000)
            });
            check_dense(&bytes, Input::from_bytes(&bytes).nnz(), &biases, &w);
        }
    }
    // The extremes of `vpmaddubsw`: 127 against all 127 and all -128 weights, every
    // group listed (zeros too), and sums that wrap past `i32`.
    for weight in [127i8, -128] {
        let bytes = [127u8; WIDTH];
        let all: Vec<u16> = (0..GROUPS as u16).collect();
        let w = vec![weight; 32 * WIDTH];
        check_dense(&bytes, &all, &[i32::MAX - 5; 32], &w);
        check_dense(&bytes, &all, &[i32::MIN + 5; 32], &w);
    }
    // The second layer's shape: 64 inputs, every group listed.
    for _ in 0..100 {
        let bytes: [u8; 64] = std::array::from_fn(|_| (rng.next() % 128) as u8);
        let w = weights(&mut rng, 32 * 64);
        let biases = std::array::from_fn(|_| rng.next() as i32 >> 8);
        check_dense(&bytes, &super::ALL_HIDDEN, &biases, &w);
    }
}

#[test]
fn activate_matches_scalar() {
    let mut rng = Rng(5);
    let mut cases: Vec<[i32; 32]> = (0..500)
        .map(|_| {
            std::array::from_fn(|_| match rng.next() % 3 {
                0 => rng.pick(&I32_EDGES),
                1 => (rng.next() % 20_000) as i32 - 10_000,
                _ => rng.next() as i32,
            })
        })
        .collect();
    cases.extend(I32_EDGES.map(|e| [e; 32]));
    cases.push(std::array::from_fn(|i| (i as i32 - 16) * 600));
    for x in &cases {
        let mut want = [0u8; 64];
        scalar::activate(x, &mut want);
        assert_eq!(super::activate(x), want, "dispatched {x:?}");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut got = [0u8; 64];
            // SAFETY: AVX2 is present.
            unsafe { super::avx2::activate(x, &mut got) };
            assert_eq!(got, want, "avx2 {x:?}");
        }
        #[cfg(target_arch = "aarch64")]
        {
            let mut got = [0u8; 64];
            // SAFETY: NEON is part of every aarch64 target.
            unsafe { super::neon::activate(x, &mut got) };
            assert_eq!(got, want, "neon {x:?}");
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let mut got = [0u8; 64];
            // SAFETY: the module is built with SIMD128.
            unsafe { super::wasm::activate(x, &mut got) };
            assert_eq!(got, want, "wasm {x:?}");
        }
    }
}

#[test]
fn dot128_matches_scalar() {
    let mut rng = Rng(6);
    let mut cases: Vec<([u8; 128], [i8; 128])> = (0..500)
        .map(|_| {
            let x = std::array::from_fn(|_| (rng.next() % 128) as u8);
            (x, std::array::from_fn(|_| i8_value(&mut rng)))
        })
        .collect();
    cases.push(([127; 128], [127; 128]));
    cases.push(([127; 128], [-128; 128]));
    cases.push(([0; 128], [-128; 128]));
    for (x, w) in &cases {
        let want = scalar::dot128(x, w);
        assert_eq!(super::dot128(x, w), want, "dispatched");
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present, and every byte is at most 127.
            assert_eq!(unsafe { super::avx2::dot128(x, w) }, want, "avx2");
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: dotprod is present, and every byte is at most 127.
            assert_eq!(unsafe { super::neon::dot128(x, w) }, want, "neon");
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: the module is built with SIMD128.
        assert_eq!(unsafe { super::wasm::dot128(x, w) }, want, "wasm");
    }
}

/// The whole head against the scalar layers chained by hand, as `neural_score` reads.
#[test]
fn propagate_matches_the_scalar_network() {
    let mut rng = Rng(7);
    for sparsity in [0, 4, 7, 8] {
        for _ in 0..20 {
            let net = Dense {
                b0: std::array::from_fn(|_| (rng.next() % 40_000) as i32 - 20_000),
                w0: weights(&mut rng, 32 * WIDTH).try_into().unwrap(),
                b1: std::array::from_fn(|_| (rng.next() % 40_000) as i32 - 20_000),
                w1: weights(&mut rng, 32 * 64).try_into().unwrap(),
                w2: std::array::from_fn(|_| i8_value(&mut rng)),
                b2: (rng.next() % 2_000_000) as i32 - 1_000_000,
            };
            let bytes = input(&mut rng, sparsity);
            let all: Vec<u16> = (0..GROUPS as u16).collect();
            let first = scalar::dense(&bytes, &all, &net.b0, &net.w0);
            let mut act = [0u8; 128];
            let mut half = [0u8; 64];
            scalar::activate(&first, &mut half);
            act[..64].copy_from_slice(&half);
            let second = scalar::dense(&half, &super::ALL_HIDDEN, &net.b1, &net.w1);
            scalar::activate(&second, &mut half);
            act[64..].copy_from_slice(&half);
            let out = net
                .b2
                .wrapping_add(first[30])
                .wrapping_sub(first[31])
                .wrapping_add(scalar::dot128(&act, &net.w2));
            let want = (out / 28).clamp(-31_753, 31_753);
            assert_eq!(super::propagate(&net, &Input::from_bytes(&bytes)), want);
        }
    }
}
