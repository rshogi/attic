//! The sparse kernels against the dense scalar reference.

use super::super::forward::{first_layer_scalar, transform, transform_scalar};
use super::super::net::{FT, OPN_W, pairs};
use super::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The non-zero pairs of `x`, by definition.
fn reference_nnz(x: &[i16]) -> Vec<u16> {
    (0..x.len() / 2)
        .filter(|&p| x[2 * p] != 0 || x[2 * p + 1] != 0)
        .map(|p| p as u16)
        .collect()
}

/// Accumulator columns of every kind: below zero, at and around both clamps,
/// beyond them, with the threat columns pushing across.
fn accumulator(rng: &mut Rng, w: usize, style: u64) -> Vec<i16> {
    (0..w)
        .map(|_| match style {
            0 => 0,
            1 => FT_CLAMP,
            2 => i16::MIN,
            3 => i16::MAX,
            _ => match rng.next() % 8 {
                0 => -((rng.next() % 3000) as i16),
                1 => FT_CLAMP,
                2 => FT_CLAMP + 1 + (rng.next() % 100) as i16,
                3 => 1,
                4 => 0,
                _ => (rng.next() % 2100) as i16,
            },
        })
        .collect()
}

fn check<const W: usize>(rng: &mut Rng, style: u64, with_thr: bool, wstyle: u64) {
    const N: usize = 16;
    let a0 = accumulator(rng, W, style);
    let a1 = accumulator(rng, W, style);
    let mut thr = [0i16; THREAT_OUT];
    for t in &mut thr {
        *t = (rng.next() % 801) as i16 - 400;
    }
    let thr = with_thr.then_some(&thr);
    let half = W / 2;
    // The reference: the scalar transform of both perspectives (and the old
    // dispatching one, which is SIMD where the target has it).
    let mut want = vec![0i16; W];
    transform_scalar(&a0, thr, &mut want[..half]);
    transform_scalar(&a1, thr, &mut want[half..]);
    let mut dispatched = vec![0i16; W];
    transform(&a0, thr, &mut dispatched[..half]);
    transform(&a1, thr, &mut dispatched[half..]);
    assert_eq!(dispatched, want, "dispatching transform, style {style}");
    let mut got = vec![0i16; W];
    let mut nnz = vec![0u16; W / 2 + NNZ_SLACK];
    let len = transform_nnz(&a0, thr, &mut got[..half], &mut nnz, 0, 0);
    let len = transform_nnz(&a1, thr, &mut got[half..], &mut nnz, len, (half / 2) as u16);
    assert_eq!(got, want, "transform, style {style}");
    assert_eq!(nnz[..len], reference_nnz(&want)[..], "list, style {style}");
    assert!(want.iter().all(|&v| (0..=4032).contains(&v)));
    // Weights: random, or the extremes that stress the sums.
    let w: Vec<i8> = (0..N * W)
        .map(|_| match wstyle {
            0 => i8::MIN,
            1 => i8::MAX,
            _ => rng.next() as i8,
        })
        .collect();
    let wp = pairs(&w, N, W);
    let mut bias = [0i32; N];
    for b in &mut bias {
        *b = (rng.next() % 200_001) as i32 - 100_000;
    }
    let mut dense = [0i32; N];
    first_layer_scalar::<N>(&want, &w, &bias, &mut dense);
    let mut sparse = [0i32; N];
    // SAFETY: `transform_nnz` listed pairs of `want` below `W / 2`.
    unsafe { first_layer::<N>(&want, &nnz[..len], &wp, &bias, &mut sparse) };
    assert_eq!(
        sparse, dense,
        "first layer, style {style}, weights {wstyle}"
    );
    // The full list (zeros included) gives the same.
    let all: Vec<u16> = (0..(W / 2) as u16).collect();
    // SAFETY: `all` is `0..W / 2`.
    unsafe { first_layer::<N>(&want, &all, &wp, &bias, &mut sparse) };
    assert_eq!(sparse, dense, "first layer over every pair");
}

#[test]
fn sparse_first_layer_matches_the_dense_one() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    for style in 0..8 {
        for wstyle in 0..3 {
            for with_thr in [false, true] {
                check::<FT>(&mut rng, style, with_thr, wstyle);
                check::<OPN_W>(&mut rng, style, with_thr, wstyle);
            }
        }
    }
}
