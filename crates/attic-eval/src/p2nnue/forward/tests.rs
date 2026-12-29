use super::*;

#[test]
fn transform_kernels_agree() {
    let mut a = [0i16; 2 * HALF];
    let mut t = [0i16; THREAT_OUT];
    let mut x: u32 = 12345;
    let mut next = || {
        x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
        ((x >> 8) % 5000) as i16 - 1500
    };
    for v in &mut a {
        *v = next();
    }
    for v in &mut t {
        *v = next() / 4;
    }
    let mut o1 = [0i16; HALF];
    let mut o2 = [0i16; HALF];
    transform(&a, Some(&t), &mut o1);
    transform_scalar(&a, Some(&t), &mut o2);
    assert_eq!(o1, o2);
}

/// The tail against its portable form, over extreme `l1` (the square is taken
/// in 64 bits and truncated), biases and weights.
#[test]
fn tail_kernels_agree() {
    use crate::p2nnue::net::pairs_l2;
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    fn run<const M: usize, const O: usize, const P: usize, const SQ: i32, const LIN: i32>(
        next: &mut dyn FnMut() -> u64,
    ) {
        for case in 0..4000usize {
            let mut l1 = [0i32; 16];
            for v in &mut l1 {
                *v = match (case + next() as usize) % 8 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => (next() % 4000) as i32 - 2000,
                    3 => (next() as i32) >> (next() % 32),
                    4 => (next() % 3_000_000) as i32 - 1_500_000,
                    5 => 1 << (next() % 31),
                    _ => next() as i32,
                };
            }
            let wstyle = case % 3;
            let w1: Vec<i8> = (0..O * P)
                .map(|_| match wstyle {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => next() as i8,
                })
                .collect();
            let mut b1 = [0i32; O];
            let mut w2 = [0i8; O];
            for o in 0..O {
                b1[o] = match case % 4 {
                    0 => next() as i32,
                    1 => (next() % 20001) as i32 - 10000,
                    2 => i32::MAX,
                    _ => i32::MIN,
                };
                w2[o] = match wstyle {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => next() as i8,
                };
            }
            let b2 = next() as i32;
            let wp = pairs_l2(&w1, O, P);
            let want = tail_scalar::<M, O, P>(&l1, SQ as u32, LIN as u32, &w1, &b1, &w2, b2);
            let got = tail::<M, O, P, SQ, LIN>(&l1, &w1, &wp, &b1, &w2, b2);
            assert_eq!(got, want, "case {case}: {l1:?}");
        }
    }
    run::<MAIN, L3, L2_PAD, 19, 5>(&mut next);
    run::<OPN_M, OPN_L2, OPN_L2IN_PAD, 17, 4>(&mut next);
}
