//! Every kernel against its scalar twin, with and without `sdot`.

use super::*;

/// xorshift64.
fn numbers(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed >> 11
    }
}

/// `len` weights: any, or all at one end of the range.
fn weights(next: &mut impl FnMut() -> u64, len: usize, round: u64) -> Vec<i8> {
    (0..len)
        .map(|_| match round % 4 {
            0 => i8::MIN,
            1 => i8::MAX,
            _ => next() as i8,
        })
        .collect()
}

/// `len` input bytes of which about `percent` in a hundred 4-byte chunks are not zero.
fn input(next: &mut impl FnMut() -> u64, len: usize, percent: u64) -> Vec<u8> {
    let mut bytes = vec![0; len];
    for chunk in bytes.chunks_mut(4) {
        if next() % 100 < percent {
            for x in chunk {
                *x = if next().is_multiple_of(3) {
                    127
                } else {
                    (next() % 128) as u8
                };
            }
        }
    }
    bytes
}

fn biases(next: &mut impl FnMut() -> u64, len: usize) -> Vec<i32> {
    (0..len).map(|_| next() as i32).collect()
}

type Affine = unsafe fn(&mut [i32], &[i32], &[i8], &[u8], usize, usize);
type Sparse = unsafe fn(&mut [i32], &[i32], &[i8], &[u8], &[u16]);
type Full = unsafe fn(&mut [i32], &[i32], &[i8], &[u8]);

/// The variants this CPU can run.
fn variants() -> Vec<(&'static str, Affine, Sparse, Full)> {
    use dense::{sdot, widening};
    let mut all: Vec<(&'static str, Affine, Sparse, Full)> = vec![(
        "widening",
        widening::affine,
        widening::sparse,
        widening::full,
    )];
    if has_dotprod() {
        all.push(("sdot", sdot::affine, sdot::sparse, sdot::full));
    }
    all
}

#[test]
fn affine_matches_scalar() {
    let mut next = numbers(0x9E37_79B9_7F4A_7C15);
    for (name, affine, ..) in variants() {
        for in_dims in [8usize, 15, 16, 30, 32, 64, 512, 1024, 2048] {
            let padded = in_dims.next_multiple_of(32);
            for out_dims in [1, 2, 8, 15, 16, 32, 64] {
                for round in 0..6 {
                    let w = weights(&mut next, out_dims * padded, round);
                    let mut x = input(&mut next, padded, 80);
                    if round < 2 {
                        x.fill(127);
                    }
                    let b = biases(&mut next, out_dims);
                    let (mut got, mut want) = (vec![0; out_dims], vec![0; out_dims]);
                    // SAFETY: `variants` lists what the CPU has.
                    unsafe { affine(&mut got, &b, &w, &x, in_dims, padded) };
                    scalar_post_ft::affine(&mut want, &b, &w, &x, in_dims, padded);
                    assert_eq!(got, want, "{name} {in_dims}->{out_dims} round {round}");
                }
            }
        }
    }
}

#[test]
fn sparse_and_full_fc_0_match_scalar_at_every_density() {
    let mut next = numbers(0x2545_F491_4F6C_DD1D);
    for (name, _, sparse, full) in variants() {
        for in_dims in [256, 512, 1024, 2048] {
            for out_dims in [8, 16, 32, 40] {
                for (round, percent) in [100, 100, 0, 1, 10, 30, 50, 62, 63, 90].iter().enumerate()
                {
                    let w = weights(&mut next, out_dims * in_dims, round as u64);
                    let x = input(&mut next, in_dims, *percent);
                    let b = biases(&mut next, out_dims);
                    let mut want = vec![0; out_dims];
                    scalar_post_ft::affine(&mut want, &b, &w, &x, in_dims, in_dims);

                    let mut columns = vec![0; w.len()];
                    for (i, column) in columns.chunks_mut(4 * out_dims).enumerate() {
                        for (j, four) in column.chunks_mut(4).enumerate() {
                            four.copy_from_slice(&w[j * in_dims + 4 * i..][..4]);
                        }
                    }
                    let nnz: Vec<u16> = (0..in_dims / 4)
                        .filter(|i| x[4 * i..][..4] != [0; 4])
                        .map(|i| i as u16)
                        .collect();
                    let what = format!("{name} {in_dims}->{out_dims} at {percent}%");
                    let mut got = vec![0; out_dims];
                    // SAFETY: `variants` lists what the CPU has, and `nnz` lists chunks of `x`.
                    unsafe { sparse(&mut got, &b, &columns, &x, &nnz) };
                    assert_eq!(got, want, "sparse {what}");
                    got.fill(0);
                    // SAFETY: as above.
                    unsafe { full(&mut got, &b, &columns, &x) };
                    assert_eq!(got, want, "full {what}");
                }
            }
        }
    }
}

#[test]
fn clipped_relu_matches_scalar_to_the_ends_of_i32() {
    let mut next = numbers(0xD134_2543_DE82_EF95);
    let edges = [
        i32::MIN,
        i32::MIN + 1,
        -(1 << 21),
        -65,
        -64,
        -1,
        0,
        63,
        64,
        127 * 64 - 1,
        127 * 64,
        128 * 64,
        (1 << 21) - 1,
        1 << 21,
        i32::MAX - 63,
        i32::MAX,
    ];
    for len in [1, 7, 8, 15, 16, 24, 32, 64] {
        for round in 0..200 {
            let x: Vec<i32> = (0..len)
                .map(|i| match next() % 3 {
                    0 => edges[(i + round) % edges.len()],
                    1 => (next() % 20_000) as i32 - 6_000,
                    _ => next() as i32,
                })
                .collect();
            let (mut got, mut want) = (vec![0; len], vec![0; len]);
            clipped_relu(&x, &mut got);
            scalar_post_ft::clipped_relu(&x, &mut want);
            assert_eq!(got, want, "{x:?}");
        }
    }
}

#[test]
fn the_output_transform_clamps_every_i16_and_lists_what_is_not_zero() {
    let mut next = numbers(0xA076_1D64_78BD_642F);
    let every = (i16::MIN..=i16::MAX).collect::<Vec<_>>();
    let sparse = (0..64 * HIDDEN_SIZE).map(|_| {
        let x = (next() % 400) as i16;
        if next().is_multiple_of(5) { x } else { -x }
    });
    let lanes: Vec<i16> = every.into_iter().chain(sparse).collect();
    for half in lanes.as_chunks::<HIDDEN_SIZE>().0 {
        let want = half.map(|x| x.clamp(0, 127) as u8);
        let mut got = [255; HIDDEN_SIZE];
        clip_i16_to_u7(half, &mut got);
        assert_eq!(got, want);

        let mut got = [255; HIDDEN_SIZE];
        let mut nnz = [0; HIDDEN_SIZE / 4];
        // SAFETY: all three arrays have the lengths asked for.
        let len = unsafe {
            clip_i16_to_u7_with_nnz_ptr(half.as_ptr(), got.as_mut_ptr(), nnz.as_mut_ptr(), 100)
        };
        assert_eq!(got, want);
        let want: Vec<u16> = (0..HIDDEN_SIZE / 4)
            .filter(|i| want[4 * i..][..4] != [0; 4])
            .map(|i| 100 + i as u16)
            .collect();
        assert_eq!(nnz[..len], want);
    }
}
