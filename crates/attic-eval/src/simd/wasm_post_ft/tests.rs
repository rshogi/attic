//! The kernels against [`scalar_post_ft`], and the fused output transforms against the
//! unfused ones.

use super::*;
use crate::types::HIDDEN_SIZE;

const HALF: usize = HIDDEN_SIZE / 2;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }
}

/// Accumulator lanes with runs of zeros, both clamp edges and the `i16` extremes.
fn random_half(rng: &mut Rng) -> Vec<i16> {
    let mut half = vec![0i16; HIDDEN_SIZE];
    for run in half.chunks_mut(4) {
        let live = !rng.next().is_multiple_of(3);
        for v in run {
            *v = match rng.next() % 12 {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => 254,
                3 => 127,
                _ if live => (rng.next() % 400) as i16 - 100,
                _ => -((rng.next() % 300) as i16),
            };
        }
    }
    half
}

fn nonzero_chunks(bytes: &[u8], base: u16) -> Vec<u16> {
    (0u16..)
        .zip(bytes.chunks(4))
        .filter(|(_, c)| c.iter().any(|&b| b != 0))
        .map(|(i, _)| base + i)
        .collect()
}

/// Run a fused transform into exactly sized buffers.
fn fused(n: usize, base: u16, f: impl Fn(*mut u8, *mut u16) -> usize) -> (Vec<u8>, Vec<u16>) {
    let mut out = vec![0xAAu8; n];
    let mut nnz = vec![0xFFFFu16; n / 4];
    let count = f(out.as_mut_ptr(), nnz.as_mut_ptr());
    nnz.truncate(count);
    assert_eq!(nnz, nonzero_chunks(&out, base));
    (out, nnz)
}

#[test]
fn output_transforms_match_scalar_and_their_fused_forms() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..50 {
        let half = random_half(&mut rng);
        let p = half.as_ptr();

        let mut want = vec![0u8; HALF];
        scalar_post_ft::ewm_one_perspective(&half, &mut want);
        let mut got = vec![0u8; HALF];
        ewm_one_perspective(&half, &mut got);
        assert_eq!(got, want);
        // SAFETY: `fused` hands out buffers of the sizes the kernel asks for.
        let (got, _) = fused(HALF, 40, |o, n| unsafe {
            ewm_one_perspective_with_nnz_ptr(p, o, n, 40)
        });
        assert_eq!(got, want);

        #[cfg(feature = "sfnn_threat")]
        {
            scalar_post_ft::ewm_one_perspective_file_scale(&half, &mut want);
            let mut got = vec![0u8; HALF];
            ewm_one_perspective_file_scale(&half, &mut got);
            assert_eq!(got, want);
            // SAFETY: as above.
            let (got, _) = fused(HALF, 40, |o, n| unsafe {
                ewm_one_perspective_file_scale_with_nnz_ptr(p, o, n, 40)
            });
            assert_eq!(got, want);
        }

        let want: Vec<u8> = half.iter().map(|&v| v.clamp(0, 127) as u8).collect();
        let mut got = vec![0u8; HIDDEN_SIZE];
        clip_i16_to_u7(&half, &mut got);
        assert_eq!(got, want);
        let mut wide = vec![-1i16; HIDDEN_SIZE];
        let mut nnz = vec![0u16; HIDDEN_SIZE / 2];
        // SAFETY: the buffers are the sizes the kernel asks for.
        let count =
            unsafe { clip_i16_to_u7_pairs_with_nnz_ptr(p, wide.as_mut_ptr(), nnz.as_mut_ptr(), 7) };
        assert!(wide.iter().zip(&want).all(|(&a, &b)| a == i16::from(b)));
        let bytes: Vec<u8> = wide.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(nnz[..count], nonzero_chunks(&bytes, 7));
    }
}

#[cfg(feature = "sfnn_txd")]
#[test]
fn txd_transforms_match_scalar() {
    use crate::threat_txd::THREAT_WIDTH;
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let weights: Vec<i8> = (0..64 * THREAT_WIDTH).map(|_| rng.next() as i8).collect();
    for count in [0usize, 1, 2, 3, 31, 200] {
        let rows: Vec<u32> = (0..count).map(|_| (rng.next() % 64) as u32).collect();
        let half = random_half(&mut rng);
        let mut want = vec![0u8; HALF];
        scalar_post_ft::ewm_one_perspective_txd(&half, &weights, &rows, &mut want);
        let mut got = vec![0u8; HALF];
        ewm_one_perspective_txd(&half, &weights, &rows, &mut got);
        assert_eq!(got, want, "{count} rows");
        // SAFETY: `fused` hands out buffers of the sizes the kernel asks for.
        let (got, _) = fused(HALF, 96, |o, n| unsafe {
            ewm_one_perspective_txd_with_nnz_ptr(&half, &weights, &rows, o, n, 96)
        });
        assert_eq!(got, want, "{count} rows, fused");
    }
}

#[test]
fn affine_kernels_match_scalar() {
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (out_dims, in_dims) in [
        (1usize, 32usize),
        (1, 64),
        (8, 2048),
        (16, 768),
        (24, 96),
        (32, 32),
        (32, 512),
        (64, 16),
        (64, 32),
        (64, 48),
        (64, 1536),
    ] {
        for round in 0..12 {
            let weights: Vec<i8> = (0..out_dims * in_dims)
                .map(|_| match round % 3 {
                    0 => -128,
                    1 => 127,
                    _ => rng.next() as i8,
                })
                .collect();
            let input: Vec<u8> = (0..in_dims)
                .map(|_| match (round / 3, rng.next() % 4) {
                    (0, _) => 127,
                    (1, _) => 0,
                    (_, 0) => (rng.next() % 128) as u8,
                    _ => 0,
                })
                .collect();
            let biases: Vec<i32> = (0..out_dims).map(|_| rng.next() as i32).collect();
            let mut want = vec![0i32; out_dims];
            scalar_post_ft::affine(&mut want, &biases, &weights, &input, in_dims, in_dims);
            let mut got = vec![0i32; out_dims];
            affine_u7(&mut got, &biases, &weights, &input, in_dims, in_dims);
            assert_eq!(got, want, "dense {out_dims}x{in_dims}, round {round}");

            if out_dims % 8 == 0 && in_dims % 32 == 0 {
                let mut col = vec![0i8; weights.len()];
                for c in 0..in_dims / 4 {
                    for o in 0..out_dims {
                        let (dst, src) = ((c * out_dims + o) * 4, o * in_dims + c * 4);
                        col[dst..dst + 4].copy_from_slice(&weights[src..src + 4]);
                    }
                }
                got.fill(0);
                affine_u7_sparse(&mut got, &biases, &col, &input);
                assert_eq!(got, want, "sparse {out_dims}x{in_dims}, round {round}");
            }
        }
    }
}

#[test]
fn activations_match_scalar() {
    let mut rng = Rng(0x5151_7777_1234_4321);
    let edges = [
        0,
        63,
        64,
        -1,
        8_128,
        8_159,
        8_160,
        16_384,
        i32::MIN,
        i32::MAX,
    ];
    for round in 0..200 {
        for (hidden1, lanes, padded) in [(15usize, 16usize, 32usize), (8, 8, 32), (15, 15, 32)] {
            let input: Vec<i32> = (0..lanes)
                .map(|i| match rng.next() % 4 {
                    0 => edges[(round + i) % edges.len()],
                    1 => rng.next() as i32,
                    _ => (rng.next() % 20_000) as i32 - 10_000,
                })
                .collect();
            let mut want = vec![0u8; padded];
            scalar_post_ft::sqr_clipped_relu(&input[..hidden1], &mut want[..hidden1]);
            scalar_post_ft::clipped_relu(&input[..hidden1], &mut want[hidden1..2 * hidden1]);
            let mut got = vec![0u8; padded];
            sqr_and_clipped_relu_into(&input, &mut got, hidden1);
            assert_eq!(got, want, "{input:?}");
        }
    }
    for len in [1usize, 3, 4, 7, 8, 15, 16, 31, 32, 64] {
        let input: Vec<i32> = (0..len).map(|_| (rng.next() as i32) >> 16).collect();
        let (mut want, mut got) = (vec![0u8; len], vec![0u8; len]);
        scalar_post_ft::clipped_relu(&input, &mut want);
        clipped_relu(&input, &mut got);
        assert_eq!(got, want);
        scalar_post_ft::sqr_clipped_relu(&input, &mut want);
        sqr_clipped_relu(&input, &mut got);
        assert_eq!(got, want);
    }
}
