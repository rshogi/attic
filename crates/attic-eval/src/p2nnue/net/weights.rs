//! The weight layouts the SIMD kernels read.

use crate::aligned::Aligned64;

/// Interleave a row-major `[out][inp]` `i8` matrix as `[inp / 2][out][2]` `i16`.
pub(in super::super) fn pairs(w: &[i8], out: usize, inp: usize) -> Aligned64<i16> {
    let mut v = Aligned64::<i16>::zeroed(out * inp);
    for o in 0..out {
        for i in 0..inp {
            v[(i / 2) * out * 2 + o * 2 + (i % 2)] = i16::from(w[o * inp + i]);
        }
    }
    v
}

/// The second layer's weights as `[PAD / 2][out][2]` `i16`, for the SIMD tail
/// (`forward::tail`), from the row-major `[out][PAD]` `i8` matrix `w` whose input
/// columns are the 15 squares, the 15 linear parts and zeros. The tail's input is
/// two vectors of 16 lanes, `[squares, 0]` and `[linear, 0]`, so column `c` of this
/// table is: the square of row `lane(c)` for `c < 16`, the linear part of row
/// `lane(c - 16)` for `c >= 16`, and zero for the skip row `15`. `lane` is the
/// identity, except that AVX2's `packs` leaves the second and third group of four
/// lanes swapped.
pub(in super::super) fn pairs_l2(w: &[i8], out: usize, inp: usize) -> Aligned64<i16> {
    const M: usize = 15;
    assert!(inp == 32);
    let lane = |k: usize| {
        if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) && (4..12).contains(&k) {
            if k < 8 { k + 4 } else { k - 4 }
        } else {
            k
        }
    };
    let mut cols = vec![0i8; out * inp];
    for o in 0..out {
        for c in 0..inp {
            let e = lane(c % 16);
            if e < M {
                cols[o * inp + c] = w[o * inp + if c < 16 { e } else { M + e }];
            }
        }
    }
    pairs(&cols, out, inp)
}
