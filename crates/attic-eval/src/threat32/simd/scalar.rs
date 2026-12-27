//! The scalar kernels: the reference's arithmetic, element by element. The fallback of
//! a build without a SIMD backend, and what the tests hold every backend to.

use std::mem::MaybeUninit;

use super::super::model::WIDTH;
use super::{Delta, NNZ_LUT};

/// `dst = src + Σ added rows - Σ subtracted rows`, wrapping, one row at a time.
pub(in super::super) fn update(
    dst: &mut [i16; WIDTH],
    src: &[i16; WIDTH],
    primary: &[i16],
    aux: &[i8],
    d: &Delta,
) {
    dst.copy_from_slice(src);
    let row16 = |r: u32| &primary[r as usize * WIDTH..][..WIDTH];
    let row8 = |r: u32| &aux[r as usize * WIDTH..][..WIDTH];
    for &r in d.add_primary {
        for (a, &w) in dst.iter_mut().zip(row16(r)) {
            *a = a.wrapping_add(w);
        }
    }
    for &r in d.sub_primary {
        for (a, &w) in dst.iter_mut().zip(row16(r)) {
            *a = a.wrapping_sub(w);
        }
    }
    for &r in d.add_aux {
        for (a, &w) in dst.iter_mut().zip(row8(r)) {
            *a = a.wrapping_add(i16::from(w));
        }
    }
    for &r in d.sub_aux {
        for (a, &w) in dst.iter_mut().zip(row8(r)) {
            *a = a.wrapping_sub(i16::from(w));
        }
    }
}

/// One perspective's 512 clipped products into `out`, and the indices (`base` + the
/// group's place in `out`) of its non-zero four-byte groups appended to `nnz` from
/// `len` on. Returns the new length.
pub(in super::super) fn transform(
    acc: &[i16; WIDTH],
    out: &mut [u8; WIDTH / 2],
    nnz: &mut [MaybeUninit<u16>],
    mut len: usize,
    base: u16,
) -> usize {
    for i in 0..WIDTH / 2 {
        let a = i32::from(acc[i]).clamp(0, 127);
        let b = i32::from(acc[i + WIDTH / 2]).clamp(0, 127);
        out[i] = ((a * b) >> 7) as u8;
    }
    for (g, group) in out.as_chunks::<4>().0.iter().enumerate() {
        if *group != [0; 4] {
            nnz[len] = MaybeUninit::new(base + g as u16);
            len += 1;
        }
    }
    len
}

/// `dense`: 32 outputs, the weights in blocks of four inputs by 32 outputs, over the
/// listed groups.
pub(in super::super) fn dense(
    input: &[u8],
    groups: &[u16],
    biases: &[i32; 32],
    weights: &[i8],
) -> [i32; 32] {
    let mut out = *biases;
    for &g in groups {
        let g = usize::from(g);
        let x: [i32; 4] = std::array::from_fn(|j| i32::from(input[4 * g + j]));
        let block = &weights[128 * g..][..128];
        for (o, w) in out.iter_mut().zip(block.as_chunks::<4>().0) {
            let dot = x[0] * i32::from(w[0])
                + x[1] * i32::from(w[1])
                + x[2] * i32::from(w[2])
                + x[3] * i32::from(w[3]);
            *o = o.wrapping_add(dot);
        }
    }
    out
}

/// `activate`, as the reference writes it.
pub(in super::super) fn activate(input: &[i32; 32], out: &mut [u8; 64]) {
    for (i, &x) in input.iter().enumerate() {
        let c = x.clamp(-8192, 8192);
        out[i] = ((c * c) >> 19).min(127) as u8;
        out[32 + i] = (c / 64).clamp(0, 127) as u8;
    }
}

/// `Σ x[i] * w[i]`, wrapping.
pub(in super::super) fn dot128(x: &[u8; 128], w: &[i8; 128]) -> i32 {
    x.iter().zip(w).fold(0i32, |s, (&x, &w)| {
        s.wrapping_add(i32::from(x) * i32::from(w))
    })
}

/// Appends `base + i` for every set bit `i` of the 8-bit `mask` to `nnz` at `len`,
/// writing all eight slots; the caller leaves room for them. Shared by the backends
/// that build their masks in vector registers but have no cheaper store.
#[inline(always)]
pub(super) fn push_mask(nnz: &mut [u16], len: usize, mask: usize, base: u16) -> usize {
    let slots = &mut nnz[len..len + 8];
    for (slot, &bit) in slots.iter_mut().zip(&NNZ_LUT[mask]) {
        *slot = base + bit;
    }
    len + mask.count_ones() as usize
}
