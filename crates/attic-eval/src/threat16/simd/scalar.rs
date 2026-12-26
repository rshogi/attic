//! Exact scalar reference kernels for accumulator updates and DenseConcat 1024x16x64 forward pass.

use super::super::model::{
    AlignedRow, CONCAT_DIM, FT_WIDTH, HALF_FT, Head, L1_OUT, L2_IN, L2_OUT, Model,
};
use super::RowLists;

/// Scalar accumulator update (`dst = base + narrow_plus - narrow_minus + wide_plus - wide_minus + threat_plus - threat_minus`).
#[allow(dead_code)]
pub fn update_rows_scalar(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    dst.0 = base.0;
    let narrow: &[i8] = &net.narrow;
    let threats: &[i8] = &net.threats;
    for &id in d.narrow_plus {
        let row = &narrow[id as usize * FT_WIDTH..(id as usize + 1) * FT_WIDTH];
        for (a, &w) in dst.0.iter_mut().zip(row.iter()) {
            *a = a.wrapping_add(i16::from(w));
        }
    }
    for &id in d.narrow_minus {
        let row = &narrow[id as usize * FT_WIDTH..(id as usize + 1) * FT_WIDTH];
        for (a, &w) in dst.0.iter_mut().zip(row.iter()) {
            *a = a.wrapping_sub(i16::from(w));
        }
    }
    for &row in d.wide_plus {
        for (a, &w) in dst.0.iter_mut().zip(row.0.iter()) {
            *a = a.wrapping_add(w);
        }
    }
    for &row in d.wide_minus {
        for (a, &w) in dst.0.iter_mut().zip(row.0.iter()) {
            *a = a.wrapping_sub(w);
        }
    }
    for &id in d.threat_plus {
        let row = &threats[id as usize * FT_WIDTH..(id as usize + 1) * FT_WIDTH];
        for (a, &w) in dst.0.iter_mut().zip(row.iter()) {
            *a = a.wrapping_add(i16::from(w));
        }
    }
    for &id in d.threat_minus {
        let row = &threats[id as usize * FT_WIDTH..(id as usize + 1) * FT_WIDTH];
        for (a, &w) in dst.0.iter_mut().zip(row.iter()) {
            *a = a.wrapping_sub(i16::from(w));
        }
    }
}

#[inline]
fn activate_scalar<const DIM: usize>(input: &[i32; DIM], out: &mut [u8]) {
    for j in 0..DIM {
        let wide = i64::from(input[j]);
        out[j] = ((wide * wide) >> 19).clamp(0, 127) as u8;
        out[j + DIM] = (input[j] >> 6).clamp(0, 127) as u8;
    }
}

/// Bit-exact scalar oracle matching `model.cpp::reference_forward`.
pub fn reference_forward(h: &Head, us: &AlignedRow, them: &AlignedRow, scale: i32) -> i32 {
    let mut input = [0u8; FT_WIDTH];
    for (side, row) in [us, them].into_iter().enumerate() {
        let dst = &mut input[side * HALF_FT..(side + 1) * HALF_FT];
        for (i, slot) in dst.iter_mut().enumerate() {
            let a = i32::from(row.0[i]).clamp(0, 127);
            let b = i32::from(row.0[i + HALF_FT]).clamp(0, 127);
            *slot = ((a * b) >> 7) as u8;
        }
    }

    let mut a = h.b1;
    for i in (0..FT_WIDTH).step_by(4) {
        let w = &h.w1[i * L1_OUT..(i + 4) * L1_OUT];
        for j in 0..L1_OUT {
            let mut acc = a[j] as u32;
            for k in 0..4 {
                acc = acc.wrapping_add((i32::from(input[i + k]) * i32::from(w[4 * j + k])) as u32);
            }
            a[j] = acc as i32;
        }
    }

    let mut concat = [0u8; CONCAT_DIM];
    activate_scalar::<L1_OUT>(&a, &mut concat[..L2_IN]);

    let mut b = h.b2;
    for i in (0..L2_IN).step_by(4) {
        let w = &h.w2[i * L2_OUT..(i + 4) * L2_OUT];
        for j in 0..L2_OUT {
            let mut acc = b[j] as u32;
            for k in 0..4 {
                acc = acc.wrapping_add((i32::from(concat[i + k]) * i32::from(w[4 * j + k])) as u32);
            }
            b[j] = acc as i32;
        }
    }

    activate_scalar::<L2_OUT>(&b, &mut concat[L2_IN..]);

    let mut score = (h.b3 as u32)
        .wrapping_add(a[L1_OUT - 2] as u32)
        .wrapping_sub(a[L1_OUT - 1] as u32);
    for (&c, &w) in concat.iter().zip(h.w3.iter()) {
        score = score.wrapping_add((i32::from(c) * i32::from(w)) as u32);
    }
    (score as i32) / scale
}
