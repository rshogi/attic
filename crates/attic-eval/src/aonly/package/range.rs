//! The numeric range certificate: with these weights no reachable input overflows the
//! `i16` accumulator, the `i32` PSQT sums and their difference, or an `i32` dense row.

use super::super::{BASE_INPUTS, BASE_MAX_ACTIVE, BUCKETS, FC1_INPUTS, FC2_INPUTS, WIDTH};
use super::manifest::Tensors;
use super::{invalid, tensors};
use crate::NnueError;

/// The largest value an input byte of a dense layer takes.
const MAX_INPUT: i128 = 127;

pub(super) fn certify(tensors: &Tensors<'_>) -> Result<(), NnueError> {
    // -128 has no positive counterpart; the recipe's feature weights are symmetric.
    if tensors.ft_base_weight.contains(&i8::MIN.cast_unsigned()) {
        return Err(invalid("ft_base_weight contains -128"));
    }
    certify_accumulator(tensors.ft_base_weight, tensors.ft_bias)?;
    certify_psqt(tensors.psqt_weight)?;
    certify_dense("fc0", tensors.fc0_weight, tensors.fc0_bias, WIDTH)?;
    certify_dense("fc1", tensors.fc1_weight, tensors.fc1_bias, FC1_INPUTS)?;
    certify_dense("fc2", tensors.fc2_weight, tensors.fc2_bias, FC2_INPUTS)
}

/// Per lane, the bias plus the `BASE_MAX_ACTIVE` largest and smallest feature weights
/// must stay within `i16`. A histogram of the bytes gives both without sorting.
fn certify_accumulator(weights: &[u8], biases: &[u8]) -> Result<(), NnueError> {
    debug_assert_eq!(weights.len(), BASE_INPUTS * WIDTH);
    let mut counts = vec![[0_u32; 256]; WIDTH];
    for row in weights.as_chunks::<WIDTH>().0 {
        for (count, &byte) in counts.iter_mut().zip(row) {
            count[usize::from(byte)] += 1;
        }
    }
    for (lane, (count, bias)) in counts.iter().zip(biases.as_chunks::<2>().0).enumerate() {
        let bias = i128::from(i16::from_le_bytes(*bias));
        let extreme = |sign: i128| {
            let mut room = BASE_MAX_ACTIVE as u32;
            let mut sum = 0_i128;
            for magnitude in (1..=i8::MAX).rev() {
                let value = sign * i128::from(magnitude);
                // The byte of `value` as an `i8`.
                let taken = count[usize::from(value as u8)].min(room);
                sum += i128::from(taken) * value;
                room -= taken;
            }
            sum
        };
        let (low, high) = (bias + extreme(-1), bias + extreme(1));
        if low < i128::from(i16::MIN) || high > i128::from(i16::MAX) {
            return Err(invalid(format!(
                "accumulator lane {lane} can reach [{low}, {high}], outside i16"
            )));
        }
    }
    Ok(())
}

/// Per bucket, both extreme sums and the difference of two perspectives must fit `i32`.
fn certify_psqt(weights: &[u8]) -> Result<(), NnueError> {
    let weights = tensors::read_i32s(weights);
    for bucket in 0..BUCKETS {
        let mut column: Vec<i32> = weights
            .iter()
            .skip(bucket)
            .step_by(BUCKETS)
            .copied()
            .collect();
        column.sort_unstable();
        let extreme = column.iter().take(BASE_MAX_ACTIVE);
        let low: i128 = extreme.map(|&w| i128::from(w.min(0))).sum();
        let extreme = column.iter().rev().take(BASE_MAX_ACTIVE);
        let high: i128 = extreme.map(|&w| i128::from(w.max(0))).sum();
        let max = i128::from(i32::MAX);
        if low < i128::from(i32::MIN) || high > max || high - low > max {
            return Err(invalid(format!(
                "PSQT bucket {bucket} can reach [{low}, {high}], too wide for i32"
            )));
        }
    }
    Ok(())
}

/// Every input of a row can be active at once, so the bound runs over the whole row.
fn certify_dense(
    name: &str,
    weights: &[u8],
    biases: &[u8],
    inputs: usize,
) -> Result<(), NnueError> {
    let biases = tensors::read_i32s(biases);
    for (row, (weights, bias)) in weights.chunks_exact(inputs).zip(biases).enumerate() {
        let (mut low, mut high) = (i128::from(bias), i128::from(bias));
        for &weight in weights {
            let product = i128::from(weight.cast_signed()) * MAX_INPUT;
            low += product.min(0);
            high += product.max(0);
        }
        if low < i128::from(i32::MIN) || high > i128::from(i32::MAX) {
            return Err(invalid(format!(
                "{name} row {row} can reach [{low}, {high}], outside i32"
            )));
        }
    }
    Ok(())
}
