//! Decodes the verified row-major little-endian bytes into the layouts the kernels read.

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::ParsedPackage;
use super::manifest::Tensors;

pub(super) fn read_i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| i32::from_le_bytes(word))
        .collect()
}

/// Splits a flat `i32` tensor into one array of `N` per row.
fn rows<const N: usize>(bytes: &[u8]) -> Vec<[i32; N]> {
    read_i32s(bytes).as_chunks::<N>().0.to_vec()
}

/// Turns each bucket's `[output][input]` matrix into `[input / 4][output][input % 4]`,
/// so that one group of four input bytes meets all its weights contiguously.
fn chunk_major(bytes: &[u8], inputs: usize) -> Vec<Vec<i8>> {
    bytes
        .chunks_exact(HIDDEN * inputs)
        .map(|matrix| {
            let mut out = vec![0_i8; matrix.len()];
            for (output, row) in matrix.chunks_exact(inputs).enumerate() {
                for (input, &weight) in row.iter().enumerate() {
                    out[(input / 4) * HIDDEN * 4 + output * 4 + input % 4] = weight.cast_signed();
                }
            }
            out
        })
        .collect()
}

/// The lengths of all tensors were checked against their shapes by the manifest reader.
pub(super) fn decode(
    digest: [u8; 32],
    tensors: &Tensors<'_>,
    progress_weights: Vec<i32>,
) -> ParsedPackage {
    ParsedPackage {
        digest,
        ft_base_weight: tensors
            .ft_base_weight
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .map(|column| CompactColumn(column.map(u8::cast_signed)))
            .collect(),
        ft_bias: Column(std::array::from_fn(|i| {
            i16::from_le_bytes([tensors.ft_bias[2 * i], tensors.ft_bias[2 * i + 1]])
        })),
        psqt_weight: rows(tensors.psqt_weight),
        progress_weights,
        fc0: chunk_major(tensors.fc0_weight, WIDTH),
        fc0_bias: rows(tensors.fc0_bias),
        fc1: chunk_major(tensors.fc1_weight, FC1_INPUTS),
        fc1_bias: rows(tensors.fc1_bias),
        fc2: tensors
            .fc2_weight
            .as_chunks::<FC2_INPUTS>()
            .0
            .iter()
            .map(|row| row.map(u8::cast_signed))
            .collect(),
        fc2_bias: read_i32s(tensors.fc2_bias),
    }
}
