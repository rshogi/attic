//! The portable kernels, written as the network defines them: what a target without a
//! vector backend runs, and what the tests hold every backend to.

use super::super::{Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};
use super::{BLOCK, PooledInput, blocks};

pub(crate) fn update(
    dst: &mut Column,
    src: &Column,
    removed: &[&CompactColumn],
    added: &[&CompactColumn],
) {
    dst.0 = src.0;
    for column in removed {
        for (value, &weight) in dst.0.iter_mut().zip(&column.0) {
            *value = value.wrapping_sub(i16::from(weight));
        }
    }
    for column in added {
        for (value, &weight) in dst.0.iter_mut().zip(&column.0) {
            *value = value.wrapping_add(i16::from(weight));
        }
    }
}

pub(crate) fn pool_nnz(accumulators: [&Column; 2], out: &mut PooledInput) {
    let halves = out.bytes.as_chunks_mut::<{ WIDTH / 2 }>().0;
    for (half, accumulator) in halves.iter_mut().zip(accumulators) {
        let (left, right) = accumulator.0.split_at(WIDTH / 2);
        for ((byte, &a), &b) in half.iter_mut().zip(left).zip(right) {
            *byte = (i32::from(a).clamp(0, 255) * i32::from(b).clamp(0, 255) / 512) as u8;
        }
    }
    out.nnz_len = 0;
    for (group, bytes) in out.bytes.as_chunks::<4>().0.iter().enumerate() {
        if *bytes != [0; 4] {
            out.nnz[out.nnz_len] = group as u16;
            out.nnz_len += 1;
        }
    }
}

/// Adds one input group's products to the 32 outputs.
fn add_group(out: &mut [i32; HIDDEN], block: &[i8; BLOCK], input: &[u8; 4]) {
    for (value, weights) in out.iter_mut().zip(block.as_chunks::<4>().0) {
        for (&weight, &byte) in weights.iter().zip(input) {
            *value = value.wrapping_add(i32::from(weight) * i32::from(byte));
        }
    }
}

pub(crate) fn dense_sparse(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; WIDTH],
    nnz: &[u16],
    out: &mut [i32; HIDDEN],
) {
    let (blocks, groups) = (blocks(weights, WIDTH), input.as_chunks().0);
    *out = *bias;
    for &group in nnz {
        add_group(
            out,
            &blocks[usize::from(group)],
            &groups[usize::from(group)],
        );
    }
}

pub(crate) fn dense_all<const IN: usize>(
    weights: &[i8],
    bias: &[i32; HIDDEN],
    input: &[u8; IN],
    out: &mut [i32; HIDDEN],
) {
    const { assert!(IN.is_multiple_of(16)) };
    *out = *bias;
    for (block, group) in blocks(weights, IN).iter().zip(input.as_chunks().0) {
        add_group(out, block, group);
    }
}

pub(crate) fn activate<const SCALE_BITS: u32>(input: &[i32; HIDDEN], out: &mut [u8; FC1_INPUTS]) {
    const { assert!(SCALE_BITS == 6 || SCALE_BITS == 7) };
    let (square, linear) = out.split_at_mut(HIDDEN);
    for ((&z, square), linear) in input.iter().zip(square).zip(linear) {
        let wide = i64::from(z);
        *square = ((wide * wide) >> (2 * SCALE_BITS + 7)).clamp(0, 127) as u8;
        *linear = (z >> SCALE_BITS).clamp(0, 127) as u8;
    }
}

pub(crate) fn dot128(weights: &[i8; FC2_INPUTS], input: &[u8; FC2_INPUTS]) -> i32 {
    let products = weights.iter().zip(input);
    products
        .map(|(&weight, &byte)| i32::from(weight) * i32::from(byte))
        .sum()
}

pub(crate) fn backend_name() -> &'static str {
    "scalar"
}
