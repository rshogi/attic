//! Embedded host: NAGISA networks loaded as published, with the ninth layer stack that
//! 10.00beta asks to have cut off.
//!
//! `progress8ek` needs this in every build. `progress8kpabs` needs it only under `yo10`: a 9.96
//! build reads all nine stacks and refuses any other number.

use super::{ByteReader, NET_HASH};
#[cfg(feature = "sfnn_progress_ek")]
use crate::types::NnueNetworkBuilder;
use crate::types::{NetDims, NnueError};

/// The size of one layer stack in the file, hash word included.
fn stack_bytes(dims: &NetDims) -> usize {
    let layer = |out: usize, padded_in: usize| out * 4 + out * padded_in;
    4 + layer(dims.fc_0_output, dims.fc_0_padded_input)
        + layer(dims.fc_1_output, dims.fc_1_padded_input)
        + layer(dims.fc_2_output, dims.fc_2_padded_input)
}

/// Settle how many stacks a `progress8ek` file carries, with
/// `reader` at the first of them.
///
/// NAGISA V4 is published with nine, the last trained on mutual entering kings, and all nine
/// are read as 9.96 did. A file converted for 10.00beta (`docs/yaneuraou-10.md`) has eight and
/// says so in its header; its last stack is dropped from `builder`, and the evaluator then
/// picks by progress alone. A nine-stack header over eight stacks is a file cut short, and a
/// ninth stack that does not open with the stack hash is not one: both are refused. Every
/// other length is left to the stack reads and `assert_eof`, which refuse it.
#[cfg(feature = "sfnn_progress_ek")]
pub(super) fn fit_progress_stacks(
    reader: &ByteReader,
    builder: &mut NnueNetworkBuilder,
    dims: &NetDims,
    declares_nine_stacks: bool,
) -> Result<(), NnueError> {
    const NINE: usize = crate::progress::PROGRESS_BUCKETS;
    if dims.layer_stacks != NINE {
        return Ok(());
    }
    let stack = stack_bytes(dims);
    let rest = &reader.bytes[reader.pos..];
    if rest.len() == stack * (NINE - 1) {
        if declares_nine_stacks {
            return Err(NnueError::InvalidFormat {
                reason: "the header declares LayerStack=9 but the file ends after eight".into(),
            });
        }
        builder.drop_last_stack();
    } else if rest.len() == stack * NINE
        && !rest[stack * (NINE - 1)..].starts_with(&NET_HASH.to_le_bytes())
    {
        return Err(NnueError::InvalidFormat {
            reason: "the ninth layer stack does not open with the stack hash".into(),
        });
    }
    Ok(())
}

/// Step over the ninth layer stack of a NAGISA V3 file.
///
/// `progress8kpabs` never selects it, and 10.00beta asks for it to be cut off by hand
/// (`docs/yaneuraou-10.md`). Skipping it loads the same network from the file as published.
/// Only a remainder of exactly one stack that opens with the stack hash is skipped; anything
/// else still fails `assert_eof`. A 9.96 build has nine stacks to read and skips none.
#[cfg(all(feature = "yo10", not(feature = "sfnn_progress_ek")))]
pub(super) fn skip_ninth_stack(reader: &mut ByteReader, dims: &NetDims) -> Result<(), NnueError> {
    let stack = stack_bytes(dims);
    let is_stack = reader.bytes.len() - reader.pos == stack
        && reader.peek_slice(4) == Some(&NET_HASH.to_le_bytes()[..]);
    if is_stack {
        reader.read_slice(stack)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(all(feature = "yo10", not(feature = "sfnn_progress_ek")))]
    use super::super::ARCH_STRING;
    use super::super::parse_from_bytes;
    use super::super::tests::{TEST_DIMS, build_valid_bytes};
    use super::*;

    #[test]
    #[cfg(all(feature = "yo10", not(feature = "sfnn_progress_ek")))]
    fn one_extra_layer_stack_is_skipped_and_nothing_else_is() {
        let extra = |n: usize| NetDims {
            layer_stacks: TEST_DIMS.layer_stacks + n,
            ..TEST_DIMS
        };
        let parse = |bytes: &[u8]| parse_from_bytes(bytes, &TEST_DIMS, [0u8; 32]);

        let nine = build_valid_bytes(&extra(1), ARCH_STRING);
        let (net, warnings) = parse(&nine).expect("one extra stack is skipped");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);

        assert!(parse(&build_valid_bytes(&extra(2), ARCH_STRING)).is_err());
        assert!(parse(&nine[..nine.len() - 1]).is_err());
        let mut long = nine.clone();
        long.push(0);
        assert!(parse(&long).is_err());
        let mut wrong_hash = nine;
        let at = build_valid_bytes(&TEST_DIMS, ARCH_STRING).len();
        wrong_hash[at] ^= 1;
        assert!(parse(&wrong_hash).is_err());
    }

    /// Nine stacks are all kept, eight are accepted from a header that does not claim nine, and
    /// nothing else loads.
    #[test]
    #[cfg(feature = "sfnn_progress_ek")]
    fn progress8ek_keeps_the_ninth_stack_and_falls_back_only_to_a_true_eight() {
        const NINE_ARCH: &str = "Network=SFNN_HALFKAHM2_2304_15_64_K3K3{LayerStack=9}";
        const EIGHT_ARCH: &str = "Network=SFNN_HALFKAHM2_2304_15_64_K3K3{LayerStack=8}";
        let dims = |layer_stacks: usize| NetDims {
            layer_stacks,
            ..TEST_DIMS
        };
        let stack = stack_bytes(&TEST_DIMS);
        let parse = |bytes: &[u8]| parse_from_bytes(bytes, &dims(9), [0u8; 32]);

        // The last weight byte belongs to the ninth stack's fc_2.
        let mut nine = build_valid_bytes(&dims(9), NINE_ARCH);
        *nine.last_mut().unwrap() = 7;
        let (net, warnings) = parse(&nine).expect("the published layout loads");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(net.stacks.len(), 9);
        assert_eq!(net.stacks[8].fc_2_weights().last(), Some(&7));
        assert_eq!(net.replicate().stacks.len(), 9);

        let mut eight = build_valid_bytes(&dims(8), EIGHT_ARCH);
        *eight.last_mut().unwrap() = 5;
        let (net, warnings) = parse(&eight).expect("a true eight-stack file loads");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(net.stacks.len(), 8);
        assert_eq!(net.stacks[7].fc_2_weights().last(), Some(&5));
        assert_eq!(net.replicate().stacks.len(), 8);

        // A nine-stack file cut at a stack boundary, or anywhere else, is not an eight.
        assert!(parse(&nine[..nine.len() - stack]).is_err());
        assert!(parse(&nine[..nine.len() - 1]).is_err());
        assert!(parse(&eight[..eight.len() - 1]).is_err());
        for n in [0, 1, 7, 10] {
            let bytes = build_valid_bytes(&dims(n), EIGHT_ARCH);
            assert!(parse(&bytes).is_err(), "{n} stacks");
        }
        for file in [&nine, &eight] {
            let mut long = file.to_vec();
            long.push(0);
            assert!(parse(&long).is_err());
        }
        // One stack's worth of something else after the eighth.
        let mut wrong_hash = nine;
        let at = wrong_hash.len() - stack;
        wrong_hash[at] ^= 1;
        assert!(parse(&wrong_hash).is_err());
    }
}
