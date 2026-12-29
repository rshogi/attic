//! The load-time lane reordering of the shapes that can run a sparse fc_0.

use crate::types::{NetDims, NnueNetwork};

/// `net` in the lane order that makes fc_0's sparse input sparser ([`crate::lane_order`]),
/// where this build runs the sparse fc_0 and `net` has this build's dimensions; otherwise `net`
/// as the file lays it out. A file read against other dimensions (the loader tests do that)
/// is never evaluated, and a dense fc_0 gains nothing from the order.
pub(super) fn reorder_lanes_if_sparse(net: NnueNetwork, dims: &NetDims) -> NnueNetwork {
    if crate::network::SPARSE_FC_0
        && dims_match_build(dims)
        && net.stacks.iter().all(|s| !s.fc_0_weights_col.is_empty())
    {
        crate::lane_order::reorder(net)
    } else {
        net
    }
}

/// Whether `dims` are the dimensions this build evaluates.
fn dims_match_build(dims: &NetDims) -> bool {
    let own = NetDims::STANDARD;
    (
        dims.hidden_size,
        dims.num_features,
        dims.layer_stacks,
        dims.fc_0_output,
        dims.fc_0_padded_input,
        dims.fc_1_output,
        dims.fc_1_padded_input,
        dims.fc_2_output,
        dims.fc_2_padded_input,
        dims.threat_rows,
    ) == (
        own.hidden_size,
        own.num_features,
        own.layer_stacks,
        own.fc_0_output,
        own.fc_0_padded_input,
        own.fc_1_output,
        own.fc_1_padded_input,
        own.fc_2_output,
        own.fc_2_padded_input,
        own.threat_rows,
    )
}
