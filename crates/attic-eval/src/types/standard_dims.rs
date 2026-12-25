//! The named dimensions of YaneuraOu's standard shapes, for [`NetDims`].

use super::NetDims;

impl NetDims {
    /// `NNUE_kp_256x2_32_32` — YaneuraOu's `FeatureSet<K, P>` at 256.
    ///
    /// Spelled out rather than built from the constants above, the same way
    /// [`HALFKA2304`](NetDims::HALFKA2304) is, so that the value is the same
    /// whichever shape the crate was compiled for.
    ///
    /// Two things differ from every SFNN shape and both are visible here: one
    /// dense stack instead of nine, and `fc_0_padded_input` at twice
    /// `hidden_size` because the perspectives are concatenated rather than
    /// multiplied together. The layout these produce consumes a real
    /// `nn.bin` — 893,917 bytes — to the byte.
    pub const KP256: NetDims = NetDims {
        hidden_size: 256,
        num_features: 1_710,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 512,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_256x2_32_32` — `HalfKP<Side::kFriend>` at 256.
    ///
    /// [`KP256`](NetDims::KP256) with a wider transformer and nothing else
    /// changed. 125,388 rows, which is one short of what Manaka trains: see
    /// [`NUM_FEATURES`]. Checked against `halfkp256/hao/nn.bin` at 64,217,066
    /// bytes.
    pub const HALFKP256: NetDims = NetDims {
        hidden_size: 256,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 512,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_128x2_32_32` — [`HALFKP256`](NetDims::HALFKP256) at half the
    /// transformer width, so fc_0 reads 256 and nothing else changes.
    ///
    /// Checked against `halfkp128/kiouai/nn.bin` at 32,109,309 bytes: the
    /// transformer's 125,388 rows and 128 biases, then 9,508 bytes of dense
    /// layers behind the two hashes.
    pub const HALFKP128: NetDims = NetDims {
        hidden_size: 128,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 32,
        fc_0_padded_input: 256,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_768x2_16_64` — the AobaNNUE shape.
    ///
    /// Two things move against the 256 shape besides the width. fc_0 has sixteen
    /// outputs, not thirty-two, so fc_1 reads sixteen bytes of a row that is
    /// still padded to thirty-two. And fc_1 has sixty-four outputs, so fc_2 reads
    /// sixty-four. Checked against `halfkp768/aoba/nn.bin` at 192,624,720
    /// bytes: 27,012 bytes of dense layers behind the two hashes. The file's
    /// architecture string still says `256x2`; its hashes and its size say 768.
    pub const HALFKP768: NetDims = NetDims {
        hidden_size: 768,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 16,
        fc_0_padded_input: 1_536,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_1024x2_8_32` — `HalfKP<Side::kFriend>` at 1024 (Lí).
    ///
    /// fc_0 has eight outputs, so fc_1 reads eight bytes of a row padded to
    /// thirty-two. Checked against Lí's `nn.bin` at 256,814,475 bytes: 17,604
    /// bytes of dense layers behind the two hashes.
    pub const HALFKP1024: NetDims = NetDims {
        hidden_size: 1_024,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 8,
        fc_0_padded_input: 2_048,
        fc_1_output: 32,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 32,
        threat_rows: 0,
    };

    /// `NNUE_halfkp_512x2_8_64` — `HalfKP<Side::kFriend>` at 512 (Shinden 3).
    ///
    /// Eight fc_0 outputs as in [`HALFKP1024`](NetDims::HALFKP1024), and sixty-four
    /// fc_1 outputs. Checked against Shinden 3's `nn.bin` at 128,409,130 bytes:
    /// 10,596 bytes of dense layers behind the two hashes.
    pub const HALFKP512: NetDims = NetDims {
        hidden_size: 512,
        num_features: 125_388,
        layer_stacks: 1,
        fc_0_output: 8,
        fc_0_padded_input: 1_024,
        fc_1_output: 64,
        fc_1_padded_input: 32,
        fc_2_output: 1,
        fc_2_padded_input: 64,
        threat_rows: 0,
    };

    /// `NNUE_halfkpe9_256x2_32_32` — `HalfKPE9<Side::kFriend>` at 256.
    ///
    /// [`HALFKP256`](NetDims::HALFKP256) with nine times the rows and nothing else
    /// changed, the three hashes included: only the size of the file and its
    /// architecture string tell the two apart. Checked against tttak's `nn.bin` at
    /// 577,806,317 bytes.
    pub const HALFKPE9_256: NetDims = NetDims {
        num_features: 1_128_492,
        ..NetDims::HALFKP256
    };
}
