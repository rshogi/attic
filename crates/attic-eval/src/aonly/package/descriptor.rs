//! The one evaluation descriptor this build accepts, and its domain-separated hash.

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::super::{BASE_INPUTS, BUCKETS, FC1_INPUTS, FC2_INPUTS, HIDDEN, WIDTH};

pub(super) const SCHEMA_VERSION: u32 = 1;
pub(super) const RECIPE_ID: &str = "aonly1024_i8_progress8_v1";
pub(super) const RECIPE_VERSION: u32 = 1;
/// Protocol identifier; changing it changes every derived `evaluation_spec_hash`.
const HASH_DOMAIN: &str = "rsnn/evaluation-spec";

pub(super) struct TensorSpec {
    pub(super) name: &'static str,
    role: &'static str,
    role_tag: u8,
    dtype: &'static str,
    dtype_tag: u8,
    width: usize,
    shape: &'static [usize],
    /// The scale is `1 / scale_denominator`.
    scale_denominator: u64,
}

impl TensorSpec {
    pub(super) fn data_len(&self) -> usize {
        self.shape.iter().product::<usize>() * self.width
    }

    /// The manifest fields that do not depend on the trained weights.
    pub(super) fn fixed_fields(&self) -> [(&'static str, Value); 5] {
        [
            ("name", json!(self.name)),
            ("role", json!(self.role)),
            ("dtype", json!(self.dtype)),
            ("shape", json!(self.shape)),
            (
                "scale",
                json!({"numerator": 1, "denominator": self.scale_denominator}),
            ),
        ]
    }
}

macro_rules! tensor {
    ($name:literal, $role:tt, $dtype:tt, $shape:expr, $scale:literal) => {{
        let (role, role_tag) = $role;
        let (dtype, dtype_tag, width) = $dtype;
        TensorSpec {
            name: $name,
            role,
            role_tag,
            dtype,
            dtype_tag,
            width,
            shape: $shape,
            scale_denominator: $scale,
        }
    }};
}

const FT: (&str, u8) = ("feature_transformer", 1);
const HIDDEN_WEIGHT: (&str, u8) = ("hidden_weight", 2);
const HIDDEN_BIAS: (&str, u8) = ("hidden_bias", 3);
const OUTPUT_WEIGHT: (&str, u8) = ("output_weight", 4);
const OUTPUT_BIAS: (&str, u8) = ("output_bias", 5);
const PSQT: (&str, u8) = ("psqt", 6);

const I8: (&str, u8, usize) = ("i8", 1, 1);
const I16: (&str, u8, usize) = ("i16", 2, 2);
const I32: (&str, u8, usize) = ("i32", 3, 4);

/// The tensor table in manifest order.
#[rustfmt::skip]
pub(super) const TENSORS: [TensorSpec; 9] = [
    tensor!("ft_base_weight", FT, I8, &[BASE_INPUTS, WIDTH], 256),
    tensor!("ft_bias", FT, I16, &[WIDTH], 256),
    tensor!("psqt_weight", PSQT, I32, &[BASE_INPUTS, BUCKETS], 9_600),
    tensor!("fc0_weight", HIDDEN_WEIGHT, I8, &[BUCKETS, HIDDEN, WIDTH], 128),
    tensor!("fc0_bias", HIDDEN_BIAS, I32, &[BUCKETS, HIDDEN], 16_384),
    tensor!("fc1_weight", HIDDEN_WEIGHT, I8, &[BUCKETS, HIDDEN, FC1_INPUTS], 64),
    tensor!("fc1_bias", HIDDEN_BIAS, I32, &[BUCKETS, HIDDEN], 8_192),
    tensor!("fc2_weight", OUTPUT_WEIGHT, I8, &[BUCKETS, 1, FC2_INPUTS], 128),
    tensor!("fc2_bias", OUTPUT_BIAS, I32, &[BUCKETS, 1], 16_384),
];

pub(super) fn feature_schema() -> Value {
    json!({
        "id": "aonly_shogi",
        "version": 1,
        "perspective": "friend_enemy_rotate180",
        "blocks": [{
            "name": "base",
            "feature_count": BASE_INPUTS,
            "indexing": "aonly_full14_unaryhand_v1",
        }],
        "bucket_rule": "kp_absolute_progress_q16_v2",
    })
}

pub(super) fn integer_evaluation() -> Value {
    json!({
        "accumulator_bits": 32,
        "intermediate_bits": 64,
        "activation": {
            "feature_transform": "pairwise_product_pool_clamp_0_255_divide_512",
            "first_clamp": {"numerator": 255, "denominator": 256},
            "first_shift": 7,
            "second_clamp": {"numerator": 127, "denominator": 128},
            "second_shift": 6,
        },
        "positive_skip_channel": 30,
        "negative_skip_channel": 31,
        "output_multiplier": 9_600,
        "output_divisor": 16_384,
        "division": "multiply_then_truncate_toward_zero",
        "psqt_addition": "halved_perspective_difference_after_positional_scaling",
        "output_units": "engine_value",
        "engine_scale": {"numerator": 1, "denominator": 1},
    })
}

/// The binary encoding the hash is taken over: little-endian integers, and byte strings
/// prefixed with their `u64` length.
struct Encoder(Sha256);

impl Encoder {
    fn raw(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn u64(&mut self, value: u64) {
        self.raw(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.raw(&value.to_le_bytes());
    }

    fn string(&mut self, value: &str) {
        self.u64(value.len() as u64);
        self.raw(value.as_bytes());
    }

    // The values below come from the literals above, so their types are fixed.

    fn text(&mut self, value: &Value) {
        self.string(value.as_str().expect("descriptor string"));
    }

    fn uint(value: &Value) -> u64 {
        value.as_u64().expect("descriptor integer")
    }

    fn word(&mut self, value: &Value) {
        self.u32(u32::try_from(Self::uint(value)).expect("descriptor u32"));
    }

    fn rational(&mut self, value: &Value) {
        self.u64(Self::uint(&value["numerator"]));
        self.u64(Self::uint(&value["denominator"]));
    }
}

/// The hash of the accepted descriptor. A manifest whose descriptor passed the field
/// checks describes exactly this one.
pub(super) fn evaluation_spec_hash() -> [u8; 32] {
    let schema = feature_schema();
    let evaluation = integer_evaluation();
    let activation = &evaluation["activation"];
    let mut out = Encoder(Sha256::new());
    out.string(HASH_DOMAIN);
    out.u32(SCHEMA_VERSION);
    out.string(RECIPE_ID);
    out.u32(RECIPE_VERSION);

    out.text(&schema["id"]);
    out.word(&schema["version"]);
    out.text(&schema["perspective"]);
    let blocks = schema["blocks"].as_array().expect("descriptor blocks");
    out.u64(blocks.len() as u64);
    for block in blocks {
        out.text(&block["name"]);
        out.u64(Encoder::uint(&block["feature_count"]));
        out.text(&block["indexing"]);
    }
    out.text(&schema["bucket_rule"]);

    out.u64(TENSORS.len() as u64);
    for tensor in &TENSORS {
        out.string(tensor.name);
        out.raw(&[tensor.role_tag, tensor.dtype_tag]);
        out.u64(tensor.shape.len() as u64);
        for &dimension in tensor.shape {
            out.u64(dimension as u64);
        }
        out.u64(1);
        out.u64(tensor.scale_denominator);
    }

    for key in ["accumulator_bits", "intermediate_bits"] {
        let bits = u16::try_from(Encoder::uint(&evaluation[key])).expect("descriptor u16");
        out.raw(&bits.to_le_bytes());
    }
    out.text(&activation["feature_transform"]);
    out.rational(&activation["first_clamp"]);
    out.word(&activation["first_shift"]);
    out.rational(&activation["second_clamp"]);
    out.word(&activation["second_shift"]);
    out.word(&evaluation["positive_skip_channel"]);
    out.word(&evaluation["negative_skip_channel"]);
    out.u64(Encoder::uint(&evaluation["output_multiplier"]));
    out.u64(Encoder::uint(&evaluation["output_divisor"]));
    out.text(&evaluation["division"]);
    out.text(&evaluation["psqt_addition"]);
    out.text(&evaluation["output_units"]);
    out.rational(&evaluation["engine_scale"]);
    out.0.finalize().into()
}
