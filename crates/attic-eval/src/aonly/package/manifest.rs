//! The canonical JSON manifest: exact keys, strict integers, entry ranges and digests.
//!
//! Re-serializing the parsed [`Value`] and comparing bytes rejects whitespace, key order,
//! needless escapes and duplicate keys at once. It relies on `serde_json` keeping objects
//! sorted, i.e. on `preserve_order` being off; a test swaps two keys to notice otherwise.

use std::ops::Range;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::descriptor::{self, TENSORS};
use super::invalid;
use crate::NnueError;

const PROGRESS_NAME: &str = "kp-progress.bin";

/// The nine tensors as row-major little-endian bytes, without their padding.
pub(super) struct Tensors<'a> {
    pub(super) ft_base_weight: &'a [u8],
    pub(super) ft_bias: &'a [u8],
    pub(super) psqt_weight: &'a [u8],
    pub(super) fc0_weight: &'a [u8],
    pub(super) fc0_bias: &'a [u8],
    pub(super) fc1_weight: &'a [u8],
    pub(super) fc1_bias: &'a [u8],
    pub(super) fc2_weight: &'a [u8],
    pub(super) fc2_bias: &'a [u8],
}

pub(super) struct Entries<'a> {
    pub(super) tensors: Tensors<'a>,
    pub(super) progress: &'a [u8],
}

pub(super) fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

pub(super) fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Verifies the manifest against the payload and returns the entries it describes.
pub(super) fn read<'a>(manifest: &[u8], payload: &'a [u8]) -> Result<Entries<'a>, NnueError> {
    let value: Value = serde_json::from_slice(manifest)
        .map_err(|error| invalid(format!("manifest is not valid JSON: {error}")))?;
    let canonical = serde_json::to_vec(&value)
        .map_err(|error| invalid(format!("manifest cannot be re-serialized: {error}")))?;
    if canonical != manifest {
        return Err(invalid("manifest is not canonical JSON"));
    }
    let root = object(
        &value,
        "manifest",
        &[
            "auxiliary_artifacts",
            "evaluation_descriptor",
            "evaluation_spec_hash",
            "payload_digest",
            "provenance",
            "required_features",
            "schema_version",
            "tensors",
        ],
    )?;
    expect(&root["schema_version"], &json!(1), "schema_version")?;
    expect(&root["required_features"], &json!([]), "required_features")?;
    check_provenance(&root["provenance"])?;
    check_descriptor(&root["evaluation_descriptor"])?;
    if root["evaluation_descriptor"]["tensors"] != root["tensors"] {
        return Err(invalid("the two tensor tables of the manifest differ"));
    }
    let spec_hash = hex(&descriptor::evaluation_spec_hash());
    if root["evaluation_spec_hash"].as_str() != Some(&spec_hash) {
        return Err(invalid(
            "evaluation_spec_hash does not match the descriptor",
        ));
    }
    if root["payload_digest"].as_str() != Some(&hex(&sha256(payload))) {
        return Err(invalid("payload digest mismatch"));
    }

    let mut ranges = Vec::with_capacity(TENSORS.len() + 1);
    let tensors = read_tensors(&root["tensors"], payload, &mut ranges)?;
    let progress = read_auxiliary(&root["auxiliary_artifacts"], payload, &mut ranges)?;
    check_coverage(ranges, payload)?;
    Ok(Entries { tensors, progress })
}

fn check_provenance(value: &Value) -> Result<(), NnueError> {
    const DIGESTS: [&str; 4] = [
        "export_spec_hash",
        "source_checkpoint_digest",
        "source_plan_hash",
        "training_spec_hash",
    ];
    let mut keys = DIGESTS.to_vec();
    keys.push("source_dataset_identity");
    let provenance = object(value, "provenance", &keys)?;
    for key in DIGESTS {
        let is_digest = provenance[key].as_str().is_some_and(|text| {
            text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        });
        if !is_digest {
            return Err(invalid(format!(
                "provenance.{key} is not a lowercase SHA-256"
            )));
        }
    }
    if !provenance["source_dataset_identity"].is_string() {
        return Err(invalid(
            "provenance.source_dataset_identity is not a string",
        ));
    }
    Ok(())
}

/// The tensor table of the descriptor is checked by [`read_tensors`] through the root's.
fn check_descriptor(value: &Value) -> Result<(), NnueError> {
    let fields = object(
        value,
        "evaluation_descriptor",
        &[
            "feature_schema",
            "integer_evaluation",
            "recipe_id",
            "recipe_version",
            "schema_version",
            "tensors",
        ],
    )?;
    for (key, expected) in [
        ("recipe_id", json!(descriptor::RECIPE_ID)),
        ("recipe_version", json!(descriptor::RECIPE_VERSION)),
        ("schema_version", json!(descriptor::SCHEMA_VERSION)),
        ("feature_schema", descriptor::feature_schema()),
        ("integer_evaluation", descriptor::integer_evaluation()),
    ] {
        expect(&fields[key], &expected, key)?;
    }
    Ok(())
}

fn read_tensors<'a>(
    value: &Value,
    payload: &'a [u8],
    ranges: &mut Vec<Range<usize>>,
) -> Result<Tensors<'a>, NnueError> {
    let Some(entries) = value.as_array().filter(|list| list.len() == TENSORS.len()) else {
        return Err(invalid("manifest must list exactly nine tensors"));
    };
    let mut data = [&payload[..0]; TENSORS.len()];
    for ((spec, entry), slot) in TENSORS.iter().zip(entries).zip(&mut data) {
        let name = spec.name;
        let fields = object(
            entry,
            name,
            &[
                "digest", "dtype", "length", "name", "offset", "padding", "role", "scale", "shape",
            ],
        )?;
        for (key, expected) in spec.fixed_fields() {
            if fields[key] != expected {
                return Err(invalid(format!("tensor {name}: unexpected {key}")));
            }
        }
        let range = entry_range(name, fields, payload.len())?;
        let data_len = spec.data_len();
        if uint(fields, "padding", name)?
            .checked_add(data_len as u64)
            .is_none_or(|total| total != range.len() as u64)
        {
            return Err(invalid(format!(
                "tensor {name}: length does not match its shape and padding"
            )));
        }
        let bytes = &payload[range.clone()];
        if bytes[data_len..].iter().any(|&byte| byte != 0) {
            return Err(invalid(format!("tensor {name}: padding is not zero")));
        }
        check_entry_digest(name, fields, bytes)?;
        *slot = &bytes[..data_len];
        ranges.push(range);
    }
    let [
        ft_base_weight,
        ft_bias,
        psqt_weight,
        fc0_weight,
        fc0_bias,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
    ] = data;
    Ok(Tensors {
        ft_base_weight,
        ft_bias,
        psqt_weight,
        fc0_weight,
        fc0_bias,
        fc1_weight,
        fc1_bias,
        fc2_weight,
        fc2_bias,
    })
}

fn read_auxiliary<'a>(
    value: &Value,
    payload: &'a [u8],
    ranges: &mut Vec<Range<usize>>,
) -> Result<&'a [u8], NnueError> {
    let Some([entry]) = value.as_array().map(Vec::as_slice) else {
        return Err(invalid(
            "manifest must list exactly one artifact, kp-progress.bin",
        ));
    };
    let fields = object(
        entry,
        PROGRESS_NAME,
        &["digest", "length", "media_type", "name", "offset"],
    )?;
    expect(&fields["name"], &json!(PROGRESS_NAME), "artifact name")?;
    if fields["media_type"].as_str().is_none_or(str::is_empty) {
        return Err(invalid("kp-progress.bin has no media_type"));
    }
    let range = entry_range(PROGRESS_NAME, fields, payload.len())?;
    let bytes = &payload[range.clone()];
    check_entry_digest(PROGRESS_NAME, fields, bytes)?;
    ranges.push(range);
    Ok(bytes)
}

/// Entries may not overlap, and every payload byte outside them must be zero.
fn check_coverage(mut ranges: Vec<Range<usize>>, payload: &[u8]) -> Result<(), NnueError> {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.push(payload.len()..payload.len());
    let mut covered = 0;
    for range in ranges {
        if range.start < covered {
            return Err(invalid("payload entries overlap"));
        }
        if payload[covered..range.start].iter().any(|&byte| byte != 0) {
            return Err(invalid("payload bytes outside the entries are not zero"));
        }
        covered = range.end;
    }
    Ok(())
}

fn object<'a>(
    value: &'a Value,
    context: &str,
    keys: &[&str],
) -> Result<&'a Map<String, Value>, NnueError> {
    value
        .as_object()
        .filter(|map| map.len() == keys.len() && keys.iter().all(|&key| map.contains_key(key)))
        .ok_or_else(|| {
            invalid(format!(
                "{context} must be an object with exactly the keys {keys:?}"
            ))
        })
}

/// `Value` equality is strict about number kinds: `1.0` is not `1`.
fn expect(found: &Value, expected: &Value, context: &str) -> Result<(), NnueError> {
    if found == expected {
        Ok(())
    } else {
        Err(invalid(format!("unexpected {context}")))
    }
}

fn uint(fields: &Map<String, Value>, key: &str, name: &str) -> Result<u64, NnueError> {
    fields[key]
        .as_u64()
        .ok_or_else(|| invalid(format!("{name}: {key} is not an unsigned integer")))
}

fn entry_range(
    name: &str,
    fields: &Map<String, Value>,
    payload_len: usize,
) -> Result<Range<usize>, NnueError> {
    let offset = uint(fields, "offset", name)?;
    let length = uint(fields, "length", name)?;
    offset
        .checked_add(length)
        .filter(|&end| end <= payload_len as u64)
        .map(|end| offset as usize..end as usize)
        .ok_or_else(|| invalid(format!("{name}: entry lies outside the payload")))
}

fn check_entry_digest(
    name: &str,
    fields: &Map<String, Value>,
    bytes: &[u8],
) -> Result<(), NnueError> {
    if fields["digest"].as_str() == Some(&hex(&sha256(bytes))) {
        Ok(())
    } else {
        Err(invalid(format!("{name}: digest mismatch")))
    }
}
