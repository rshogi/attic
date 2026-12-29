//! A synthetic package: all-zero tensors and a progress artifact with a valid header,
//! whose digest stands in for the pinned one.

use serde_json::{Value, json};

use super::super::descriptor::{self, TENSORS};
use super::super::manifest::{hex, sha256};
use super::super::{ParsedPackage, parse_pinned, progress};
use crate::NnueError;
use crate::aonly::{BUCKETS, PROGRESS_INPUTS};

pub(super) struct Package {
    pub(super) manifest: Value,
    pub(super) payload: Vec<u8>,
}

impl Package {
    pub(super) fn new() -> Self {
        let mut payload = Vec::new();
        let mut tensors = Vec::new();
        for spec in &TENSORS {
            let mut entry = serde_json::Map::new();
            for (key, value) in spec.fixed_fields() {
                entry.insert(key.into(), value);
            }
            entry.insert("offset".into(), json!(payload.len()));
            entry.insert("length".into(), json!(spec.data_len()));
            entry.insert("padding".into(), json!(0));
            entry.insert("digest".into(), json!(""));
            tensors.push(Value::Object(entry));
            payload.resize(payload.len() + spec.data_len(), 0);
        }
        let artifact = progress_artifact();
        let auxiliary = json!([{
            "name": "kp-progress.bin",
            "media_type": "application/vnd.rsshogi.kp-progress-v2",
            "offset": payload.len(),
            "length": artifact.len(),
            "digest": "",
        }]);
        payload.extend(artifact);
        let zero = "0".repeat(64);
        let mut package = Self {
            manifest: json!({
                "schema_version": 1,
                "required_features": [],
                "evaluation_spec_hash": hex(&descriptor::evaluation_spec_hash()),
                "evaluation_descriptor": {
                    "schema_version": 1,
                    "recipe_id": descriptor::RECIPE_ID,
                    "recipe_version": 1,
                    "feature_schema": descriptor::feature_schema(),
                    "integer_evaluation": descriptor::integer_evaluation(),
                    "tensors": [],
                },
                "provenance": {
                    "training_spec_hash": zero,
                    "export_spec_hash": zero,
                    "source_plan_hash": zero,
                    "source_checkpoint_digest": zero,
                    "source_dataset_identity": "synthetic",
                },
                "tensors": tensors,
                "auxiliary_artifacts": auxiliary,
                "payload_digest": "",
            }),
            payload,
        };
        package.seal();
        package
    }

    /// Recomputes every digest from the payload and copies the tensor table into the
    /// descriptor, so that an edit reaches the check it is aimed at.
    pub(super) fn seal(&mut self) {
        for table in ["tensors", "auxiliary_artifacts"] {
            let Some(entries) = self.manifest[table].as_array_mut() else {
                continue;
            };
            for entry in entries {
                let range = entry["offset"].as_u64().zip(entry["length"].as_u64());
                let bytes = range.and_then(|(offset, length)| {
                    let end = offset.checked_add(length)?;
                    self.payload.get(offset as usize..end as usize)
                });
                if let Some(bytes) = bytes {
                    entry["digest"] = json!(hex(&sha256(bytes)));
                }
            }
        }
        self.manifest["evaluation_descriptor"]["tensors"] = self.manifest["tensors"].clone();
        self.manifest["payload_digest"] = json!(hex(&sha256(&self.payload)));
    }

    pub(super) fn tensor_offset(&self, name: &str) -> usize {
        let entries = self.manifest["tensors"].as_array().unwrap();
        let entry = entries.iter().find(|entry| entry["name"] == name).unwrap();
        entry["offset"].as_u64().unwrap() as usize
    }

    pub(super) fn set(&mut self, name: &str, byte: usize, value: &[u8]) {
        let at = self.tensor_offset(name) + byte;
        self.payload[at..at + value.len()].copy_from_slice(value);
    }

    pub(super) fn artifact_offset(&self) -> usize {
        self.manifest["auxiliary_artifacts"][0]["offset"]
            .as_u64()
            .unwrap() as usize
    }

    pub(super) fn bytes(&self) -> Vec<u8> {
        encode(&serde_json::to_vec(&self.manifest).unwrap(), &self.payload)
    }

    /// Parses `bytes`, pinning the digest of the synthetic artifact.
    pub(super) fn parse_bytes(&self, bytes: &[u8]) -> Result<ParsedPackage, NnueError> {
        parse_pinned(bytes, &hex(&sha256(&progress_artifact())))
    }

    pub(super) fn parse(&mut self) -> Result<ParsedPackage, NnueError> {
        self.seal();
        self.parse_bytes(&self.bytes())
    }
}

pub(super) fn encode(manifest: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut bytes = b"RSNNPKG\0\x01\0\0\0".to_vec();
    bytes.extend((manifest.len() as u64).to_le_bytes());
    bytes.extend((payload.len() as u64).to_le_bytes());
    bytes.extend_from_slice(manifest);
    bytes.extend_from_slice(payload);
    bytes
}

pub(super) fn progress_artifact() -> Vec<u8> {
    let mut bytes = progress::MAGIC.to_vec();
    for field in [
        progress::VERSION,
        PROGRESS_INPUTS as u32,
        BUCKETS as u32,
        progress::FRACTION_BITS,
    ] {
        bytes.extend(field.to_le_bytes());
    }
    bytes.resize(progress::HEADER_LEN, 0);
    for index in 0..PROGRESS_INPUTS {
        bytes.extend((index as i32 - 5).to_le_bytes());
    }
    bytes
}
