//! Strict loader for the `RSNNPKG` v1 container holding an `aonly1024_i8_progress8_v1`
//! network, after the reader of `rsshogi-nnue-mini` (MIT).
//!
//! The container is a 28-byte header (magic, version, flags, manifest length, payload
//! length), a canonical JSON manifest and the payload. Nothing is decoded before the
//! manifest, every digest and the numeric ranges of the weights have been checked.
//!
//! - `manifest`: canonical JSON, exact keys, entry ranges and digests
//! - `descriptor`: the only evaluation descriptor accepted, and its hash
//! - `progress`: the `kp-progress.bin` artifact
//! - `range`: the certificate that the integer forward pass cannot overflow
//! - `tensors`: row-major payload bytes to the layouts the kernels read

mod descriptor;
mod manifest;
mod progress;
mod range;
mod tensors;
#[cfg(test)]
mod tests;

use crate::NnueError;

use super::{BUCKETS, Column, CompactColumn, FC2_INPUTS, HIDDEN};

const MAGIC: &[u8; 8] = b"RSNNPKG\0";
const CONTAINER_VERSION: u16 = 1;
const HEADER_LEN: usize = 28;
/// The manifest of this recipe is about 6 KiB and its payload about 3.3 MB.
const MAX_MANIFEST_LEN: u64 = 1 << 20;
const MAX_PAYLOAD_LEN: u64 = 16 << 20;

/// The validated contents of one package.
#[derive(Debug)]
pub(crate) struct ParsedPackage {
    /// SHA-256 of the whole package file.
    pub(crate) digest: [u8; 32],
    /// One column per base feature; every entry is in `-127..=127`.
    pub(crate) ft_base_weight: Vec<CompactColumn>,
    pub(crate) ft_bias: Column,
    pub(crate) psqt_weight: Vec<[i32; BUCKETS]>,
    pub(crate) progress_weights: Vec<i32>,
    /// Per bucket, chunk-major `[input / 4][output][input % 4]`.
    pub(crate) fc0: Vec<Vec<i8>>,
    pub(crate) fc0_bias: Vec<[i32; HIDDEN]>,
    /// Per bucket, chunk-major like `fc0`.
    pub(crate) fc1: Vec<Vec<i8>>,
    pub(crate) fc1_bias: Vec<[i32; HIDDEN]>,
    pub(crate) fc2: Vec<[i8; FC2_INPUTS]>,
    pub(crate) fc2_bias: Vec<i32>,
}

/// Parses and verifies a whole package.
pub(crate) fn parse_package_bytes(bytes: &[u8]) -> Result<ParsedPackage, NnueError> {
    parse_pinned(bytes, progress::PROGRESS_SHA256)
}

/// [`parse_package_bytes`] with the pinned digest of `kp-progress.bin` as a parameter, so
/// that the tests can build packages without the real artifact.
fn parse_pinned(bytes: &[u8], progress_sha256: &str) -> Result<ParsedPackage, NnueError> {
    let (manifest_bytes, payload) = split_container(bytes)?;
    let entries = manifest::read(manifest_bytes, payload)?;
    let progress_weights = progress::parse(entries.progress, progress_sha256)?;
    range::certify(&entries.tensors)?;
    Ok(tensors::decode(
        manifest::sha256(bytes),
        &entries.tensors,
        progress_weights,
    ))
}

/// Checks the fixed header and returns the manifest and payload it delimits.
fn split_container(bytes: &[u8]) -> Result<(&[u8], &[u8]), NnueError> {
    let Some((header, body)) = bytes.split_first_chunk::<HEADER_LEN>() else {
        return Err(invalid("package is shorter than the fixed header"));
    };
    if header[..8] != MAGIC[..] {
        return Err(invalid("package magic is not RSNNPKG"));
    }
    let version = u16::from_le_bytes([header[8], header[9]]);
    if version != CONTAINER_VERSION {
        return Err(invalid(format!("unsupported container version {version}")));
    }
    let flags = u16::from_le_bytes([header[10], header[11]]);
    if flags != 0 {
        return Err(invalid(format!(
            "container flags must be zero, found {flags:#06x}"
        )));
    }
    let length = |at: usize| u64::from_le_bytes(std::array::from_fn(|i| header[at + i]));
    let (manifest_len, payload_len) = (length(12), length(20));
    if manifest_len > MAX_MANIFEST_LEN || payload_len > MAX_PAYLOAD_LEN {
        return Err(invalid(format!(
            "declared lengths are too large: manifest {manifest_len}, payload {payload_len}"
        )));
    }
    // Both lengths are bounded above, so neither the sum nor the casts can overflow.
    if manifest_len + payload_len != body.len() as u64 {
        return Err(invalid(format!(
            "package is truncated or has trailing data: declared {} bytes after the header, \
             found {}",
            manifest_len + payload_len,
            body.len()
        )));
    }
    Ok(body.split_at(manifest_len as usize))
}

fn invalid(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}
