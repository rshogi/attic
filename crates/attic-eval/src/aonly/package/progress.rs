//! The `kp-progress.bin` artifact: a 32-byte header and one `i32` per KP progress input.

use super::super::{BUCKETS, PROGRESS_INPUTS};
use super::{invalid, manifest, tensors};
use crate::NnueError;

/// The bucket thresholds are fixed in the code, so the weights they were fitted to are
/// pinned too.
pub(super) const PROGRESS_SHA256: &str =
    "441b3dd485a32f48d6065f794df3b54d6aae9ac08514f5c3b22ca43f3ef04bb9";

pub(super) const MAGIC: &[u8; 8] = b"RSKPPRG2";
pub(super) const VERSION: u32 = 2;
pub(super) const FRACTION_BITS: u32 = 16;
pub(super) const HEADER_LEN: usize = 32;

pub(super) fn parse(bytes: &[u8], expected_sha256: &str) -> Result<Vec<i32>, NnueError> {
    if bytes.len() != HEADER_LEN + PROGRESS_INPUTS * 4 {
        return Err(invalid("kp-progress.bin has the wrong length"));
    }
    let (header, weights) = bytes.split_at(HEADER_LEN);
    if header[..8] != MAGIC[..] {
        return Err(invalid("kp-progress.bin has the wrong magic"));
    }
    let fields = [
        VERSION,
        PROGRESS_INPUTS as u32,
        BUCKETS as u32,
        FRACTION_BITS,
    ];
    let found = tensors::read_i32s(&header[8..24]);
    if found
        .into_iter()
        .zip(fields)
        .any(|(found, expected)| found as u32 != expected)
        || header[24..].iter().any(|&byte| byte != 0)
    {
        return Err(invalid("kp-progress.bin has an unexpected header"));
    }
    if manifest::hex(&manifest::sha256(bytes)) != expected_sha256 {
        return Err(invalid(
            "kp-progress.bin differs from the fixed progress artifact",
        ));
    }
    Ok(tensors::read_i32s(weights))
}
