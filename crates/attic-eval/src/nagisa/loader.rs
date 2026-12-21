//! NAGISA-NNBIN v1 container reader (plaintext, not stock NNUE).
//!
//! Ported from the reference engine's `nn_bin.cpp` / `nn_manifest.cpp`; the format is
//! described in `NAGISA-v5-nnbin-format.md`. All integers are little-endian:
//!
//! ```text
//! header (128): magic[16]="NAGISA-NNBIN\0\0\0\0", u32 version=1, u32 header_size=128,
//!   u32 section_count, u32 entry_size=112, u64 dir_offset=128, u64 dir_size,
//!   u64 total_size, u64 alignment=64, u8 dir_sha256[32], u8 reserved[32]=0
//! directory: count * { name[64] (NUL padded), u64 offset, u64 size, u8 sha256[32] }
//! section data in directory order, each at the 64-aligned end of the previous one
//! ```
//!
//! [`read_sections`] rejects: a bad magic/version/header field, non-zero reserved bytes,
//! a bad section count, `total_size` != file length, a directory beyond the file,
//! malformed / unsafe / duplicate / unknown / missing section names, wrong section sizes,
//! non-canonical offsets, non-zero padding, trailing data, any directory or section
//! SHA-256 mismatch, and a `manifest.json` (first section) that is not valid JSON or that
//! disagrees with the directory (format, file list and order, sizes, SHA-256 values).

use std::collections::HashMap;

use sha2::{Digest, Sha256};

#[path = "loader_manifest.rs"]
mod manifest;
#[cfg(test)]
#[path = "loader_tests.rs"]
mod tests;

const MAGIC: &[u8; 16] = b"NAGISA-NNBIN\0\0\0\0";
const VERSION: u32 = 1;
const HEADER_SIZE: usize = 128;
const ENTRY_SIZE: usize = 112;
const NAME_SIZE: usize = 64;
const ALIGN: u64 = 64;
/// The reference reader's cap; the bundle has ten sections.
const MAX_SECTIONS: u32 = 64;

/// One section the container must hold, with its allowed byte length.
#[derive(Clone, Copy)]
pub(super) struct Spec {
    pub(super) name: &'static str,
    pub(super) min: u64,
    pub(super) max: u64,
}

const fn fixed(name: &'static str, size: u64) -> Spec {
    Spec {
        name,
        min: size,
        max: size,
    }
}

/// Every section of the NAGISA v5 bundle and its exact size (accumulator width 1024,
/// 73305 primary / 216720 auxiliary rows, 8 networks of 35204 bytes, 81 squares).
pub(super) const REQUIRED: [Spec; 10] = [
    // Same 16 MiB cap as the Python packer.
    Spec {
        name: "manifest.json",
        min: 1,
        max: 16 << 20,
    },
    fixed("ft-bias-int16.bin", 1024 * 2),
    fixed("ft-halfka-hm2-int16.bin", 73305 * 1024 * 2),
    fixed("aux-ft-int8.bin", 216720 * 1024),
    fixed("networks-by-bucket.bin", 8 * 35204),
    fixed("king-piece-float32.bin", 81 * 1548 * 4),
    fixed("aux-bases.bin", 32 * 32 * 2 * 4),
    fixed("aux-relations.bin", 14 * 81 * 81 * 4),
    fixed("piece-attack-map.bin", 32 * 4),
    fixed("original-primary-maps.bin", 592),
];

fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

fn le64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}

fn align_up(x: u64) -> Option<u64> {
    x.checked_add(ALIGN - 1).map(|v| v / ALIGN * ALIGN)
}

fn valid_section_name(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0'])
}

/// Validates a whole `nn.bin` image and returns each section's bytes by name.
///
/// Every SHA-256 (directory, sections, manifest cross-check) is verified.
pub(super) fn read_sections(bytes: &[u8]) -> Result<HashMap<String, &[u8]>, String> {
    read_sections_with(bytes, &REQUIRED)
}

struct Entry {
    name: String,
    offset: u64,
    size: u64,
    sha256: [u8; 32],
}

pub(super) fn read_sections_with<'a>(
    bytes: &'a [u8],
    required: &[Spec],
) -> Result<HashMap<String, &'a [u8]>, String> {
    let file_size = bytes.len() as u64;
    if bytes.len() < HEADER_SIZE {
        return Err("truncated header".into());
    }
    let header = &bytes[..HEADER_SIZE];
    if &header[..16] != MAGIC {
        return Err("bad magic".into());
    }
    let (version, header_size) = (le32(&header[16..]), le32(&header[20..]));
    let (count, entry_size) = (le32(&header[24..]), le32(&header[28..]));
    let (dir_offset, dir_size) = (le64(&header[32..]), le64(&header[40..]));
    let (total_size, alignment) = (le64(&header[48..]), le64(&header[56..]));
    if version != VERSION {
        return Err("unsupported version".into());
    }
    if header_size as usize != HEADER_SIZE
        || entry_size as usize != ENTRY_SIZE
        || dir_offset != HEADER_SIZE as u64
        || alignment != ALIGN
    {
        return Err("bad header fields".into());
    }
    if header[96..128].iter().any(|&b| b != 0) {
        return Err("non-zero reserved header bytes".into());
    }
    if count == 0 || count > MAX_SECTIONS || dir_size != u64::from(count) * ENTRY_SIZE as u64 {
        return Err("bad section count / directory size".into());
    }
    if total_size != file_size {
        return Err("total size mismatch (truncated or trailing data)".into());
    }
    // `dir_size` is at most 64 * 112, so this cannot overflow.
    if dir_offset + dir_size > file_size {
        return Err("directory beyond end of file".into());
    }
    let directory = &bytes[HEADER_SIZE..HEADER_SIZE + dir_size as usize];
    if Sha256::digest(directory).as_slice() != &header[64..96] {
        return Err("directory sha256 mismatch".into());
    }

    let mut entries: Vec<Entry> = Vec::with_capacity(count as usize);
    let mut expected = align_up(dir_offset + dir_size).ok_or("offset overflow")?;
    for raw in directory.as_chunks::<ENTRY_SIZE>().0 {
        let length = raw[..NAME_SIZE]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(NAME_SIZE);
        if raw[length..NAME_SIZE].iter().any(|&b| b != 0) {
            return Err("malformed section name padding".into());
        }
        let name = std::str::from_utf8(&raw[..length])
            .map_err(|_| "section name is not valid UTF-8".to_string())?
            .to_owned();
        if !valid_section_name(&name) {
            return Err("unsafe section name".into());
        }
        if entries.iter().any(|e| e.name == name) {
            return Err("duplicate section name".into());
        }
        let (offset, size) = (le64(&raw[64..]), le64(&raw[72..]));
        if offset != expected {
            return Err("non-canonical section offset".into());
        }
        if size > file_size || offset > file_size - size {
            return Err("section beyond end of file".into());
        }
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[80..112]);
        entries.push(Entry {
            name,
            offset,
            size,
            sha256,
        });
        expected = align_up(offset + size).ok_or("offset overflow")?;
    }
    let last = &entries[entries.len() - 1];
    if last.offset + last.size != file_size {
        return Err("trailing data after last section".into());
    }

    // Exactly the required sections, each within its size bounds, and nothing else.
    if entries.len() != required.len() {
        return Err("unexpected section count".into());
    }
    for spec in required {
        let entry = entries
            .iter()
            .find(|e| e.name == spec.name)
            .ok_or_else(|| format!("missing section {}", spec.name))?;
        if entry.size < spec.min || entry.size > spec.max {
            return Err(format!("wrong size for section {}", spec.name));
        }
    }
    if entries[0].name != "manifest.json" {
        return Err("first section must be manifest.json".into());
    }

    // Stream in directory order: zero padding, section bytes, SHA-256, then the manifest.
    let mut sections = HashMap::with_capacity(entries.len());
    let mut position = dir_offset + dir_size;
    for (index, entry) in entries.iter().enumerate() {
        if bytes[position as usize..entry.offset as usize]
            .iter()
            .any(|&b| b != 0)
        {
            return Err("non-zero padding".into());
        }
        let data = &bytes[entry.offset as usize..(entry.offset + entry.size) as usize];
        if Sha256::digest(data).as_slice() != entry.sha256 {
            return Err(format!("sha256 mismatch in section {}", entry.name));
        }
        if index == 0 {
            let described: Vec<_> = entries[1..]
                .iter()
                .map(|e| (e.name.as_str(), e.size, e.sha256))
                .collect();
            manifest::validate(data, &described)?;
        }
        sections.insert(entry.name.clone(), data);
        position = entry.offset + entry.size;
    }
    Ok(sections)
}
