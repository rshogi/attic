//! The NNUE-layout reader on synthetic files. A full-size `nn.bin` is ~370 MB, so the
//! files are made sparse (`set_len`) with only the header and the stack hashes written;
//! nothing is committed and the temporary directory is removed afterwards.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::model::WIDTH;
use super::nnue::{
    ARCH, ARCHES, FT_HASH, LEGACY_ARCH, NET_HASH, STACK_BYTES, TABLES, VERSION, arch_for_size,
    network_size, network_size_for, pack_output_major,
};
use super::{NnueError, load_network};

pub(super) struct TempDir(pub(super) PathBuf);

impl TempDir {
    pub(super) fn new(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("attic-threat32-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the temporary directory");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The offset of stack `i`'s hash in a file carrying `arch`.
pub(super) fn stack_offset(arch: &str, i: u64) -> u64 {
    network_size_for(arch) - (8 - i) * STACK_BYTES
}

/// A zero-weight `nn.bin` of `len` bytes with a valid header and stack hashes.
pub(super) fn write_nn_bin(path: &Path, len: u64, arch: &str) {
    write_nn_bin_with(path, len, arch, arch.len() as u32);
}

/// [`write_nn_bin`] with the architecture length field set to `arch_len`, whatever the
/// string's real length.
pub(super) fn write_nn_bin_with(path: &Path, len: u64, arch: &str, arch_len: u32) {
    let mut f = std::fs::File::create(path).expect("create nn.bin");
    let mut head = Vec::new();
    head.extend_from_slice(&VERSION.to_le_bytes());
    head.extend_from_slice(&(FT_HASH ^ NET_HASH).to_le_bytes());
    head.extend_from_slice(&arch_len.to_le_bytes());
    head.extend_from_slice(arch.as_bytes());
    head.extend_from_slice(&FT_HASH.to_le_bytes());
    f.write_all(&head).expect("write the header");
    f.set_len(len).expect("size nn.bin");
    for i in 0..8 {
        if stack_offset(arch, i) + 4 <= len {
            f.seek(SeekFrom::Start(stack_offset(arch, i)))
                .expect("seek");
            f.write_all(&NET_HASH.to_le_bytes())
                .expect("write a stack hash");
        }
    }
}

pub(super) fn write_sidecars(dir: &Path) {
    for (name, size) in TABLES {
        std::fs::write(dir.join(name), vec![0u8; size as usize]).expect("write a sidecar");
    }
}

pub(super) fn format_error(r: Result<super::Threat32Network, NnueError>) -> String {
    match r {
        Err(NnueError::InvalidFormat { reason }) => reason,
        Err(e) => e.to_string(),
        Ok(_) => panic!("the load should have failed"),
    }
}

#[test]
fn network_size_is_the_contract() {
    let ft = 2048 + 73_305 * 1024 * 2 + 216_720 * 1024;
    assert_eq!(STACK_BYTES, 35_208);
    for arch in ARCHES {
        let header = 12 + arch.len() as u64 + 4;
        assert_eq!(network_size_for(arch), header + ft + 8 * 35_208, "{arch}");
        assert_eq!(arch_for_size(network_size_for(arch)), Some(arch));
    }
    assert_eq!(network_size(), network_size_for(ARCH));
    assert_eq!(FT_HASH ^ NET_HASH, 0x6A45_0DF6);
    assert_eq!(VERSION, 0x7AF3_2F16);
    assert_eq!(FT_HASH, 0x5F13_4AB8);
    assert_eq!(NET_HASH, 0x3556_474E);
}

#[test]
fn the_two_headers_differ_only_in_the_network_name() {
    assert_eq!(
        ARCH,
        "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2],\
Threat=216720,Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{LayerStack=8}"
    );
    assert_eq!(
        LEGACY_ARCH,
        "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2],\
Threat=216720,Network=NAGISA_V5_1024_32_32{LayerStack=8}"
    );
    assert_eq!(
        ARCH.replace(
            "SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8",
            "NAGISA_V5_1024_32_32"
        ),
        LEGACY_ARCH
    );
    // Distinct lengths, so each file length names one string.
    assert_ne!(ARCH.len(), LEGACY_ARCH.len());
    assert_ne!(network_size_for(ARCH), network_size_for(LEGACY_ARCH));
    assert_eq!(arch_for_size(network_size_for(ARCH) + 1), None);
    assert_eq!(arch_for_size(network_size_for(LEGACY_ARCH) - 1), None);
}

#[test]
fn both_headers_load_at_their_own_length() {
    let dir = TempDir::new("both");
    let nn = dir.0.join("nn.bin");
    write_sidecars(&dir.0);
    for arch in ARCHES {
        write_nn_bin(&nn, network_size_for(arch), arch);
        let net = load_network(&nn).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert!(net.from_nn_bin());
        assert_eq!(super::evaluate(&net, &attic_state::Position::startpos()), 0);
    }
}

#[test]
fn a_header_at_the_other_headers_length_is_rejected() {
    let dir = TempDir::new("cross");
    let nn = dir.0.join("nn.bin");
    write_sidecars(&dir.0);
    for (arch, other) in [(ARCH, LEGACY_ARCH), (LEGACY_ARCH, ARCH)] {
        write_nn_bin(&nn, network_size_for(other), arch);
        let reason = format_error(load_network(&nn));
        assert!(
            reason.contains("architecture"),
            "{arch} at {other}'s length: {reason}"
        );
    }
}

#[test]
fn malformed_headers_are_rejected() {
    let dir = TempDir::new("malformed");
    let nn = dir.0.join("nn.bin");
    write_sidecars(&dir.0);
    for arch in ARCHES {
        let len = network_size_for(arch);
        // The length field disagrees with the string that follows it.
        write_nn_bin_with(&nn, len, arch, arch.len() as u32 + 1);
        assert!(
            format_error(load_network(&nn)).contains("architecture"),
            "{arch}"
        );
        write_nn_bin_with(&nn, len, arch, 0);
        assert!(
            format_error(load_network(&nn)).contains("architecture"),
            "{arch}"
        );
        write_nn_bin_with(&nn, len, arch, u32::MAX);
        assert!(
            format_error(load_network(&nn)).contains("architecture"),
            "{arch}"
        );
        // Same length, one byte off: the name, the case, the layer-stack count.
        let corrupt = [
            arch.replace("Network=", "Network_"),
            arch.replace("ModelType", "modelType"),
            arch.replace("LayerStack=8", "LayerStack=9"),
        ];
        for bad in corrupt {
            assert_eq!(bad.len(), arch.len());
            write_nn_bin(&nn, len, &bad);
            assert!(
                format_error(load_network(&nn)).contains("architecture"),
                "{bad}"
            );
        }
    }
    // A name of the right length that is neither network's.
    let fake = ARCH.replace(
        "SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8",
        "SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS9",
    );
    write_nn_bin(&nn, network_size(), &fake);
    assert!(format_error(load_network(&nn)).contains("architecture"));
    // The old name with the new name's length (padded): length alone is not enough.
    let padded = format!(
        "{LEGACY_ARCH}{}",
        " ".repeat(ARCH.len() - LEGACY_ARCH.len())
    );
    write_nn_bin(&nn, network_size(), &padded);
    assert!(format_error(load_network(&nn)).contains("architecture"));
    // A wrong version or file hash under either header.
    for arch in ARCHES {
        write_nn_bin(&nn, network_size_for(arch), arch);
        let mut bytes = std::fs::OpenOptions::new()
            .write(true)
            .open(&nn)
            .expect("open nn.bin");
        bytes
            .write_all(&0u32.to_le_bytes())
            .expect("overwrite the version");
        drop(bytes);
        assert!(
            format_error(load_network(&nn)).contains("version"),
            "{arch}"
        );
        write_nn_bin(&nn, network_size_for(arch), arch);
        let mut bytes = std::fs::OpenOptions::new()
            .write(true)
            .open(&nn)
            .expect("open nn.bin");
        bytes.seek(SeekFrom::Start(4)).expect("seek");
        bytes
            .write_all(&0u32.to_le_bytes())
            .expect("overwrite the file hash");
        drop(bytes);
        assert!(
            format_error(load_network(&nn)).contains("file hash"),
            "{arch}"
        );
    }
}

#[test]
fn output_major_weights_are_repacked_in_groups_of_four() {
    let w: Vec<i8> = (0..32 * 64).map(|k| (k % 251) as i8).collect();
    let packed = pack_output_major(&w, 64);
    for o in 0..32 {
        for i in 0..64 {
            assert_eq!(packed[(i / 4) * 128 + o * 4 + i % 4], w[o * 64 + i]);
        }
    }
    assert_eq!(
        pack_output_major(&vec![0; 32 * WIDTH], WIDTH).len(),
        32 * WIDTH
    );
}

#[test]
fn length_and_header_are_checked_before_the_weights() {
    let dir = TempDir::new("reject");
    let nn = dir.0.join("nn.bin");
    write_sidecars(&dir.0);
    // One byte after the eighth stack, and the interim form with the tables appended.
    let tables: u64 = TABLES.iter().map(|t| t.1).sum();
    for arch in ARCHES {
        let size = network_size_for(arch);
        for len in [size + 1, size + tables, size - 1] {
            write_nn_bin(&nn, len, arch);
            assert!(
                format_error(load_network(&nn)).contains("exactly"),
                "{arch} length {len}"
            );
        }
    }
    // The right length but another architecture string of the same size.
    let other = ARCH.replace("LayerStack=8", "LayerStack=9");
    write_nn_bin(&nn, network_size(), &other);
    assert!(format_error(load_network(&nn)).contains("architecture"));
}

#[test]
fn sidecars_are_required_and_sized() {
    let dir = TempDir::new("sidecars");
    let nn = dir.0.join("nn.bin");
    write_nn_bin(&nn, network_size(), ARCH);
    // No sidecars: the first one is reported missing.
    match load_network(&nn) {
        Err(NnueError::Io { path, .. }) => assert!(path.ends_with("progress.bin"), "{path}"),
        other => panic!("expected a missing progress.bin, got {other:?}"),
    }
    // One of the wrong size.
    write_sidecars(&dir.0);
    std::fs::write(dir.0.join("aux-relations.bin"), [0u8; 4]).expect("write");
    assert!(matches!(
        load_network(&nn),
        Err(NnueError::SizeMismatch { .. })
    ));
    // All four at their sizes: the zero network loads and evaluates to zero.
    write_sidecars(&dir.0);
    let net = load_network(&nn).expect("a well-formed zero network loads");
    assert!(net.from_nn_bin());
    assert_eq!(super::evaluate(&net, &attic_state::Position::startpos()), 0);
    // An attack class out of range in the map is rejected.
    let mut map = vec![0u8; 128];
    map[4..8].copy_from_slice(&14i32.to_le_bytes());
    std::fs::write(dir.0.join("piece-attack-map.bin"), map).expect("write");
    assert!(format_error(load_network(&nn)).contains("attack class"));
}
