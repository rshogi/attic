//! The NNUE-layout reader on synthetic files. A full-size `nn.bin` is ~370 MB, so the
//! files are made sparse (`set_len`) with only the header and the stack hashes written;
//! nothing is committed and the temporary directory is removed afterwards.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use super::model::WIDTH;
use super::nnue::{
    ARCH, FT_HASH, NET_HASH, STACK_BYTES, TABLES, VERSION, network_size, pack_output_major,
};
use super::{NnueError, load_network};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let dir =
            std::env::temp_dir().join(format!("attic-nagisa-v5-{tag}-{}", std::process::id()));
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

/// The offset of stack `i`'s hash.
fn stack_offset(i: u64) -> u64 {
    network_size() - (8 - i) * STACK_BYTES
}

/// A zero-weight `nn.bin` of `len` bytes with a valid header and stack hashes.
fn write_nn_bin(path: &Path, len: u64, arch: &str) {
    let mut f = std::fs::File::create(path).expect("create nn.bin");
    let mut head = Vec::new();
    head.extend_from_slice(&VERSION.to_le_bytes());
    head.extend_from_slice(&(FT_HASH ^ NET_HASH).to_le_bytes());
    head.extend_from_slice(&(arch.len() as u32).to_le_bytes());
    head.extend_from_slice(arch.as_bytes());
    head.extend_from_slice(&FT_HASH.to_le_bytes());
    f.write_all(&head).expect("write the header");
    f.set_len(len).expect("size nn.bin");
    for i in 0..8 {
        if stack_offset(i) + 4 <= len {
            f.seek(SeekFrom::Start(stack_offset(i))).expect("seek");
            f.write_all(&NET_HASH.to_le_bytes())
                .expect("write a stack hash");
        }
    }
}

fn write_sidecars(dir: &Path) {
    for (name, size) in TABLES {
        std::fs::write(dir.join(name), vec![0u8; size as usize]).expect("write a sidecar");
    }
}

fn format_error(r: Result<super::NagisaNetwork, NnueError>) -> String {
    match r {
        Err(NnueError::InvalidFormat { reason }) => reason,
        Err(e) => e.to_string(),
        Ok(_) => panic!("the load should have failed"),
    }
}

#[test]
fn network_size_is_the_contract() {
    let header = 12 + ARCH.len() as u64 + 4;
    let ft = 2048 + 73_305 * 1024 * 2 + 216_720 * 1024;
    assert_eq!(STACK_BYTES, 35_208);
    assert_eq!(network_size(), header + ft + 8 * 35_208);
    assert_eq!(FT_HASH ^ NET_HASH, 0x6A45_0DF6);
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
    for len in [
        network_size() + 1,
        network_size() + tables,
        network_size() - 1,
    ] {
        write_nn_bin(&nn, len, ARCH);
        assert!(
            format_error(load_network(&nn)).contains("exactly"),
            "length {len}"
        );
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
