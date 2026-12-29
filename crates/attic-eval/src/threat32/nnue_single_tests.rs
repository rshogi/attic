//! The single-file NNUE layout (`;Tables=1`) on synthetic sparse files, as in
//! [`super::nnue_tests`]: the four tables and their SHA-256 follow the eighth stack, and
//! the sidecars are never read.

use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

use super::nnue::{
    ARCH, ARCHES, DIGEST_BYTES, LEGACY_ARCH, SINGLE_ARCH, TABLES, arch_for_size, network_size,
    network_size_for, single_size, tables_size,
};
use super::nnue_tests::{TempDir, format_error, write_nn_bin, write_sidecars};
use super::{NnueError, load_network};

/// Zero tables, in [`TABLES`] order.
fn zero_tables() -> Vec<Vec<u8>> {
    TABLES.iter().map(|&(_, n)| vec![0u8; n as usize]).collect()
}

/// A zero-weight single file carrying `arch`, `len` bytes long, with `tables` and
/// `digest` written after the eighth stack as far as `len` reaches.
fn write_single_with(path: &Path, arch: &str, len: u64, tables: &[Vec<u8>], digest: [u8; 32]) {
    write_nn_bin(path, len, arch);
    let mut tail: Vec<u8> = tables.concat();
    tail.extend_from_slice(&digest);
    let at = network_size_for(arch);
    let keep = len.saturating_sub(at).min(tail.len() as u64) as usize;
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .expect("open nn.bin");
    f.seek(SeekFrom::Start(at)).expect("seek");
    f.write_all(&tail[..keep]).expect("write the tables");
    f.set_len(len).expect("size nn.bin");
}

fn digest_of(tables: &[Vec<u8>]) -> [u8; 32] {
    Sha256::digest(tables.concat()).into()
}

/// A well-formed single file holding `tables`.
fn write_single(path: &Path, tables: &[Vec<u8>]) {
    write_single_with(path, SINGLE_ARCH, single_size(), tables, digest_of(tables));
}

/// Sidecars that would fail the load if read: one missing, one of the wrong size.
fn poison_sidecars(dir: &Path) {
    write_sidecars(dir);
    std::fs::remove_file(dir.join("progress.bin")).expect("remove");
    std::fs::write(dir.join("aux-relations.bin"), [1u8; 3]).expect("write");
}

#[test]
fn the_single_arch_is_the_split_one_with_tables() {
    assert_eq!(SINGLE_ARCH, format!("{ARCH};Tables=1"));
    assert_eq!(
        tables_size(),
        81 * 1548 * 4 + 32 * 32 * 2 * 4 + 14 * 81 * 81 * 4 + 32 * 4
    );
    assert_eq!(
        single_size(),
        network_size_for(SINGLE_ARCH) + tables_size() + 32
    );
    assert_eq!(DIGEST_BYTES, 32);
    // No length is shared between the layouts.
    assert_eq!(arch_for_size(single_size()), None);
    for arch in ARCHES {
        assert_ne!(network_size_for(arch), single_size());
    }
}

#[test]
fn a_single_file_loads_its_own_tables_and_ignores_the_sidecars() {
    let dir = TempDir::new("single");
    let nn = dir.0.join("nn.bin");
    // No sidecars at all.
    write_single(&nn, &zero_tables());
    let net = load_network(&nn).expect("a well-formed single file loads");
    assert!(net.from_nn_bin());
    assert_eq!(super::evaluate(&net, &attic_state::Position::startpos()), 0);
    // Distinct table contents reach the model, and broken sidecars are not read.
    poison_sidecars(&dir.0);
    let mut tables = zero_tables();
    tables[0][..4].copy_from_slice(&1.5f32.to_le_bytes());
    tables[1][4..8].copy_from_slice(&(-7i32).to_le_bytes());
    tables[2][8..12].copy_from_slice(&123u32.to_le_bytes());
    tables[3][4..8].copy_from_slice(&13i32.to_le_bytes());
    write_single(&nn, &tables);
    let net = load_network(&nn).expect("the sidecars are not read");
    let m = &net.model;
    assert_eq!((m.king_piece[0], m.king_piece[1]), (1.5, 0.0));
    assert_eq!(
        (m.bases[1], m.relations[2], m.attack_class[1]),
        (-7, 123, 13)
    );
}

#[test]
fn a_bad_checksum_is_rejected() {
    let dir = TempDir::new("single-sha");
    let nn = dir.0.join("nn.bin");
    write_sidecars(&dir.0);
    let tables = zero_tables();
    let good = digest_of(&tables);
    // A wrong digest byte.
    let mut bad = good;
    bad[31] ^= 1;
    write_single_with(&nn, SINGLE_ARCH, single_size(), &tables, bad);
    assert!(format_error(load_network(&nn)).contains("checksum"));
    // A table byte changed after the digest was taken, in each table.
    for t in 0..TABLES.len() {
        let mut changed = zero_tables();
        let last = changed[t].len() - 1;
        changed[t][last] = 1;
        write_single_with(&nn, SINGLE_ARCH, single_size(), &changed, good);
        assert!(
            format_error(load_network(&nn)).contains("checksum"),
            "table {t}"
        );
    }
    // The tables' own validation still runs behind a matching digest.
    let mut out_of_range = zero_tables();
    out_of_range[3][4..8].copy_from_slice(&14i32.to_le_bytes());
    write_single(&nn, &out_of_range);
    assert!(format_error(load_network(&nn)).contains("attack class"));
}

#[test]
fn a_short_or_long_single_file_never_falls_back_to_the_sidecars() {
    let dir = TempDir::new("single-len");
    let nn = dir.0.join("nn.bin");
    // Valid sidecars beside it: a fallback would load.
    write_sidecars(&dir.0);
    let tables = zero_tables();
    let digest = digest_of(&tables);
    let full = single_size();
    let end = network_size_for(SINGLE_ARCH);
    for len in [full - 1, full + 1, full - DIGEST_BYTES, end + 1, end] {
        write_single_with(&nn, SINGLE_ARCH, len, &tables, digest);
        assert!(
            format_error(load_network(&nn)).contains("exactly"),
            "length {len}"
        );
    }
    // Cut to a split layout's length: the length pairs with a split string, which the
    // single file's header is not, so it fails rather than reading the sidecars.
    for arch in ARCHES {
        write_single_with(&nn, SINGLE_ARCH, network_size_for(arch), &tables, digest);
        let reason = format_error(load_network(&nn));
        assert!(reason.contains("architecture"), "{arch}: {reason}");
    }
}

#[test]
fn the_single_length_requires_the_single_header() {
    let dir = TempDir::new("single-arch");
    let nn = dir.0.join("nn.bin");
    let tables = zero_tables();
    let digest = digest_of(&tables);
    // A split string (or a same-length impostor) at the single file's length.
    let impostor = SINGLE_ARCH.replace("Tables=1", "Tables=2");
    let short = format!("{LEGACY_ARCH};Tables=1");
    for arch in [ARCH, LEGACY_ARCH, impostor.as_str(), short.as_str()] {
        write_single_with(&nn, arch, single_size(), &tables, digest);
        let reason = format_error(load_network(&nn));
        assert!(reason.contains("architecture"), "{arch}: {reason}");
    }
    // The single string at the split length is rejected too (covered above), and the
    // split layouts still load beside their sidecars.
    write_sidecars(&dir.0);
    write_nn_bin(&nn, network_size(), ARCH);
    assert!(load_network(&nn).is_ok());
    std::fs::remove_file(dir.0.join("progress.bin")).expect("remove");
    assert!(matches!(load_network(&nn), Err(NnueError::Io { .. })));
}
