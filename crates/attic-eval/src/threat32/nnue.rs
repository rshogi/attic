//! Threat32 in the standard YaneuraOu NNUE layout: the primary `nn.bin` format.
//!
//! All little-endian, no padding anywhere:
//!
//! ```text
//! u32 version            0x7AF32F16
//! u32 file hash          FT_HASH ^ NET_HASH (0x6A450DF6)
//! u32 arch length, then the architecture string (ASCII: ARCH, LEGACY_ARCH or SINGLE_ARCH)
//! u32 FT_HASH            0x5F134AB8
//! i16[1024]              transformer bias
//! i16[73305][1024]       HalfKA_hm2 rows
//! i8 [216720][1024]      auxiliary (attack) rows
//! 8 x {                  one dense network per progress bucket
//!   u32 NET_HASH         0x3556474E
//!   i32[32] b0, i8[32][1024] w0 (output-major),
//!   i32[32] b1, i8[32][64]   w1 (output-major),
//!   i32 b2, i8[128] w2
//! }
//! ```
//!
//! That header and those stacks are followed by one of two endings, and the file's
//! length says which (each architecture string pairs with exactly one length,
//! [`network_size_for`] / [`single_size`]):
//!
//! * the end of the file, exactly: nothing follows the eighth stack. The four
//!   feature tables are then raw little-endian sidecars beside `nn.bin` in the same
//!   `EvalDir`, each of exactly its size, with no header. The architecture string is
//!   [`ARCH`] or [`LEGACY_ARCH`];
//! * the single-file layout: the architecture string is [`SINGLE_ARCH`] ([`ARCH`]
//!   followed by the literal `;Tables=1`), and the eighth stack is followed by the
//!   four tables' raw bytes, in the order below and each of exactly its size, then
//!   the 32-byte SHA-256 digest of those four tables concatenated, then the end of
//!   the file. The sidecars are never read for this layout, not even when the file is
//!   short: a truncated single file fails the load.
//!
//! ```text
//! progress.bin           f32[81][1548]      king-piece progress table
//! aux-bases.bin          i32[32][32][2]     auxiliary row bases by attacker/target code
//! aux-relations.bin      u32[14][81][81]    auxiliary row offsets by class/from/to
//! piece-attack-map.bin   i32[32]            attack class by piece code
//! ```
//!
//! The dense weights are stored output-major, as every NNUE file stores them; the
//! evaluator keeps the reference's packed order (groups of four inputs by 32 outputs),
//! so they are repacked on load.
//!
//! The three architecture strings are identical but for the network name and the
//! suffix: [`ARCH`] (`Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8`, the split
//! layout written now), [`LEGACY_ARCH`] (`Network=NAGISA_V5_1024_32_32`, the older
//! split files) and [`SINGLE_ARCH`]. Everything else in the network part, the hashes
//! included, is the same in all three. A file whose length belongs to another string
//! is rejected. Anything else (another version, hash or string, a short read, a byte
//! after the eighth stack or after the digest, a digest that does not match, a
//! missing sidecar or one of the wrong size, an attack class out of range) fails the
//! load.

use std::io::Read;
use std::path::Path;

use attic_storage::Zeroable;
use sha2::{Digest, Sha256};

use super::model::{
    ATTACK_CLASSES, AUX_ROWS, Dense, Model, NETWORKS, PIECE_DIMS, PRIMARY_ROWS, SQ_NB, Table,
    WIDTH, read_bounded,
};
use crate::types::NnueError;

pub(super) const VERSION: u32 = 0x7AF3_2F16;
pub(super) const FT_HASH: u32 = 0x5F13_4AB8;
pub(super) const NET_HASH: u32 = 0x3556_474E;
/// The architecture string written now.
pub(super) const ARCH: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2],\
Threat=216720,Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{LayerStack=8}";
/// The architecture string of the older files, still read.
pub(super) const LEGACY_ARCH: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2],\
Threat=216720,Network=NAGISA_V5_1024_32_32{LayerStack=8}";
/// The architecture string of the single-file layout: [`ARCH`] then `;Tables=1`.
pub(super) const SINGLE_ARCH: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[73305->1024x2],\
Threat=216720,Network=SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8{LayerStack=8};Tables=1";
/// The architecture strings of the split layout (the tables as sidecars). Their
/// lengths differ, so a file's length names the one string it may carry.
pub(super) const ARCHES: [&str; 2] = [ARCH, LEGACY_ARCH];
/// Bytes of the SHA-256 digest that ends a single file.
pub(super) const DIGEST_BYTES: u64 = 32;

/// Bytes of one stack in the file, its hash included.
pub(super) const STACK_BYTES: u64 = 4 + 32 * 4 + 32 * 1024 + 32 * 4 + 32 * 64 + 4 + 128;
/// The four V5 sidecars: file name, byte length.
pub(super) const TABLES: [(&str, u64); 4] = [
    ("progress.bin", (SQ_NB * PIECE_DIMS * 4) as u64),
    ("aux-bases.bin", 32 * 32 * 2 * 4),
    (
        "aux-relations.bin",
        (ATTACK_CLASSES * SQ_NB * SQ_NB * 4) as u64,
    ),
    ("piece-attack-map.bin", 32 * 4),
];

/// The length of a file carrying [`ARCH`], up to the end of the eighth stack.
pub(super) fn network_size() -> u64 {
    network_size_for(ARCH)
}

/// The length of a file carrying `arch`, up to the end of the eighth stack.
pub(super) fn network_size_for(arch: &str) -> u64 {
    12 + arch.len() as u64
        + 4
        + (WIDTH * 2) as u64
        + (PRIMARY_ROWS * WIDTH * 2) as u64
        + (AUX_ROWS * WIDTH) as u64
        + NETWORKS as u64 * STACK_BYTES
}

/// The length of a single file: the network under [`SINGLE_ARCH`], the four tables,
/// their digest.
pub(super) fn single_size() -> u64 {
    network_size_for(SINGLE_ARCH) + tables_size() + DIGEST_BYTES
}

/// The four tables' total length.
pub(super) fn tables_size() -> u64 {
    TABLES.iter().map(|t| t.1).sum()
}

fn invalid(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}

/// A little-endian reader that turns a short read into a format error.
struct Le<R: Read> {
    inner: R,
}

impl<R: Read> Le<R> {
    fn bytes(&mut self, n: usize, what: &str) -> Result<Vec<u8>, NnueError> {
        let mut buf = vec![0u8; n];
        self.inner
            .read_exact(&mut buf)
            .map_err(|_| invalid(format!("nn.bin ends inside {what}")))?;
        Ok(buf)
    }

    fn u32(&mut self, what: &str) -> Result<u32, NnueError> {
        Ok(u32::from_le_bytes(
            self.bytes(4, what)?.try_into().expect("four"),
        ))
    }

    /// `count` values of `N` bytes each, read in chunks so the raw copy stays small.
    fn array<T, const N: usize>(
        &mut self,
        count: usize,
        what: &str,
        conv: fn([u8; N]) -> T,
    ) -> Result<Vec<T>, NnueError> {
        let mut out = Vec::with_capacity(count);
        let mut chunk = vec![0u8; (1 << 16) * N];
        let mut left = count;
        while left > 0 {
            let n = left.min(1 << 16);
            let buf = &mut chunk[..n * N];
            self.inner
                .read_exact(buf)
                .map_err(|_| invalid(format!("nn.bin ends inside {what}")))?;
            out.extend(buf.as_chunks::<N>().0.iter().map(|&c| conv(c)));
            left -= n;
        }
        Ok(out)
    }

    /// [`Self::array`], straight into a large-page table.
    fn table<T: Zeroable + Copy, const N: usize>(
        &mut self,
        count: usize,
        what: &str,
        conv: fn([u8; N]) -> T,
    ) -> Result<Table<T>, NnueError> {
        let mut out = Table::zeroed(count);
        let mut chunk = vec![0u8; (1 << 16) * N];
        for part in out.chunks_mut(1 << 16) {
            let buf = &mut chunk[..part.len() * N];
            self.inner
                .read_exact(buf)
                .map_err(|_| invalid(format!("nn.bin ends inside {what}")))?;
            for (o, &c) in part.iter_mut().zip(buf.as_chunks::<N>().0) {
                *o = conv(c);
            }
        }
        Ok(out)
    }

    fn expect(&mut self, want: u32, what: &str) -> Result<(), NnueError> {
        let got = self.u32(what)?;
        if got != want {
            return Err(invalid(format!(
                "{what} is {got:#010x}, expected {want:#010x}"
            )));
        }
        Ok(())
    }
}

/// `w[o][i]` (output-major, `inputs` wide) into the reference's packed order:
/// `packed[(i / 4) * 128 + o * 4 + i % 4]`.
pub(super) fn pack_output_major(w: &[i8], inputs: usize) -> Vec<i8> {
    let mut packed = vec![0i8; 32 * inputs];
    for o in 0..32 {
        for i in 0..inputs {
            packed[(i / 4) * 128 + o * 4 + i % 4] = w[o * inputs + i];
        }
    }
    packed
}

fn i32_array<const L: usize>(v: Vec<i32>) -> [i32; L] {
    v.try_into().expect("length checked by the read")
}

fn read_stack<R: Read>(r: &mut Le<R>, index: usize) -> Result<Dense, NnueError> {
    let what = |part: &str| format!("stack {index} {part}");
    r.expect(NET_HASH, &what("hash"))?;
    let b0 = i32_array(r.array(32, &what("b0"), i32::from_le_bytes)?);
    let w0 = r.array(32 * WIDTH, &what("w0"), |[b]: [u8; 1]| b as i8)?;
    let b1 = i32_array(r.array(32, &what("b1"), i32::from_le_bytes)?);
    let w1 = r.array(32 * 64, &what("w1"), |[b]: [u8; 1]| b as i8)?;
    let b2 = r.u32(&what("b2"))? as i32;
    let w2 = r.array(128, &what("w2"), |[b]: [u8; 1]| b as i8)?;
    Ok(Dense {
        b0,
        w0: pack_output_major(&w0, WIDTH).try_into().expect("32*WIDTH"),
        b1,
        w1: pack_output_major(&w1, 64).try_into().expect("32*64"),
        w2: w2.try_into().expect("128"),
        b2,
    })
}

/// The four tables: king-piece, aux bases, aux relations, piece attack map.
type Tables = (Vec<f32>, Vec<i32>, Vec<u32>, [i32; 32]);

/// Reads the four tables, in [`TABLES`] order, from `r`.
fn read_tables<R: Read>(r: &mut Le<R>) -> Result<Tables, NnueError> {
    let king_piece = r.array(
        SQ_NB * PIECE_DIMS,
        "the king-piece table",
        f32::from_le_bytes,
    )?;
    let bases = r.array(32 * 32 * 2, "the aux bases", i32::from_le_bytes)?;
    let relations = r.array(
        ATTACK_CLASSES * SQ_NB * SQ_NB,
        "the aux relations",
        u32::from_le_bytes,
    )?;
    let attack = i32_array(r.array(32, "the piece attack map", i32::from_le_bytes)?);
    Ok((king_piece, bases, relations, attack))
}

/// The split-layout architecture string a file of `len` bytes must carry, if any.
pub(super) fn arch_for_size(len: u64) -> Option<&'static str> {
    ARCHES.into_iter().find(|a| network_size_for(a) == len)
}

/// Loads an NNUE-layout `nn.bin` of `len` bytes. Its length picks the layout and the
/// architecture string it must carry: the split layout ends exactly after the eighth
/// stack and reads the four sidecars in `dir`; the single-file layout ends exactly
/// after the tables' digest and never looks at `dir`.
pub(super) fn load(path: &Path, dir: &Path, len: u64) -> Result<Model, NnueError> {
    let (arch, size, single) = if len == single_size() {
        (SINGLE_ARCH, len, true)
    } else if let Some(arch) = arch_for_size(len) {
        (arch, len, false)
    } else {
        return Err(invalid(format!(
            "nn.bin is {len} bytes; a {} NNUE file is exactly {} with the tables beside it \
             ({} with the older header), or {} with them inside",
            super::NAME,
            network_size(),
            network_size_for(LEGACY_ARCH),
            single_size()
        )));
    };
    let io = |source| NnueError::Io {
        path: path.display().to_string(),
        source,
    };
    let file = std::fs::File::open(path).map_err(io)?;
    // One byte past the expected length, to prove the end of the file is where it should be.
    let mut r = Le {
        inner: std::io::BufReader::with_capacity(1 << 20, file.take(size + 1)),
    };
    let mut model = read_network(&mut r, arch)?;
    let embedded = if single {
        Some(embedded_tables(&mut r)?)
    } else {
        None
    };
    let mut probe = [0u8; 1];
    if r.inner.read(&mut probe).map_err(io)? != 0 {
        return Err(invalid(if single {
            "nn.bin has data after the table digest"
        } else {
            "nn.bin has data after the eighth stack"
        }));
    }
    let tables = match embedded {
        Some(tables) => tables,
        None => sidecars(dir)?,
    };
    (
        model.king_piece,
        model.bases,
        model.relations,
        model.attack_class,
    ) = tables;
    model.validate()?;
    model.prepare_progress();
    Ok(model)
}

/// The single file's four tables and their digest, which must be the SHA-256 of the
/// tables' bytes concatenated.
fn embedded_tables<R: Read>(r: &mut Le<R>) -> Result<Tables, NnueError> {
    let bytes = r.bytes(tables_size() as usize, "the embedded tables")?;
    let digest = r.bytes(DIGEST_BYTES as usize, "the table digest")?;
    if Sha256::digest(&bytes).as_slice() != digest.as_slice() {
        return Err(invalid(
            "the embedded tables do not match their SHA-256 checksum",
        ));
    }
    read_tables(&mut Le {
        inner: bytes.as_slice(),
    })
}

/// Everything up to the end of the eighth stack, whose architecture string must be
/// `arch` (the one the file's length pairs with); the tables are left empty.
fn read_network<R: Read>(r: &mut Le<R>, arch: &str) -> Result<Model, NnueError> {
    r.expect(VERSION, "version")?;
    r.expect(FT_HASH ^ NET_HASH, "file hash")?;
    let arch_len = r.u32("architecture length")? as usize;
    if arch_len != arch.len() {
        return Err(invalid(format!(
            "architecture string is {arch_len} bytes, but a file of this length carries one of {}",
            arch.len()
        )));
    }
    if r.bytes(arch_len, "the architecture string")? != arch.as_bytes() {
        return Err(invalid(format!(
            "architecture string is not {}'s",
            super::NAME
        )));
    }
    r.expect(FT_HASH, "transformer hash")?;
    let bias = r.array(WIDTH, "the transformer bias", i16::from_le_bytes)?;
    let primary = r.table(
        PRIMARY_ROWS * WIDTH,
        "the HalfKA_hm2 rows",
        i16::from_le_bytes,
    )?;
    let auxiliary = r.table(AUX_ROWS * WIDTH, "the auxiliary rows", |[b]: [u8; 1]| {
        b as i8
    })?;
    let networks = (0..NETWORKS)
        .map(|i| read_stack(r, i))
        .collect::<Result<_, _>>()?;
    Ok(Model {
        id: super::model::next_model_id(),
        bias,
        primary,
        auxiliary,
        networks,
        units: Vec::new(),
        king_piece: Vec::new(),
        bases: Vec::new(),
        relations: Vec::new(),
        attack_class: [0; 32],
    })
}

/// The four sidecars, each read at most one byte past its size and rejected on a wrong
/// one before the next is opened.
fn sidecars(dir: &Path) -> Result<Tables, NnueError> {
    let mut all = Vec::with_capacity(tables_size() as usize);
    for (name, size) in TABLES {
        let bytes = read_bounded(&dir.join(name), size)?;
        if bytes.len() as u64 != size {
            return Err(NnueError::SizeMismatch {
                expected: size as usize,
                got: bytes.len(),
            });
        }
        all.extend_from_slice(&bytes);
    }
    read_tables(&mut Le {
        inner: all.as_slice(),
    })
}
