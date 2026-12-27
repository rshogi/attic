//! The typed Threat32 model. [`super::nnue`] builds it from the NNUE-layout `nn.bin`;
//! this file builds it from the legacy NAGISA-NNBIN v1 container's sections
//! ([`super::loader::read_sections`]) or, when `nn.bin` is absent, the split files.
//!
//! The tensors are the reference's `Model` (`evaluate_nagisa_v5.cpp`), byte for byte:
//! every section is a little-endian array of the element type its name says.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use attic_storage::{LargePageArray, Zeroable};

use crate::types::NnueError;

/// Accumulator width per perspective (`kWidth`).
pub(super) const WIDTH: usize = 1024;
/// Rows of the `HalfKA_hm2` transformer (`kPrimaryDimensions`, 45 king squares x 1629).
pub(super) const PRIMARY_ROWS: usize = 73_305;
/// Rows of the auxiliary (attack) transformer (`kAuxDimensions`).
pub(super) const AUX_ROWS: usize = 216_720;
/// Columns of the king-piece progress table (`kPieceDimensions`, `fe_end`).
pub(super) const PIECE_DIMS: usize = 1_548;
/// Bytes of one bucket's dense network (`kNetworkBytes`).
pub(super) const NETWORK_BYTES: usize = 35_204;
/// Dense networks in the file, one per progress bucket (`kNetworkCount`).
pub(super) const NETWORKS: usize = 8;
/// Squares on the board.
pub(super) const SQ_NB: usize = 81;
/// Attack classes `aux-relations.bin` is indexed by.
pub(super) const ATTACK_CLASSES: usize = 14;

/// Each section the model reads, with its byte length. The same names and sizes the
/// reference's `load_split` / `load_packed` use.
const FILES: [(&str, usize); 8] = [
    ("ft-bias-int16.bin", WIDTH * 2),
    ("ft-halfka-hm2-int16.bin", PRIMARY_ROWS * WIDTH * 2),
    ("aux-ft-int8.bin", AUX_ROWS * WIDTH),
    ("networks-by-bucket.bin", NETWORKS * NETWORK_BYTES),
    ("king-piece-float32.bin", SQ_NB * PIECE_DIMS * 4),
    ("aux-bases.bin", 32 * 32 * 2 * 4),
    ("aux-relations.bin", ATTACK_CLASSES * SQ_NB * SQ_NB * 4),
    ("piece-attack-map.bin", 32 * 4),
];

/// One bucket's dense network, as `neural_score` reads it out of the 35,204 bytes:
/// `1024 -> 32` (weights in groups of four inputs, 128 bytes a group), the doubled
/// activation, `64 -> 32`, the doubled activation again, then `128 -> 1`.
#[derive(Clone)]
#[repr(C, align(64))]
pub(super) struct Dense {
    pub(super) b0: [i32; 32],
    pub(super) w0: [i8; 32 * WIDTH],
    pub(super) b1: [i32; 32],
    pub(super) w1: [i8; 32 * 64],
    pub(super) w2: [i8; 128],
    pub(super) b2: i32,
}

impl Dense {
    /// Builds a [`Dense`] stack, applying any compile-time SIMD weight permutation.
    pub(super) fn new(
        b0: [i32; 32],
        w0: [i8; 32 * WIDTH],
        b1: [i32; 32],
        w1: [i8; 32 * 64],
        w2: [i8; 128],
        b2: i32,
    ) -> Dense {
        #[allow(unused_mut)]
        let mut d = Dense {
            b0,
            w0,
            b1,
            w1,
            w2,
            b2,
        };
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))
        ))]
        super::simd::avx2::permute_dense(&mut d, [0, 2, 4, 6, 1, 3, 5, 7]);
        d
    }

    #[cfg(test)]
    pub(super) fn unpermuted(&self) -> Dense {
        #[allow(unused_mut)]
        let mut d = self.clone();
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(all(
                target_feature = "avx512f",
                target_feature = "avx512bw",
                target_feature = "avx512vnni"
            ))
        ))]
        super::simd::avx2::permute_dense(&mut d, [0, 4, 1, 5, 2, 6, 3, 7]);
        d
    }

    fn parse(net: &[u8]) -> Dense {
        debug_assert_eq!(net.len(), NETWORK_BYTES);
        let biases = |b: &[u8]| -> [i32; 32] { std::array::from_fn(|o| i32_at(b, 4 * o)) };
        let w0_at = 128;
        let b1_at = w0_at + 32_768;
        let w1_at = b1_at + 128;
        let b2_at = w1_at + 2_048;
        let w2_at = b2_at + 4;
        Dense::new(
            biases(&net[..128]),
            std::array::from_fn(|i| net[w0_at + i] as i8),
            biases(&net[b1_at..w1_at]),
            std::array::from_fn(|i| net[w1_at + i] as i8),
            std::array::from_fn(|i| net[w2_at + i] as i8),
            i32_at(net, b2_at),
        )
    }
}

/// One of the two row tables, on large pages where the platform has them: rows are
/// read at random from hundreds of megabytes, and with small pages nearly every row
/// would also miss the TLB.
pub(super) struct Table<T: Zeroable>(LargePageArray<T>);

impl<T: Zeroable + Copy> Table<T> {
    /// `len` zeros.
    pub(super) fn zeroed(len: usize) -> Table<T> {
        Table(LargePageArray::zeroed(len))
    }

    /// `len` values of `N` bytes each, decoded from `bytes` by `conv`.
    pub(super) fn decode<const N: usize>(bytes: &[u8], conv: fn([u8; N]) -> T) -> Table<T> {
        let chunks = bytes.as_chunks::<N>().0;
        let mut table = Table::zeroed(chunks.len());
        for (out, &c) in table.iter_mut().zip(chunks) {
            *out = conv(c);
        }
        table
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[T] {
        &self.0
    }
}

impl<T: Zeroable + Copy> Clone for Table<T> {
    fn clone(&self) -> Self {
        Table(LargePageArray::from_slice(&self.0))
    }
}

impl<T: Zeroable> std::ops::Deref for Table<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T: Zeroable> std::ops::DerefMut for Table<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<T: Zeroable + Copy> FromIterator<T> for Table<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let values: Vec<T> = iter.into_iter().collect();
        Table(LargePageArray::from_slice(&values))
    }
}

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(0);

/// A fresh model identity: unique for the life of the process, never 0.
pub(super) fn next_model_id() -> u64 {
    NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed) + 1
}

/// The loaded model.
#[derive(Clone)]
pub(super) struct Model {
    /// Unique per loaded model, never 0; unlike an address it is never reused.
    pub(super) id: u64,
    pub(super) bias: Vec<i16>,
    pub(super) primary: Table<i16>,
    pub(super) auxiliary: Table<i8>,
    pub(super) networks: Vec<Dense>,
    pub(super) king_piece: Vec<f32>,
    pub(super) units: Vec<i16>,
    pub(super) bases: Vec<i32>,
    pub(super) relations: Vec<u32>,
    pub(super) attack_class: [i32; 32],
}

fn i32_at(b: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(b[at..at + 4].try_into().expect("four bytes"))
}

fn i16s(b: &[u8]) -> Vec<i16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Reads `path`, but never more than `limit + 1` bytes: a result longer than `limit`
/// says the file is too large without reading the rest of it.
pub(super) fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, NnueError> {
    use std::io::Read;
    let io = |source| NnueError::Io {
        path: path.display().to_string(),
        source,
    };
    let file = std::fs::File::open(path).map_err(io)?;
    let hint = file.metadata().map_or(0, |m| m.len()).min(limit + 1);
    let mut bytes = Vec::with_capacity(hint as usize);
    file.take(limit + 1).read_to_end(&mut bytes).map_err(io)?;
    Ok(bytes)
}

/// The largest NAGISA-NNBIN container the legacy loader can accept: the header, a directory of the most
/// sections it allows, every section at its largest, and the 64-byte alignment before
/// each. A larger file is rejected after reading one byte past this, not read whole.
pub(super) fn max_nn_bin_size() -> u64 {
    let sections: u64 = super::loader::REQUIRED.iter().map(|s| s.max + 63).sum();
    128 + 64 * 112 + 63 + sections
}

fn invalid(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}

impl Model {
    // 76項以内。各項を2^15倍してi16化すれば、表サイズを半減しつつ差分を何回重ねても丸めは増えない。
    pub(super) fn prepare_progress(&mut self) {
        self.units = if self.king_piece.iter().all(|v| v.abs() <= 0.999) {
            self.king_piece
                .iter()
                .map(|x| (x * 32_768.0).round() as i16)
                .collect()
        } else {
            Vec::new()
        };
    }

    /// Builds the model from named sections, each of exactly the size [`FILES`] gives.
    pub(super) fn from_sections<'a>(
        get: impl Fn(&str) -> Option<&'a [u8]>,
    ) -> Result<Model, NnueError> {
        let mut parts: [&[u8]; FILES.len()] = [&[]; FILES.len()];
        for (slot, &(name, size)) in parts.iter_mut().zip(FILES.iter()) {
            let bytes = get(name).ok_or_else(|| invalid(format!("missing section {name}")))?;
            if bytes.len() != size {
                return Err(NnueError::SizeMismatch {
                    expected: size,
                    got: bytes.len(),
                });
            }
            *slot = bytes;
        }
        let [
            bias,
            primary,
            aux,
            nets,
            king_piece,
            bases,
            relations,
            attack,
        ] = parts;
        let attack: Vec<i32> = i32s(attack);
        let mut model = Model {
            id: next_model_id(),
            bias: i16s(bias),
            primary: Table::decode(primary, i16::from_le_bytes),
            auxiliary: Table::decode(aux, |[b]: [u8; 1]| b as i8),
            networks: nets
                .as_chunks::<NETWORK_BYTES>()
                .0
                .iter()
                .map(|n| Dense::parse(n))
                .collect(),
            units: Vec::new(),
            king_piece: f32s(king_piece),
            bases: i32s(bases),
            relations: u32s(relations),
            attack_class: attack.try_into().expect("32 entries"),
        };
        model.validate()?;
        model.prepare_progress();
        Ok(model)
    }

    /// Every tensor at its length, and the reference's `validate_attack_class`: every
    /// code but the empty ones, the kings (`& 15 == 8`) and the unused 15th of each
    /// colour must name one of the fourteen classes.
    pub(super) fn validate(&self) -> Result<(), NnueError> {
        let lengths = [
            (self.bias.len(), WIDTH),
            (self.primary.len(), PRIMARY_ROWS * WIDTH),
            (self.auxiliary.len(), AUX_ROWS * WIDTH),
            (self.networks.len(), NETWORKS),
            (self.king_piece.len(), SQ_NB * PIECE_DIMS),
            (self.bases.len(), 32 * 32 * 2),
            (self.relations.len(), ATTACK_CLASSES * SQ_NB * SQ_NB),
        ];
        if lengths.iter().any(|&(got, want)| got != want)
            || self
                .networks
                .iter()
                .any(|n| n.w0.len() != 32 * WIDTH || n.w1.len() != 32 * 64)
        {
            return Err(invalid("a Threat32 tensor has the wrong length"));
        }
        let valid = (1..31).all(|code: usize| {
            code & 15 == 8
                || code & 15 == 15
                || (0..ATTACK_CLASSES as i32).contains(&self.attack_class[code])
        });
        if !valid {
            return Err(invalid(
                "the piece attack map holds an attack class outside 0..14",
            ));
        }
        Ok(())
    }

    /// The reference's `load_packed`: a NAGISA-NNBIN v1 image, validated in full by the
    /// loader (header, directory, sizes, padding, every SHA-256, the manifest).
    pub(super) fn from_nn_bin(bytes: &[u8]) -> Result<Model, NnueError> {
        let sections: HashMap<String, &[u8]> =
            super::loader::read_sections(bytes).map_err(invalid)?;
        Model::from_sections(|name| sections.get(name).copied())
    }

    /// The reference's `load_split`: the eight component files in `dir`, each of its
    /// exact size. Used only when `nn.bin` is confirmed absent.
    ///
    /// Each file is read at most one byte past its expected size, and a wrong size is
    /// rejected before the next file is opened, so a stray large file costs no more than
    /// the model itself.
    pub(super) fn from_split(dir: &Path) -> Result<Model, NnueError> {
        let mut files: Vec<(&str, Vec<u8>)> = Vec::with_capacity(FILES.len());
        for (name, size) in FILES {
            let bytes = read_bounded(&dir.join(name), size as u64)?;
            if bytes.len() != size {
                return Err(NnueError::SizeMismatch {
                    expected: size,
                    got: bytes.len(),
                });
            }
            files.push((name, bytes));
        }
        Model::from_sections(|name| {
            files
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, b)| b.as_slice())
        })
    }
}
