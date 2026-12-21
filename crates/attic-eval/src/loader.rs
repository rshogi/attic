//! SFNN-1536 network-file (`nn.bin`) parsing and validation, ported from the
//! reference engine.
//!
//! Which failures are fatal follows the reference exactly:
//!
//! - The **version word** is a hard failure on mismatch: the file is then a
//!   different serialization format and parsing cannot continue.
//! - The **file-level, feature-transformer and layer-stack hashes** are only
//!   warnings; the load continues and the parameters are read as usual. They
//!   are topology-derived, but the reference tolerates old files, so this does
//!   too, surfacing the warnings as `info string` lines.
//! - The **architecture string** is read but never compared. It appears only
//!   inside the file-hash warning, rendered lossily so that non-UTF-8 bytes
//!   never fail the load.
//! - **Structural failures stay hard**: short reads, a bad LEB128 magic, an
//!   out-of-range value, and trailing bytes after the last stack.

use std::path::Path;

use crate::types::{NetDims, NetHeader, NnueError, NnueNetwork, NnueNetworkBuilder};

// One version word for every NNUE architecture, so it identifies the format
// and never the shape — which is why the hashes below have to.
const NNUE_VERSION: u32 = 0x7AF3_2F16;

#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
const NNUE_HASH_VALUE: u32 = 0x3C20_3B32;
// Rijin's file carries the SFNN hash too, and an architecture string of its own.
/// Sirius's header hash. Unlike the other SFNN shapes' it is not a warning when it differs:
/// the file's layout depends on it (see [`parse_from_bytes`] under the threat shape).
#[cfg(feature = "sfnn_threat")]
const NNUE_HASH_VALUE: u32 = 0x684F_7658;
#[cfg(feature = "sfnn")]
const FT_HASH: u32 = 0x5F13_4AB8;
#[cfg(feature = "sfnn")]
const NET_HASH: u32 = 0x6333_718A;
#[cfg(feature = "sfnn_txd")]
const ARCH_STRING: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm2(Friend)[265945->768x2],Network=SFNN-768{LayerStack=9}";
#[cfg(all(
    feature = "sfnn",
    not(any(feature = "sfnn_threat", feature = "sfnn_txd"))
))]
const ARCH_STRING: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA_hm(Friend)[73305->1536x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-15](ClippedReLU[15](AffineTransform[15<-3072](InputSlice[3072(0:3072)]))))){LayerStack=9}";
/// The architecture string Sirius's loader substitutes for the empty one its file carries.
#[cfg(feature = "sfnn_threat")]
const ARCH_STRING: &str = "ModelType=SFNNWithoutPsqt;Features=HalfKA2_hm(Friend)[73305->1024x2],Threat=218016,ThreatProfile=23,Network=SFNN_HALFKA2_1024_15_64_8GP{LayerStack=8;Bucket=GP(0.620586,0.820163,0.916409,0.961542,0.984851,0.996475,1.116108)}";
/// The `ThreatProfile` the threat block was made for. Any other profile is another
/// attacker set, whose rows are numbered differently.
#[cfg(feature = "sfnn_threat")]
const THREAT_PROFILE: u32 = 23;
// The four SFNN constants above are the 1536 network's, and every SFNN shape
// shares them: the 1024 file carries these same hashes, which is why a clean
// load of it has no warning to report. Only the architecture string differs
// between the files, and it is read and never compared.

// The standard shapes' hashes were read out of files YaneuraOu itself wrote —
// `external/kp256.zip` and `assets/eval/halfkp256/hao/nn.bin` — rather than
// derived from the C++ template parameters a second time. A mismatch here is
// only a warning, so a wrong constant would not fail: it would quietly print
// that every correct file is suspect.
//
// Note `AffineTransform[32<-512]` in the strings: a build with SSSE3 writes
// `AffineTransformSparseInput` there, and the hash is the same either way.
#[cfg(feature = "nnue_kp_256x2_32_32")]
const NNUE_HASH_VALUE: u32 = 0x5C64_64A9;
#[cfg(feature = "nnue_kp_256x2_32_32")]
const FT_HASH: u32 = 0x3F57_15FF;
#[cfg(feature = "nnue_kp_256x2_32_32")]
const NET_HASH: u32 = 0x6333_7156;
#[cfg(feature = "nnue_kp_256x2_32_32")]
const ARCH_STRING: &str = "Features=K+P[1710->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-512](InputSlice[512(0:512)])))))";

// No released network has this shape, so these were not read out of a file.
// They follow from the three that were, each hash depending on one thing the
// shapes vary: the transformer's is the feature set's constant xor `2 · width`
// (KP256's `0x3F5715FF` gives `0x3F5716FF` at 128, as HalfKP's two agree), the
// dense stack's depends on the width it reads and not the features (HalfKP128's
// `0x63337136`), and the header's is their xor. Manaka's exporter writes the
// same numbers.
#[cfg(feature = "nnue_kp_128x2_32_32")]
const NNUE_HASH_VALUE: u32 = 0x5C64_67C9;
#[cfg(feature = "nnue_kp_128x2_32_32")]
const FT_HASH: u32 = 0x3F57_16FF;
#[cfg(feature = "nnue_kp_128x2_32_32")]
const NET_HASH: u32 = 0x6333_7136;
#[cfg(feature = "nnue_kp_128x2_32_32")]
const ARCH_STRING: &str = "Features=K+P[1710->128x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-256](InputSlice[256(0:256)])))))";

#[cfg(feature = "nnue_halfkp_256x2_32_32")]
const NNUE_HASH_VALUE: u32 = 0x3E5A_A6EE;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
const FT_HASH: u32 = 0x5D69_D7B8;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
const NET_HASH: u32 = 0x6333_7156;
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->256x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-512](InputSlice[512(0:512)])))))";

// The two files below were checked against the reference's own formulas: the
// feature-transformer hash is `0x5D69D5B8 ^ (2 * width)`, the network hash folds
// the layer widths into a chain, and the header hash is their xor. The hashes in
// `halfkp128/kiouai/nn.bin` and `halfkp768/aoba/nn.bin` come out as written here.
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
const NNUE_HASH_VALUE: u32 = 0x3E5A_A58E;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
const FT_HASH: u32 = 0x5D69_D4B8;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
const NET_HASH: u32 = 0x6333_7136;
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->128x2],Network=AffineTransform[1<-32](ClippedReLU[32](AffineTransform[32<-32](ClippedReLU[32](AffineTransform[32<-256](InputSlice[256(0:256)])))))";

// The architecture string in AobaNNUE's file still says `256x2` and 256-wide
// layers, a leftover of the network it was trained from. It is read and never
// compared, so nothing here depends on it; the hashes and the size are what say
// 768x2-16-64.
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
const NNUE_HASH_VALUE: u32 = 0x3E5A_A222;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
const FT_HASH: u32 = 0x5D69_D3B8;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
const NET_HASH: u32 = 0x6333_719A;
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
const ARCH_STRING: &str = "Features=HalfKP(Friend)[125388->768x2],Network=AffineTransform[1<-64](ClippedReLU[64](AffineTransform[64<-16](ClippedReLU[16](AffineTransform[16<-1536](InputSlice[1536(0:1536)])))))";
const LEB128_MAGIC: &[u8; 17] = b"COMPRESSED_LEB128";

/// Warning body for a feature-transformer or layer-stack hash mismatch,
/// mirroring the reference's wording down to the spacing.
const SECTION_HASH_WARNING: &str = "Warning : nn.bin hash mismatch.";

/// Reads and validates the SFNN-1536 network file at `path`, discarding any
/// non-fatal warnings. Use [`load_network_with_warnings`] to surface them.
pub fn load_network(path: &Path) -> Result<NnueNetwork, NnueError> {
    load_network_with_warnings(path).map(|(net, _warnings)| net)
}

/// Reads and validates the SFNN-1536 network file at `path`, returning it with
/// any non-fatal warning bodies; an empty vector means a clean load.
pub fn load_network_with_warnings(path: &Path) -> Result<(NnueNetwork, Vec<String>), NnueError> {
    load_network_with_dims(path, &NetDims::STANDARD)
}

/// Like [`load_network_with_warnings`] but reads the file against `dims`.
///
/// The serialization is the same for every SFNN shape — header, feature
/// transformer, then one block per layer stack — so only the read sizes change.
/// [`NetDims::HALFKA2304`] loads the network NAGISA V4 ships, and
/// [`NetDims::HALFKA1024`] the one NAGISA V3 does.
pub fn load_network_with_dims(
    path: &Path,
    dims: &NetDims,
) -> Result<(NnueNetwork, Vec<String>), NnueError> {
    let bytes = std::fs::read(path).map_err(|e| NnueError::Io {
        path: path.display().to_string(),
        source: e,
    })?;
    let sha256 = sha256::digest(&bytes);
    parse_from_bytes(&bytes, dims, sha256)
}

#[cfg(not(any(feature = "sfnn_threat", feature = "sfnn_txd")))]
fn parse_from_bytes(
    bytes: &[u8],
    dims: &NetDims,
    sha256: [u8; 32],
) -> Result<(NnueNetwork, Vec<String>), NnueError> {
    let mut warnings = Vec::new();
    let mut reader = ByteReader::new(bytes);
    let header = read_header(&mut reader, &mut warnings)?;
    // The builder allocates its arena up front and hands out mutable views, so
    // the ~215 MiB `ft_weights` is decoded straight into its final home.
    let mut builder = NnueNetworkBuilder::with_dims(header, sha256, dims);

    let ft_hash = reader.read_u32_le()?;
    if ft_hash != FT_HASH {
        warnings.push(SECTION_HASH_WARNING.to_string());
    }
    read_i16_block_into(&mut reader, builder.ft_biases_mut())?;
    scale_ft_i16_x2_in_place(builder.ft_biases_mut())?;
    read_i16_block_into(&mut reader, builder.ft_weights_mut())?;
    scale_ft_i16_x2_in_place(builder.ft_weights_mut())?;
    for i in 0..dims.layer_stacks {
        read_network_block(&mut reader, &mut builder, i, &mut warnings)?;
    }
    reader.assert_eof()?;
    let net = builder.build();
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    let net = reorder_lanes_if_sparse(net, dims);
    Ok((net, warnings))
}

/// `net` in the lane order that makes fc_0's sparse input sparser ([`crate::lane_order`]),
/// where this build runs the sparse fc_0 and `net` has this build's dimensions; otherwise `net`
/// as the file lays it out. A file read against other dimensions (the loader tests do that)
/// is never evaluated, and a dense fc_0 gains nothing from the order.
#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
fn reorder_lanes_if_sparse(net: NnueNetwork, dims: &NetDims) -> NnueNetwork {
    if crate::network::SPARSE_FC_0
        && dims_match_build(dims)
        && net.stacks.iter().all(|s| !s.fc_0_weights_col.is_empty())
    {
        crate::lane_order::reorder(net)
    } else {
        net
    }
}

/// Whether `dims` are the dimensions this build evaluates.
#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
fn dims_match_build(dims: &NetDims) -> bool {
    let own = NetDims::STANDARD;
    (
        dims.hidden_size,
        dims.num_features,
        dims.layer_stacks,
        dims.fc_0_output,
        dims.fc_0_padded_input,
        dims.fc_1_output,
        dims.fc_1_padded_input,
        dims.fc_2_output,
        dims.fc_2_padded_input,
        dims.threat_rows,
    ) == (
        own.hidden_size,
        own.num_features,
        own.layer_stacks,
        own.fc_0_output,
        own.fc_0_padded_input,
        own.fc_1_output,
        own.fc_1_padded_input,
        own.fc_2_output,
        own.fc_2_padded_input,
        own.threat_rows,
    )
}

/// Sirius's file: header, feature transformer (LEB128, at the scale the file holds), the
/// threat profile and the raw int8 threat block, then eight layer stacks.
///
/// Where the other SFNN files are loose about what they accept, this one is not. Its header
/// hash and its empty architecture string are what say the block after the transformer is
/// there and how its rows are numbered, so a file that differs in either is a different
/// network and is refused, not warned about. The two section hashes keep the reference's
/// behaviour (a warning only).
#[cfg(feature = "sfnn_threat")]
fn parse_from_bytes(
    bytes: &[u8],
    dims: &NetDims,
    sha256: [u8; 32],
) -> Result<(NnueNetwork, Vec<String>), NnueError> {
    let mut warnings = Vec::new();
    let mut reader = ByteReader::new(bytes);
    let header = read_threat_header(&mut reader)?;
    let mut builder = NnueNetworkBuilder::with_dims(header, sha256, dims);

    let ft_hash = reader.read_u32_le()?;
    if ft_hash != FT_HASH {
        warnings.push(SECTION_HASH_WARNING.to_string());
    }
    // Not `read_i16_block_into`: that one falls back to plain `i16`s when the magic is
    // absent, and Sirius's loader has no such case. Not scaled either: the accumulator is at
    // the file's scale, and its transform is made for that (see `crate::transformer`).
    read_leb128_i16_into(&mut reader, builder.ft_biases_mut())?;
    read_leb128_i16_into(&mut reader, builder.ft_weights_mut())?;

    let profile = reader.read_u32_le()?;
    if profile != THREAT_PROFILE {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "threat block profile {profile} does not match {THREAT_PROFILE}, the only one this build reads"
            ),
        });
    }
    let raw = reader.read_slice(dims.threat_rows * dims.hidden_size)?;
    for (slot, &byte) in builder.threat_weights_mut().iter_mut().zip(raw) {
        *slot = byte as i8;
    }

    for i in 0..dims.layer_stacks {
        read_network_block(&mut reader, &mut builder, i, &mut warnings)?;
    }
    reader.assert_eof()?;
    Ok((builder.build(), warnings))
}

/// Rijin's file: the standard SFNN header and layout, with the feature transformer's
/// weight block running on past the 73,305 HalfKA_hm2 rows into the 192,640 threat rows
/// (`kWeightRows`), all in one LEB128 block. The HalfKA part is doubled, as every SFNN
/// transformer is; of each threat row only the 256 lanes Rijin reads are kept, as the bytes
/// the file holds (they are doubled where they are added, see [`crate::threat_txd`]).
#[cfg(feature = "sfnn_txd")]
fn parse_from_bytes(
    bytes: &[u8],
    dims: &NetDims,
    sha256: [u8; 32],
) -> Result<(NnueNetwork, Vec<String>), NnueError> {
    use crate::threat_txd::{HALF_WIDTH, THREAT_WIDTH};

    let mut warnings = Vec::new();
    let mut reader = ByteReader::new(bytes);
    let header = read_header(&mut reader, &mut warnings)?;
    let mut builder = NnueNetworkBuilder::with_dims(header, sha256, dims);

    let ft_hash = reader.read_u32_le()?;
    if ft_hash != FT_HASH {
        warnings.push(SECTION_HASH_WARNING.to_string());
    }
    read_leb128_i16_into(&mut reader, builder.ft_biases_mut())?;
    scale_ft_i16_x2_in_place(builder.ft_biases_mut())?;

    let hidden = dims.hidden_size;
    let mut leb = Leb128Block::open(&mut reader, hidden * (dims.num_features + dims.threat_rows))?;
    leb.read_into(builder.ft_weights_mut())?;
    scale_ft_i16_x2_in_place(builder.ft_weights_mut())?;
    let second = hidden / 2;
    let mut row = vec![0i16; hidden];
    let threat = builder.threat_weights_mut();
    for (r, dst) in threat
        .as_chunks_mut::<THREAT_WIDTH>()
        .0
        .iter_mut()
        .enumerate()
    {
        leb.read_into(&mut row)?;
        let lanes = row[..HALF_WIDTH]
            .iter()
            .chain(&row[second..second + HALF_WIDTH]);
        for (slot, &v) in dst.iter_mut().zip(lanes) {
            *slot = i8::try_from(v).map_err(|_| NnueError::InvalidFormat {
                reason: format!("threat row {r} holds {v}, which does not fit a byte"),
            })?;
        }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    crate::simd::avx2_post_ft::permute_threat_weights_avx2(threat);
    leb.finish()?;

    for i in 0..dims.layer_stacks {
        read_network_block(&mut reader, &mut builder, i, &mut warnings)?;
    }
    reader.assert_eof()?;
    crate::threat_txd::warm_up();
    Ok((reorder_lanes_if_sparse(builder.build(), dims), warnings))
}

/// A LEB128 block read in pieces: the magic and the byte count up front, then the values
/// into consecutive slices, then a check that exactly the payload was used.
#[cfg(feature = "sfnn_txd")]
struct Leb128Block<'a> {
    payload: &'a [u8],
    pos: usize,
    remaining: usize,
}

#[cfg(feature = "sfnn_txd")]
impl<'a> Leb128Block<'a> {
    fn open(reader: &mut ByteReader<'a>, count: usize) -> Result<Self, NnueError> {
        let magic = reader.read_slice(LEB128_MAGIC.len())?;
        if magic != LEB128_MAGIC {
            return Err(NnueError::InvalidFormat {
                reason: "expected LEB128 magic for the feature transformer weights".to_string(),
            });
        }
        let bytes_left = reader.read_u32_le()? as usize;
        if bytes_left > count.saturating_mul(3) {
            return Err(NnueError::InvalidFormat {
                reason: format!(
                    "LEB128 bytes_left {bytes_left} exceeds the bound for {count} values"
                ),
            });
        }
        Ok(Self {
            payload: reader.read_slice(bytes_left)?,
            pos: 0,
            remaining: count,
        })
    }

    fn read_into(&mut self, out: &mut [i16]) -> Result<(), NnueError> {
        if out.len() > self.remaining {
            return Err(NnueError::InvalidFormat {
                reason: "LEB128 block has fewer values than the shape needs".to_string(),
            });
        }
        self.remaining -= out.len();
        for slot in out.iter_mut() {
            let v = read_signed_leb128(self.payload, &mut self.pos)?;
            *slot = i16::try_from(v).map_err(|_| NnueError::InvalidFormat {
                reason: format!("LEB128 value {v} out of i16 range"),
            })?;
        }
        Ok(())
    }

    fn finish(self) -> Result<(), NnueError> {
        if self.remaining != 0 || self.pos != self.payload.len() {
            return Err(NnueError::InvalidFormat {
                reason: format!(
                    "LEB128 block: {} values unread, {} bytes unused",
                    self.remaining,
                    self.payload.len() - self.pos
                ),
            });
        }
        Ok(())
    }
}

/// Sirius's header: the version, the hash `0x684f7658`, and an architecture string of
/// length zero (its loader then uses a built-in one, which [`ARCH_STRING`] spells).
#[cfg(feature = "sfnn_threat")]
fn read_threat_header(reader: &mut ByteReader) -> Result<NetHeader, NnueError> {
    let version = reader.read_u32_le()?;
    if version != NNUE_VERSION {
        return Err(NnueError::InvalidFormat {
            reason: format!("NNUE header version mismatch: expected {NNUE_VERSION} got {version}"),
        });
    }
    let hash = reader.read_u32_le()?;
    if hash != NNUE_HASH_VALUE {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "header hash {hash:#010x} is not {NNUE_HASH_VALUE:#010x}: this build reads only \
                 Sirius's threat network (sfnn_halfkahm2_threat_1024_15_64_8gp)"
            ),
        });
    }
    let arch_size = reader.read_u32_le()?;
    if arch_size != 0 {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "architecture string of {arch_size} bytes: this build reads only the file \
                 that leaves it empty, as Sirius's does"
            ),
        });
    }
    Ok(NetHeader {
        version,
        hash,
        arch_id: ARCH_STRING.to_string(),
    })
}

#[cfg(not(feature = "sfnn_threat"))]
fn read_header(
    reader: &mut ByteReader,
    warnings: &mut Vec<String>,
) -> Result<NetHeader, NnueError> {
    let version = reader.read_u32_le()?;
    if version != NNUE_VERSION {
        // The message shape is the reference's.
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "NNUE header version mismatch: expected {} got {}",
                NNUE_VERSION, version
            ),
        });
    }
    let hash = reader.read_u32_le()?;
    let arch_size = reader.read_u32_le()?;
    // `read_slice` already bounds the length against the file, so a short file
    // fails structurally here rather than later.
    let arch_bytes = reader.read_slice(arch_size as usize)?;
    let arch_id = String::from_utf8_lossy(arch_bytes).into_owned();
    // The message names the in-file and expected architecture strings, as the
    // reference's does.
    if hash != NNUE_HASH_VALUE {
        warnings.push(format!(
            "Warning: NNUE hash mismatch: expected {} got {} arch_in_file={} arch_expected={}",
            NNUE_HASH_VALUE, hash, arch_id, ARCH_STRING
        ));
    }
    Ok(NetHeader {
        version,
        hash,
        arch_id,
    })
}

/// Decode one signed-LEB128 block straight into `out`, whose length is the
/// value count.
#[cfg(not(any(feature = "sfnn_threat", feature = "sfnn_txd")))]
fn read_i16_block_into(reader: &mut ByteReader, out: &mut [i16]) -> Result<(), NnueError> {
    if reader.peek_slice(LEB128_MAGIC.len()) == Some(&LEB128_MAGIC[..]) {
        return read_leb128_i16_into(reader, out);
    }
    let raw = reader.read_slice(out.len() * 2)?;
    let (pairs, _) = raw.as_chunks::<2>();
    for (slot, bytes) in out.iter_mut().zip(pairs) {
        *slot = i16::from_le_bytes(*bytes);
    }
    Ok(())
}
fn read_leb128_i16_into(reader: &mut ByteReader, out: &mut [i16]) -> Result<(), NnueError> {
    let count = out.len();
    let magic = reader.read_slice(LEB128_MAGIC.len())?;
    if magic != LEB128_MAGIC {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "expected LEB128 magic {:?}, got {:?}",
                std::str::from_utf8(LEB128_MAGIC).unwrap_or("<non-utf8>"),
                String::from_utf8_lossy(magic),
            ),
        });
    }
    let bytes_left = reader.read_u32_le()? as usize;
    // Worst-case signed-LEB128 for an `i16` is 3 bytes, which bounds the
    // allocation against bad input.
    let upper_bound = count.saturating_mul(3);
    if bytes_left > upper_bound {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "LEB128 bytes_left {} exceeds upper bound {} for {} i16 values",
                bytes_left, upper_bound, count
            ),
        });
    }
    let payload = reader.read_slice(bytes_left)?;
    let mut pos = 0usize;
    for slot in out.iter_mut() {
        let v = read_signed_leb128(payload, &mut pos)?;
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&v) {
            return Err(NnueError::InvalidFormat {
                reason: format!("LEB128 value {} out of i16 range", v),
            });
        }
        *slot = v as i16;
    }
    if pos != payload.len() {
        return Err(NnueError::InvalidFormat {
            reason: format!(
                "LEB128 block has {} unused bytes after {} values",
                payload.len() - pos,
                count
            ),
        });
    }
    Ok(())
}

/// No-op for the shapes whose `ReadParameters` takes the plain `#else` arm.
#[cfg(not(feature = "sfnn"))]
fn scale_ft_i16_x2_in_place(_values: &mut [i16]) -> Result<(), NnueError> {
    Ok(())
}

/// The `scale_weights(true)` pass `ReadParameters` runs on a freshly-read
/// feature transformer: every bias and weight doubled.
///
/// **It belongs to the element-wise-multiply transformer and to nothing else.**
/// In `nnue_feature_transformer.h` it sits inside
/// `#if defined(USE_ELEMENT_WISE_MULTIPLY)`, next to the LEB128 read and the
/// `permute_weights` call, because that transformer clamps each half to
/// `127 * 2` and shifts by 9 — the doubled parameters are what those two
/// constants are scaled against. The `#else` arm, which is the one the
/// `256x2-32-32` shapes compile, reads the block plainly and leaves it alone:
/// its output transform clamps to `[0, 127]`, so a doubled accumulator
/// saturates where the real one does not.
///
/// This used to run for every shape. The KP256 build then evaluated the start
/// position at 90 where YaneuraOu says 125, and each of the four bench
/// positions off by more — every accumulator lane exactly twice the reference
/// value, which is the shape of the bug rather than a rounding difference.
#[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
fn scale_ft_i16_x2_in_place(values: &mut [i16]) -> Result<(), NnueError> {
    for slot in values.iter_mut() {
        let scaled = (*slot as i32) * 2;
        if !(i16::MIN as i32..=i16::MAX as i32).contains(&scaled) {
            return Err(NnueError::InvalidFormat {
                reason: format!(
                    "feature-transformer value {} out of range: ×2 scale overflows i16 (pre-scale bound is [-16_384, 16_383])",
                    slot
                ),
            });
        }
        *slot = scaled as i16;
    }
    Ok(())
}

fn read_signed_leb128(bytes: &[u8], pos: &mut usize) -> Result<i64, NnueError> {
    let mut result: i64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= bytes.len() {
            return Err(NnueError::InvalidFormat {
                reason: "LEB128 value truncated".to_string(),
            });
        }
        let byte = bytes[*pos];
        *pos += 1;
        if shift >= 64 {
            return Err(NnueError::InvalidFormat {
                reason: "LEB128 value exceeds 64 bits".to_string(),
            });
        }
        result |= ((byte & 0x7F) as i64).wrapping_shl(shift);
        shift += 7;
        if byte & 0x80 == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= (-1i64).wrapping_shl(shift);
            }
            return Ok(result);
        }
    }
}

fn read_network_block(
    reader: &mut ByteReader,
    builder: &mut NnueNetworkBuilder,
    stack: usize,
    warnings: &mut Vec<String>,
) -> Result<(), NnueError> {
    let net_hash = reader.read_u32_le()?;
    if net_hash != NET_HASH {
        warnings.push(SECTION_HASH_WARNING.to_string());
    }
    read_i32_into(reader, builder.fc_0_biases_mut(stack))?;
    read_i8_into(reader, builder.fc_0_weights_mut(stack))?;
    read_i32_into(reader, builder.fc_1_biases_mut(stack))?;
    read_i8_into(reader, builder.fc_1_weights_mut(stack))?;
    read_i32_into(reader, builder.fc_2_biases_mut(stack))?;
    read_i8_into(reader, builder.fc_2_weights_mut(stack))?;
    Ok(())
}

fn read_i32_into(reader: &mut ByteReader, out: &mut [i32]) -> Result<(), NnueError> {
    let bytes = reader.read_slice(out.len() * 4)?;
    for (i, slot) in out.iter_mut().enumerate() {
        let chunk = &bytes[i * 4..i * 4 + 4];
        *slot = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

fn read_i8_into(reader: &mut ByteReader, out: &mut [i8]) -> Result<(), NnueError> {
    let bytes = reader.read_slice(out.len())?;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = bytes[i] as i8;
    }
    Ok(())
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_slice(&mut self, n: usize) -> Result<&'a [u8], NnueError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| NnueError::InvalidFormat {
                reason: "read offset overflows usize".to_string(),
            })?;
        if end > self.bytes.len() {
            return Err(NnueError::SizeMismatch {
                expected: end,
                got: self.bytes.len(),
            });
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    /// Look at the next `n` bytes without consuming them.
    ///
    /// `None` when fewer than `n` remain, which is an ordinary answer here and
    /// not an error: the only caller is asking whether a magic is present.
    #[cfg(not(any(feature = "sfnn_threat", feature = "sfnn_txd")))]
    fn peek_slice(&self, n: usize) -> Option<&'a [u8]> {
        self.bytes.get(self.pos..self.pos.checked_add(n)?)
    }

    fn read_u32_le(&mut self) -> Result<u32, NnueError> {
        let s = self.read_slice(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn assert_eof(&self) -> Result<(), NnueError> {
        if self.pos != self.bytes.len() {
            Err(NnueError::SizeMismatch {
                expected: self.pos,
                got: self.bytes.len(),
            })
        } else {
            Ok(())
        }
    }
}

mod sha256 {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    const INIT: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = INIT;
        let bit_len: u64 = (data.len() as u64).wrapping_mul(8);

        let full_blocks = data.len() / 64;
        for i in 0..full_blocks {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[i * 64..(i + 1) * 64]);
            compress(&mut h, &block);
        }

        let remainder = &data[full_blocks * 64..];
        let mut tail = [0u8; 128];
        tail[..remainder.len()].copy_from_slice(remainder);
        tail[remainder.len()] = 0x80;
        if remainder.len() < 56 {
            tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
            let mut block = [0u8; 64];
            block.copy_from_slice(&tail[..64]);
            compress(&mut h, &block);
        } else {
            tail[120..128].copy_from_slice(&bit_len.to_be_bytes());
            let mut b1 = [0u8; 64];
            b1.copy_from_slice(&tail[..64]);
            compress(&mut h, &b1);
            let mut b2 = [0u8; 64];
            b2.copy_from_slice(&tail[64..128]);
            compress(&mut h, &b2);
        }

        let mut out = [0u8; 32];
        for (i, word) in h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let big_s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let temp1 = hh
                .wrapping_add(big_s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let big_s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = big_s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
}

#[cfg(all(test, not(any(feature = "sfnn_threat", feature = "sfnn_txd"))))]
mod tests {
    use super::*;

    const TEST_DIMS: NetDims = NetDims {
        hidden_size: 4,
        num_features: 2,
        layer_stacks: 1,
        fc_0_output: 2,
        fc_0_padded_input: 4,
        fc_1_output: 2,
        fc_1_padded_input: 2,
        fc_2_output: 1,
        fc_2_padded_input: 2,
        threat_rows: 0,
    };

    fn build_valid_bytes(dims: &NetDims, arch: &str) -> Vec<u8> {
        build_valid_bytes_arch(dims, arch.as_bytes())
    }

    /// [`build_valid_bytes`] with the architecture field as raw bytes, so that a
    /// test can feed a non-UTF-8 one.
    fn build_valid_bytes_arch(dims: &NetDims, arch: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&NNUE_VERSION.to_le_bytes());
        out.extend_from_slice(&NNUE_HASH_VALUE.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u32).to_le_bytes());
        out.extend_from_slice(arch);
        out.extend_from_slice(&FT_HASH.to_le_bytes());
        append_zero_leb128_block(&mut out, dims.hidden_size);
        append_zero_leb128_block(&mut out, dims.hidden_size * dims.num_features);
        for _ in 0..dims.layer_stacks {
            out.extend_from_slice(&NET_HASH.to_le_bytes());
            append_zeros(&mut out, dims.fc_0_output * 4);
            append_zeros(&mut out, dims.fc_0_output * dims.fc_0_padded_input);
            append_zeros(&mut out, dims.fc_1_output * 4);
            append_zeros(&mut out, dims.fc_1_output * dims.fc_1_padded_input);
            append_zeros(&mut out, dims.fc_2_output * 4);
            append_zeros(&mut out, dims.fc_2_output * dims.fc_2_padded_input);
        }
        out
    }

    fn append_zero_leb128_block(out: &mut Vec<u8>, count: usize) {
        out.extend_from_slice(LEB128_MAGIC);
        out.extend_from_slice(&(count as u32).to_le_bytes());
        out.resize(out.len() + count, 0);
    }

    fn append_zeros(out: &mut Vec<u8>, n: usize) {
        out.resize(out.len() + n, 0);
    }

    // The four helpers below only feed the FT-scale tests, and the standard
    // shapes scale nothing (`ft_scale_is_a_no_op_for_the_standard_shapes`).
    #[cfg(feature = "sfnn")]
    fn append_signed_leb128_block(out: &mut Vec<u8>, values: &[i16]) {
        out.extend_from_slice(LEB128_MAGIC);
        let len_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let payload_start = out.len();
        for &v in values {
            encode_signed_leb128(out, v as i64);
        }
        let bytes_left = (out.len() - payload_start) as u32;
        out[len_pos..len_pos + 4].copy_from_slice(&bytes_left.to_le_bytes());
    }

    #[cfg(feature = "sfnn")]
    fn encode_signed_leb128(out: &mut Vec<u8>, mut value: i64) {
        loop {
            let byte = (value as u8) & 0x7F;
            // An arithmetic shift preserves the sign bit signed LEB128 uses to
            // end the byte stream.
            value >>= 7;
            let sign_bit = byte & 0x40;
            if (value == 0 && sign_bit == 0) || (value == -1 && sign_bit != 0) {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    #[cfg(feature = "sfnn")]
    fn build_bytes_with_ft(dims: &NetDims, arch: &str, biases: &[i16], weights: &[i16]) -> Vec<u8> {
        assert_eq!(biases.len(), dims.hidden_size);
        assert_eq!(weights.len(), dims.hidden_size * dims.num_features);
        let mut out = Vec::new();
        out.extend_from_slice(&NNUE_VERSION.to_le_bytes());
        out.extend_from_slice(&NNUE_HASH_VALUE.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u32).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        out.extend_from_slice(&FT_HASH.to_le_bytes());
        append_signed_leb128_block(&mut out, biases);
        append_signed_leb128_block(&mut out, weights);
        for _ in 0..dims.layer_stacks {
            out.extend_from_slice(&NET_HASH.to_le_bytes());
            append_zeros(&mut out, dims.fc_0_output * 4);
            append_zeros(&mut out, dims.fc_0_output * dims.fc_0_padded_input);
            append_zeros(&mut out, dims.fc_1_output * 4);
            append_zeros(&mut out, dims.fc_1_output * dims.fc_1_padded_input);
            append_zeros(&mut out, dims.fc_2_output * 4);
            append_zeros(&mut out, dims.fc_2_output * dims.fc_2_padded_input);
        }
        out
    }

    #[cfg(feature = "sfnn")]
    const SCALE_DIMS: NetDims = NetDims {
        hidden_size: 5,
        num_features: 2,
        layer_stacks: 1,
        fc_0_output: 2,
        fc_0_padded_input: 5,
        fc_1_output: 2,
        fc_1_padded_input: 2,
        fc_2_output: 1,
        fc_2_padded_input: 2,
        threat_rows: 0,
    };

    #[test]
    fn valid_header_round_trips() {
        let bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        let (net, warnings) =
            parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should parse");
        assert!(
            warnings.is_empty(),
            "clean file must not warn: {warnings:?}"
        );
        assert_eq!(net.header.version, NNUE_VERSION);
        assert_eq!(net.header.hash, NNUE_HASH_VALUE);
        assert_eq!(net.header.arch_id, ARCH_STRING);
        assert_eq!(net.ft_biases.len(), TEST_DIMS.hidden_size);
        assert_eq!(
            net.ft_weights.len(),
            TEST_DIMS.hidden_size * TEST_DIMS.num_features
        );
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
        let stack = &net.stacks[0];
        assert_eq!(stack.fc_0_biases.len(), TEST_DIMS.fc_0_output);
        assert_eq!(
            stack.fc_0_weights.len(),
            TEST_DIMS.fc_0_output * TEST_DIMS.fc_0_padded_input
        );
        assert_eq!(stack.fc_1_biases.len(), TEST_DIMS.fc_1_output);
        assert_eq!(
            stack.fc_1_weights.len(),
            TEST_DIMS.fc_1_output * TEST_DIMS.fc_1_padded_input
        );
        assert_eq!(stack.fc_2_biases.len(), TEST_DIMS.fc_2_output);
        assert_eq!(
            stack.fc_2_weights.len(),
            TEST_DIMS.fc_2_output * TEST_DIMS.fc_2_padded_input
        );
        assert!(net.ft_biases.iter().all(|&x| x == 0));
        assert!(net.ft_weights.iter().all(|&x| x == 0));
    }

    #[test]
    fn different_arch_string_loads_without_complaint() {
        // The architecture string is never compared, so with matching hashes a
        // different one loads cleanly.
        let bytes = build_valid_bytes(&TEST_DIMS, "SFNNwoP1024");
        let (net, warnings) =
            parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should parse");
        assert!(
            warnings.is_empty(),
            "arch difference must not warn: {warnings:?}"
        );
        assert_eq!(net.header.arch_id, "SFNNwoP1024");
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
    }

    #[test]
    fn non_utf8_arch_string_loads_without_complaint() {
        // Raw, non-UTF-8 arch bytes are rendered lossily and never rejected.
        let bytes = build_valid_bytes_arch(&TEST_DIMS, &[0xFF, 0xFE, 0x00, 0x80]);
        let (net, warnings) =
            parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should parse");
        assert!(
            warnings.is_empty(),
            "arch bytes must not warn: {warnings:?}"
        );
        assert!(
            net.header.arch_id.contains('\u{FFFD}'),
            "non-UTF-8 bytes should render lossily, got {:?}",
            net.header.arch_id
        );
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
    }

    #[test]
    fn short_read_is_rejected() {
        let bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        let truncated = &bytes[..bytes.len() - 5];
        let err = parse_from_bytes(truncated, &TEST_DIMS, [0u8; 32]).unwrap_err();
        assert!(
            matches!(err, NnueError::SizeMismatch { .. }),
            "expected SizeMismatch, got {:?}",
            err
        );
    }

    #[test]
    fn oversize_trailer_is_rejected() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        let err = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).unwrap_err();
        match err {
            NnueError::SizeMismatch { expected, got } => {
                assert_eq!(got, expected + 3);
            }
            other => panic!("expected SizeMismatch, got {:?}", other),
        }
    }

    #[test]
    fn wrong_version_is_hard_rejected_with_reference_message() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        bytes[..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        let err = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).unwrap_err();
        match err {
            NnueError::InvalidFormat { reason } => {
                assert!(
                    reason.contains("NNUE header version mismatch: expected")
                        && reason.contains("got"),
                    "expected the reference version-mismatch message shape, got: {reason}"
                );
            }
            other => panic!("expected InvalidFormat, got {:?}", other),
        }
    }

    #[test]
    fn wrong_top_level_hash_loads_with_warning() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        bytes[4..8].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let (net, warnings) = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should load");
        assert_eq!(
            warnings.len(),
            1,
            "expected a single warning, got {warnings:?}"
        );
        let w = &warnings[0];
        assert!(
            w.contains("Warning: NNUE hash mismatch: expected"),
            "got: {w}"
        );
        assert!(w.contains(&format!("got {}", 0x1234_5678u32)), "got: {w}");
        assert!(
            w.contains(&format!("arch_expected={ARCH_STRING}")),
            "got: {w}"
        );
        assert_eq!(net.ft_biases.len(), TEST_DIMS.hidden_size);
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
        assert!(net.ft_biases.iter().all(|&x| x == 0));
    }

    #[test]
    fn wrong_ft_hash_loads_with_section_warning() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        let ft_hash_pos = 12 + ARCH_STRING.len();
        bytes[ft_hash_pos..ft_hash_pos + 4].copy_from_slice(&0x0BAD_F00Du32.to_le_bytes());
        let (net, warnings) = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should load");
        assert_eq!(warnings, vec![SECTION_HASH_WARNING.to_string()]);
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
    }

    #[test]
    fn wrong_net_hash_loads_with_section_warning() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        // The single layer-stack's net_hash is the last 4-byte word before its
        // parameter blocks.
        let ft_bias_block = LEB128_MAGIC.len() + 4 + TEST_DIMS.hidden_size;
        let ft_weight_block =
            LEB128_MAGIC.len() + 4 + TEST_DIMS.hidden_size * TEST_DIMS.num_features;
        let net_hash_pos = 12 + ARCH_STRING.len() + 4 + ft_bias_block + ft_weight_block;
        bytes[net_hash_pos..net_hash_pos + 4].copy_from_slice(&0x0BAD_CAFEu32.to_le_bytes());
        let (net, warnings) = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).expect("should load");
        assert_eq!(warnings, vec![SECTION_HASH_WARNING.to_string()]);
        assert_eq!(net.stacks.len(), TEST_DIMS.layer_stacks);
    }

    #[cfg(feature = "sfnn")]
    #[test]
    fn corrupted_leb128_magic_is_rejected() {
        let mut bytes = build_valid_bytes(&TEST_DIMS, ARCH_STRING);
        let magic_start = 12 + ARCH_STRING.len() + 4;
        bytes[magic_start] = b'X';
        let err = parse_from_bytes(&bytes, &TEST_DIMS, [0u8; 32]).unwrap_err();
        assert!(
            matches!(err, NnueError::InvalidFormat { .. }),
            "expected InvalidFormat, got {:?}",
            err
        );
    }

    #[cfg(feature = "sfnn")]
    #[test]
    fn ft_scale_doubles_biases_and_weights() {
        let biases: [i16; 5] = [0, 1, -1, 16_383, -16_384];
        let weight_row: [i16; 5] = [0, 1, -1, 16_383, -16_384];
        let mut weights = Vec::with_capacity(SCALE_DIMS.hidden_size * SCALE_DIMS.num_features);
        for _ in 0..SCALE_DIMS.num_features {
            weights.extend_from_slice(&weight_row);
        }

        let bytes = build_bytes_with_ft(&SCALE_DIMS, ARCH_STRING, &biases, &weights);
        let (net, _warnings) =
            parse_from_bytes(&bytes, &SCALE_DIMS, [0u8; 32]).expect("should parse");

        let expected_row: [i16; 5] = [0, 2, -2, 32_766, -32_768];
        assert_eq!(&*net.ft_biases, &expected_row[..]);
        assert_eq!(net.ft_weights.len(), weights.len());
        for chunk in net.ft_weights.chunks(expected_row.len()) {
            assert_eq!(chunk, &expected_row[..]);
        }
    }

    #[cfg(feature = "sfnn")]
    #[test]
    fn ft_scale_rejects_overflow_bias() {
        let biases: [i16; 5] = [16_384, 0, 0, 0, 0];
        let weights = vec![0i16; SCALE_DIMS.hidden_size * SCALE_DIMS.num_features];

        let bytes = build_bytes_with_ft(&SCALE_DIMS, ARCH_STRING, &biases, &weights);
        let err = parse_from_bytes(&bytes, &SCALE_DIMS, [0u8; 32]).unwrap_err();

        match err {
            NnueError::InvalidFormat { reason } => {
                assert!(
                    reason.contains("16384"),
                    "expected message to name the offending value, got: {}",
                    reason
                );
                assert!(
                    reason.contains("out of range") || reason.contains("overflow"),
                    "expected message to mention overflow / out-of-range, got: {}",
                    reason
                );
            }
            other => panic!("expected InvalidFormat, got {:?}", other),
        }
    }

    /// The mirror of `ft_scale_doubles_biases_and_weights`, and the reason
    /// that one is gated. YaneuraOu runs `scale_weights(true)` over the
    /// freshly-read transformer only inside
    /// `#if defined(USE_ELEMENT_WISE_MULTIPLY)`: the doubled parameters are
    /// what that transformer's `127 * 2` clamp and 9-bit shift are scaled
    /// against. The `#else` arm, which is what the `256x2-32-32` shapes
    /// compile, reads the block plainly and clamps to `[0, 127]`. Attic
    /// doubled every shape, so a KP256 accumulator saturated where the
    /// reference's did not and the start position evaluated to 90 where
    /// YaneuraOu says 125.
    #[cfg(not(feature = "sfnn"))]
    #[test]
    fn ft_scale_is_a_no_op_for_the_standard_shapes() {
        let mut values: [i16; 5] = [0, 1, -1, 16_383, -16_384];
        scale_ft_i16_x2_in_place(&mut values).expect("nothing is scaled, so nothing overflows");
        assert_eq!(values, [0, 1, -1, 16_383, -16_384]);
    }

    #[test]
    fn leb128_decoder_handles_boundary_values() {
        let payload = [0x7F, 0x00, 0x01, 0xFF, 0x00, 0x80, 0x7F];
        let mut pos = 0usize;
        let mut decoded = Vec::new();
        for _ in 0..5 {
            decoded.push(read_signed_leb128(&payload, &mut pos).unwrap());
        }
        assert_eq!(decoded, vec![-1, 0, 1, 127, -128]);
        assert_eq!(pos, payload.len());
    }

    #[test]
    fn sha256_matches_nist_empty_vector() {
        let digest = sha256::digest(b"");
        let expected =
            hex_decode("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(digest, expected);
    }

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let digest = sha256::digest(b"abc");
        let expected =
            hex_decode("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(digest, expected);
    }

    #[test]
    fn sha256_matches_nist_long_vector() {
        let digest = sha256::digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        let expected =
            hex_decode("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(digest, expected);
    }

    fn hex_decode(s: &str) -> [u8; 32] {
        assert_eq!(s.len(), 64);
        let mut out = [0u8; 32];
        for (i, chunk) in s.as_bytes().chunks(2).enumerate() {
            out[i] = u8::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16).unwrap();
        }
        out
    }

    /// Reads a real NAGISA V4 `nn.bin` end to end, when one is pointed at.
    ///
    /// Skipped unless `ATTIC_HALFKA2304_NN` names a file — the network is
    /// 180MB and lives outside this repository.
    #[test]
    fn loads_sfnn_halfkahm2_2304_15_64_progress8ek_network() {
        let Ok(path) = std::env::var("ATTIC_HALFKA2304_NN") else {
            return;
        };
        let (net, warnings) =
            super::load_network_with_dims(std::path::Path::new(&path), &NetDims::HALFKA2304)
                .expect("HALFKA2304 network should parse");
        assert_eq!(net.header.version, 0x7AF3_2F16);
        // The arch string is read but never compared, so it is the one place
        // the file names its own shape. Fail loudly if we were handed a 1536.
        assert!(
            net.header.arch_id.contains("2304x2"),
            "arch_id={}",
            net.header.arch_id
        );
        // Hash mismatch is expected: NNUE_HASH_VALUE is the 1536 constant.
        eprintln!("warnings={warnings:?} arch={}", net.header.arch_id);
    }

    /// The NAGISA V3 counterpart: reads a real 1024 `nn.bin` end to end.
    ///
    /// The two 1024 shapes (`progress8kpabs` and `progress8ek`) share this layout
    /// and this test; they differ in the stack-selection rule, which loading does
    /// not touch.
    ///
    /// Skipped unless `ATTIC_HALFKA1024_NN` names a file (78,442,142 bytes in
    /// the copy this was written against). `load_network_with_dims` ends in an
    /// end-of-file check, so a layout that is off by a byte anywhere fails here
    /// rather than loading short.
    #[cfg(feature = "sfnn")]
    #[test]
    fn loads_sfnn_halfkahm2_1024_15_64_progress8kpabs_network() {
        let Ok(path) = std::env::var("ATTIC_HALFKA1024_NN") else {
            return;
        };
        let (net, warnings) =
            super::load_network_with_dims(std::path::Path::new(&path), &NetDims::HALFKA1024)
                .expect("HALFKA1024 network should parse");
        assert_eq!(net.header.version, 0x7AF3_2F16);
        // The arch string is the one place the file names its own shape. Fail
        // loudly if we were handed a 1536 or a 2304.
        assert!(
            net.header.arch_id.contains("1024x2"),
            "arch_id={}",
            net.header.arch_id
        );
        assert_eq!(net.stacks.len(), 9);
        assert!(warnings.is_empty(), "hash mismatches: {warnings:?}");
    }
}

/// The threat shape's file, on small dimensions: what it accepts and each way it is refused.
#[cfg(all(test, feature = "sfnn_threat"))]
mod threat_tests {
    use super::*;

    const DIMS: NetDims = NetDims {
        hidden_size: 4,
        num_features: 2,
        layer_stacks: 2,
        fc_0_output: 2,
        fc_0_padded_input: 4,
        fc_1_output: 2,
        fc_1_padded_input: 2,
        fc_2_output: 1,
        fc_2_padded_input: 2,
        threat_rows: 3,
    };

    fn encode_signed_leb128(out: &mut Vec<u8>, mut value: i64) {
        loop {
            let byte = (value as u8) & 0x7F;
            value >>= 7;
            let sign_bit = byte & 0x40;
            if (value == 0 && sign_bit == 0) || (value == -1 && sign_bit != 0) {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn append_leb128_block(out: &mut Vec<u8>, values: &[i16]) {
        out.extend_from_slice(LEB128_MAGIC);
        let len_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let start = out.len();
        for &v in values {
            encode_signed_leb128(out, v as i64);
        }
        let n = (out.len() - start) as u32;
        out[len_pos..len_pos + 4].copy_from_slice(&n.to_le_bytes());
    }

    fn ft_biases() -> Vec<i16> {
        vec![-3, 0, 62, -64]
    }

    fn ft_weights() -> Vec<i16> {
        // A value of each LEB128 width, negative and positive, so that nothing is doubled
        // or truncated unnoticed.
        vec![1, -1, 8191, -8192, 8192, -8193, 20_000, -20_000]
    }

    fn threat_block() -> Vec<u8> {
        (0..DIMS.threat_rows * DIMS.hidden_size)
            .map(|i| (i as i32 * 37 - 100) as u8)
            .collect()
    }

    /// A valid file for [`DIMS`], with the places a test may want to break exposed.
    struct Parts {
        version: u32,
        hash: u32,
        arch: Vec<u8>,
        raw_ft: bool,
        profile: u32,
        trailing: usize,
    }

    impl Parts {
        fn valid() -> Self {
            Parts {
                version: NNUE_VERSION,
                hash: NNUE_HASH_VALUE,
                arch: Vec::new(),
                raw_ft: false,
                profile: THREAT_PROFILE,
                trailing: 0,
            }
        }

        fn bytes(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&self.version.to_le_bytes());
            out.extend_from_slice(&self.hash.to_le_bytes());
            out.extend_from_slice(&(self.arch.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.arch);
            out.extend_from_slice(&FT_HASH.to_le_bytes());
            if self.raw_ft {
                for v in ft_biases().into_iter().chain(ft_weights()) {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                append_leb128_block(&mut out, &ft_biases());
                append_leb128_block(&mut out, &ft_weights());
            }
            out.extend_from_slice(&self.profile.to_le_bytes());
            out.extend_from_slice(&threat_block());
            for stack in 0..DIMS.layer_stacks {
                out.extend_from_slice(&NET_HASH.to_le_bytes());
                for k in 0..DIMS.fc_0_output {
                    out.extend_from_slice(&(100 * stack as i32 + k as i32).to_le_bytes());
                }
                out.extend((0..DIMS.fc_0_output * DIMS.fc_0_padded_input).map(|i| i as u8));
                for k in 0..DIMS.fc_1_output {
                    out.extend_from_slice(&(7 * k as i32 - 5).to_le_bytes());
                }
                out.extend((0..DIMS.fc_1_output * DIMS.fc_1_padded_input).map(|i| (3 * i) as u8));
                out.extend_from_slice(&(-9i32).to_le_bytes());
                out.extend((0..DIMS.fc_2_output * DIMS.fc_2_padded_input).map(|i| (5 * i) as u8));
            }
            out.resize(out.len() + self.trailing, 0);
            out
        }
    }

    fn parse(bytes: &[u8]) -> Result<(NnueNetwork, Vec<String>), NnueError> {
        parse_from_bytes(bytes, &DIMS, [0u8; 32])
    }

    fn reason(result: Result<(NnueNetwork, Vec<String>), NnueError>) -> String {
        match result {
            Err(NnueError::InvalidFormat { reason }) => reason,
            Err(other) => other.to_string(),
            Ok(_) => panic!("the file was accepted"),
        }
    }

    #[test]
    fn a_valid_file_loads_without_a_warning_and_nothing_is_scaled() {
        let (net, warnings) = parse(&Parts::valid().bytes()).expect("a valid file loads");
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(&*net.ft_biases, ft_biases().as_slice());
        assert_eq!(&*net.ft_weights, ft_weights().as_slice());
        let want: Vec<i8> = threat_block().into_iter().map(|b| b as i8).collect();
        assert_eq!(&*net.threat_weights, want.as_slice());
        assert_eq!(net.stacks.len(), DIMS.layer_stacks);
        assert_eq!(net.stacks[1].fc_0_biases()[1], 101);
        assert_eq!(net.stacks[0].fc_2_biases()[0], -9);
        assert_eq!(net.header.arch_id, ARCH_STRING);
    }

    #[test]
    fn a_wrong_version_is_refused() {
        let mut p = Parts::valid();
        p.version = 0x7af3_2f17;
        assert!(reason(parse(&p.bytes())).contains("version mismatch"));
    }

    #[test]
    fn another_networks_header_hash_is_refused_not_warned_about() {
        let mut p = Parts::valid();
        p.hash = 0x3C20_3B32;
        let why = reason(parse(&p.bytes()));
        assert!(why.contains("0x3c203b32"), "{why}");
        assert!(why.contains("0x684f7658"), "{why}");
    }

    #[test]
    fn a_non_empty_architecture_string_is_refused() {
        let mut p = Parts::valid();
        p.arch = b"ModelType=SFNNWithoutPsqt".to_vec();
        assert!(reason(parse(&p.bytes())).contains("architecture string of 25 bytes"));
    }

    #[test]
    fn a_threat_profile_other_than_23_is_refused() {
        let mut p = Parts::valid();
        p.profile = 3;
        assert!(reason(parse(&p.bytes())).contains("threat block profile 3"));
    }

    #[test]
    fn a_feature_transformer_without_the_leb128_magic_is_refused() {
        let mut p = Parts::valid();
        p.raw_ft = true;
        assert!(reason(parse(&p.bytes())).contains("LEB128 magic"));
    }

    #[test]
    fn trailing_bytes_and_a_short_file_are_refused() {
        let mut p = Parts::valid();
        p.trailing = 1;
        assert!(matches!(
            parse(&p.bytes()),
            Err(NnueError::SizeMismatch { .. })
        ));
        let bytes = Parts::valid().bytes();
        assert!(matches!(
            parse(&bytes[..bytes.len() - 1]),
            Err(NnueError::SizeMismatch { .. })
        ));
        // Cut inside the threat block.
        assert!(matches!(
            parse(&bytes[..bytes.len() / 2]),
            Err(NnueError::SizeMismatch { .. }) | Err(NnueError::InvalidFormat { .. })
        ));
    }

    #[test]
    fn a_wrong_section_hash_is_a_warning_as_in_the_reference() {
        let mut bytes = Parts::valid().bytes();
        let ft_hash_at = 12;
        bytes[ft_hash_at] ^= 0xFF;
        let (_, warnings) = parse(&bytes).expect("section hashes only warn");
        assert_eq!(warnings, vec![SECTION_HASH_WARNING.to_string()]);
    }
}
