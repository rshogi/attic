//! Reading p2shogi v9's two network files: `nn.bin` (the main network) and
//! `opn.bin` (the opening network).
//!
//! ## `nn.bin`
//!
//! ```text
//! u32 version (0x7AF32F22) | u32 hash | u32 arch_len | arch | u32 ft_hash
//! LEB128 ft_bias[1024] | LEB128 ft_w[73305][1024]        (one block or two)
//! i32 psqt_bias[8] | i32 psqt_w[73305][8]
//! i8 threat[groups][216720][64]
//! 8 x ( u32 hash | i32 b0[16] | i8 w0[16][1024] | i32 b1[64] | i8 w1[64][32]
//!       | i32 b2 | i8 w2[64] )
//! ```
//!
//! The architecture string pins every dimension this build compiles in, and also
//! carries the markers this reader insists on: `->I32K8:` (the transformer stored
//! at eight times 254), `AffineTransformL1Q128[` (the first dense layer's main
//! rows at 128) and `AffineTransformF1P128[` (the second layer stored at 128), and
//! `ThreatGroups=G:b0-..-b7` (which of the `G` threat tables each layer stack
//! reads). A file without one of them is a different network and is refused rather
//! than read with the wrong scales.
//!
//! ## `opn.bin`
//!
//! The same container without PSQT and threat: `HalfKA_hmK16` (16 king buckets),
//! a 2048-wide transformer, and eight heads of `16 <- 4096`, `32 <- 30`, `1 <- 32`.
//!
//! Ported from `p2nnue.cpp` (`load_network`, `read_fc`) and `p2nnue_opn.h`
//! (`load_impl`).

use std::path::Path;

use attic_storage::{ArenaLayout, ArenaSlice, LargePageArena, Section};

use super::features::{HALFKA_ROWS, PIECE_INPUTS};
use super::reader::Reader;
use super::threat::{THREAT_DIM, THREAT_OUT};
use crate::aligned::Aligned64;
use crate::types::NnueError;

pub(super) const FT: usize = 1024;
pub(super) const HALF: usize = FT / 2;
pub(super) const L1: usize = 16;
pub(super) const MAIN: usize = L1 - 1;
pub(super) const L2_PAD: usize = 32;
pub(super) const L3: usize = 64;
pub(super) const BUCKETS: usize = 8;
/// The transformer's scale: rows are stored at `254 * 8`.
pub(super) const FT_KS: u32 = 3;
pub(super) const FT_CLAMP: i16 = 254 << FT_KS;
/// `(lo * hi) >> FT_TRS`, the transform's output at `126 * 32`.
pub(super) const FT_TRS: u32 = 10;
/// The first layer's input is at `126 * 2^FT_MS`; its sum is shifted back by this.
pub(super) const FT_MS: u32 = 5;

pub(super) const OPN_W: usize = 2048;
pub(super) const OPN_HALF: usize = OPN_W / 2;
pub(super) const OPN_L1: usize = 16;
pub(super) const OPN_M: usize = OPN_L1 - 1;
pub(super) const OPN_L2: usize = 32;
pub(super) const OPN_L2IN_PAD: usize = 32;
pub(super) const OPN_KB: usize = 16;
pub(super) const OPN_ROWS: usize = OPN_KB * PIECE_INPUTS;

const VERSION_FC1P: u32 = 0x7AF3_2F22;

/// One layer stack of the main network, in the file's row-major order.
pub(super) struct Stack {
    pub(super) b0: [i32; L1],
    /// `[L1][FT]`.
    pub(super) w0: Aligned64<i8>,
    pub(super) b1: [i32; L3],
    /// `[L3][L2_PAD]`.
    pub(super) w1: Aligned64<i8>,
    pub(super) b2: i32,
    pub(super) w2: [i8; L3],
    /// `w0` as `i16`, interleaved for the AVX2 kernel: `[FT / 2][L1][2]`.
    pub(super) w0_pairs: Aligned64<i16>,
    /// `w1` as `i16`, interleaved: `[L2_PAD / 2][L3][2]`.
    pub(super) w1_pairs: Aligned64<i16>,
}

/// One head of the opening network.
pub(super) struct OpnHead {
    pub(super) b0: [i32; OPN_L1],
    /// `[OPN_L1][OPN_W]`.
    pub(super) w0: Aligned64<i8>,
    pub(super) b1: [i32; OPN_L2],
    /// `[OPN_L2][OPN_L2IN_PAD]`.
    pub(super) w1: Aligned64<i8>,
    pub(super) b2: i32,
    pub(super) w2: [i8; OPN_L2],
    pub(super) w0_pairs: Aligned64<i16>,
    pub(super) w1_pairs: Aligned64<i16>,
}

/// Where the four large tables sit in the arena: the main transformer, PSQT, the
/// threat rows and the opening transformer.
pub(super) type TableSections = (Section<i16>, Section<i32>, Section<i8>, Section<i16>);

pub(super) struct Tables {
    arena: LargePageArena,
    ft_w: Section<i16>,
    psqt_w: Section<i32>,
    threat_w: Section<i8>,
    opn_w: Section<i16>,
    pub(super) ft_w_view: ArenaSlice<i16>,
    pub(super) psqt_w_view: ArenaSlice<i32>,
    pub(super) threat_w_view: ArenaSlice<i8>,
    pub(super) opn_w_view: ArenaSlice<i16>,
}

impl Tables {
    pub(super) fn layout(groups: usize) -> (ArenaLayout, TableSections) {
        let mut layout = ArenaLayout::new();
        let ft_w = layout.reserve::<i16>(HALFKA_ROWS * FT);
        let psqt_w = layout.reserve::<i32>(HALFKA_ROWS * BUCKETS);
        let threat_w = layout.reserve::<i8>(groups * THREAT_DIM * THREAT_OUT);
        let opn_w = layout.reserve::<i16>(OPN_ROWS * OPN_W);
        (layout, (ft_w, psqt_w, threat_w, opn_w))
    }

    pub(super) fn from_arena(
        arena: LargePageArena,
        ft_w: Section<i16>,
        psqt_w: Section<i32>,
        threat_w: Section<i8>,
        opn_w: Section<i16>,
    ) -> Self {
        Tables {
            ft_w_view: arena.view(ft_w),
            psqt_w_view: arena.view(psqt_w),
            threat_w_view: arena.view(threat_w),
            opn_w_view: arena.view(opn_w),
            arena,
            ft_w,
            psqt_w,
            threat_w,
            opn_w,
        }
    }

    pub(super) fn replicate(&self) -> Self {
        Self::from_arena(
            self.arena.clone_backing(),
            self.ft_w,
            self.psqt_w,
            self.threat_w,
            self.opn_w,
        )
    }
}

pub(super) struct Loaded {
    pub(super) tables: Tables,
    pub(super) ft_b: Aligned64<i16>,
    pub(super) psqt_b: [i32; BUCKETS],
    pub(super) bucket_group: [u8; BUCKETS],
    pub(super) stacks: Vec<Stack>,
    pub(super) opn_b: Aligned64<i16>,
    pub(super) opn_heads: Vec<OpnHead>,
    pub(super) arch: String,
    pub(super) opn_arch: String,
}

fn malformed(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>, NnueError> {
    std::fs::read(path).map_err(|source| NnueError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Interleave a row-major `[out][inp]` `i8` matrix as `[inp / 2][out][2]` `i16`.
pub(super) fn pairs(w: &[i8], out: usize, inp: usize) -> Aligned64<i16> {
    let mut v = Aligned64::<i16>::zeroed(out * inp);
    for o in 0..out {
        for i in 0..inp {
            v[(i / 2) * out * 2 + o * 2 + (i % 2)] = i16::from(w[o * inp + i]);
        }
    }
    v
}

/// The second layer's weights as `[PAD / 2][out][2]` `i16`, for the SIMD tail
/// (`forward::tail`), from the row-major `[out][PAD]` `i8` matrix `w` whose input
/// columns are the 15 squares, the 15 linear parts and zeros. The tail's input is
/// two vectors of 16 lanes, `[squares, 0]` and `[linear, 0]`, so column `c` of this
/// table is: the square of row `lane(c)` for `c < 16`, the linear part of row
/// `lane(c - 16)` for `c >= 16`, and zero for the skip row `15`. `lane` is the
/// identity, except that AVX2's `packs` leaves the second and third group of four
/// lanes swapped.
pub(super) fn pairs_l2(w: &[i8], out: usize, inp: usize) -> Aligned64<i16> {
    const M: usize = 15;
    assert!(inp == 32);
    let lane = |k: usize| {
        if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) && (4..12).contains(&k) {
            if k < 8 { k + 4 } else { k - 4 }
        } else {
            k
        }
    };
    let mut cols = vec![0i8; out * inp];
    for o in 0..out {
        for c in 0..inp {
            let e = lane(c % 16);
            if e < M {
                cols[o * inp + c] = w[o * inp + if c < 16 { e } else { M + e }];
            }
        }
    }
    pairs(&cols, out, inp)
}

/// Check that the architecture string names `marker`, and remove it.
fn take_marker(
    arch: &mut String,
    marker: &str,
    replacement: &str,
    what: &str,
) -> Result<(), NnueError> {
    let Some(p) = arch.find(marker) else {
        return Err(malformed(format!(
            "{what}: the architecture lacks `{marker}`: {arch}"
        )));
    };
    arch.replace_range(p..p + marker.len(), replacement);
    Ok(())
}

/// The `AffineTransform[a<-b]` dimensions in order of appearance.
fn affines(arch: &str) -> Vec<(usize, usize)> {
    let key = "AffineTransform[";
    let mut out = Vec::new();
    let mut p = 0;
    while let Some(q) = arch[p..].find(key) {
        let s = p + q + key.len();
        let rest = &arch[s..];
        let Some(lt) = rest.find("<-") else { break };
        let Some(rb) = rest[lt + 2..].find(']') else {
            break;
        };
        let a = rest[..lt].parse().unwrap_or(0);
        let b = rest[lt + 2..lt + 2 + rb].parse().unwrap_or(0);
        out.push((a, b));
        p = s + lt + 2 + rb;
    }
    out
}

fn read_header(r: &mut Reader<'_>, what: &str) -> Result<String, NnueError> {
    let version = r.u32()?;
    let _hash = r.u32()?;
    let len = r.u32()? as usize;
    if len == 0 || len > 4096 {
        return Err(malformed(format!("{what}: architecture length {len}")));
    }
    let arch = String::from_utf8_lossy(r.bytes(len)?).into_owned();
    if version != VERSION_FC1P {
        return Err(malformed(format!(
            "{what}: version {version:#x}; this build reads 0x7af32f22 (FC1PREC)"
        )));
    }
    let _ft_hash = r.u32()?;
    Ok(arch)
}

pub(super) fn load(nn: &Path, opn: &Path) -> Result<Loaded, NnueError> {
    let data = read_file(nn)?;
    let mut r = Reader::new(&data);
    let arch_raw = read_header(&mut r, "nn.bin")?;
    let mut arch = arch_raw.clone();
    take_marker(&mut arch, "->I32K8:", "->", "nn.bin")?;
    take_marker(
        &mut arch,
        "AffineTransformL1Q128[",
        "AffineTransform[",
        "nn.bin",
    )?;
    take_marker(
        &mut arch,
        "AffineTransformF1P128[",
        "AffineTransform[",
        "nn.bin",
    )?;
    if !arch.contains("Features=HalfKA_hm(Friend)[73305->1024x2]")
        || !arch.contains("PSQT=8,")
        || !arch.contains("Threat=216720,")
        || arch.contains("ThreatProfile=")
        || affines(&arch) != vec![(1, L3), (L3, 2 * MAIN), (L1, 2 * FT)]
    {
        return Err(malformed(format!(
            "nn.bin is not HalfKA_hm 1024x2-15-64 with PSQT=8 and the full threat profile: {arch_raw}"
        )));
    }
    for bad in [
        "DUAL=",
        "AUX",
        "MOB=",
        "LSMODE=",
        "HandCountDense",
        "ThreatL1=",
        "ThreatL2=",
        "ThreatGate=",
        "ThreatProj=",
        "ThreatI16=1",
        "ThreatFactor16=",
        "ThreatDirect=",
    ] {
        if arch.contains(bad) {
            return Err(malformed(format!(
                "nn.bin carries `{bad}`, which this build does not read"
            )));
        }
    }
    // ThreatGroups=G:b0-b1-...-b7,
    let (threat_groups, bucket_group) = {
        let key = "ThreatGroups=";
        let p = arch
            .find(key)
            .ok_or_else(|| malformed("nn.bin: no ThreatGroups= marker"))?
            + key.len();
        let rest = &arch[p..];
        let rest = &rest[..rest.find(',').unwrap_or(rest.len())];
        let (g, list) = rest
            .split_once(':')
            .ok_or_else(|| malformed("nn.bin: ThreatGroups= without a bucket list"))?;
        let g: usize = g
            .parse()
            .map_err(|_| malformed("nn.bin: ThreatGroups= count"))?;
        let parts: Vec<u8> = list
            .split('-')
            .map(|s| s.parse::<u8>())
            .collect::<Result<_, _>>()
            .map_err(|_| malformed(format!("nn.bin: ThreatGroups={rest}")))?;
        if !(2..=BUCKETS).contains(&g)
            || parts.len() != BUCKETS
            || parts.iter().any(|&b| b as usize >= g)
        {
            return Err(malformed(format!("nn.bin: ThreatGroups={rest}")));
        }
        let mut bg = [0u8; BUCKETS];
        bg.copy_from_slice(&parts);
        (g, bg)
    };

    let (layout, (ft_w, psqt_w, threat_w, opn_w)) = Tables::layout(threat_groups);
    let mut arena = LargePageArena::new(&layout);

    // The transformer: either one block holding bias and weights, or two.
    let first = r.leb128_i16_vec("nn.bin ft")?;
    let ft_b = if first.len() == FT {
        r.leb128_i16(arena.slice_mut(ft_w), "nn.bin ft weights")?;
        Aligned64::from_slice(&first)
    } else if first.len() == FT + HALFKA_ROWS * FT {
        arena.slice_mut(ft_w).copy_from_slice(&first[FT..]);
        Aligned64::from_slice(&first[..FT])
    } else {
        return Err(malformed(format!(
            "nn.bin: transformer block of {} values",
            first.len()
        )));
    };
    drop(first);

    let mut psqt_b = [0i32; BUCKETS];
    for b in &mut psqt_b {
        *b = r.i32()?;
    }
    {
        let dst = arena.slice_mut(psqt_w);
        let src = r.bytes(dst.len() * 4)?;
        for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
            *d = i32::from_le_bytes(*c);
        }
    }
    {
        let dst = arena.slice_mut(threat_w);
        r.i8s(dst)?;
    }

    let mut stacks = Vec::with_capacity(BUCKETS);
    for _ in 0..BUCKETS {
        let _hash = r.u32()?;
        let mut b0 = [0i32; L1];
        for b in &mut b0 {
            *b = r.i32()?;
        }
        let mut w0 = Aligned64::<i8>::zeroed(L1 * FT);
        r.i8s(&mut w0)?;
        let mut b1 = [0i32; L3];
        for b in &mut b1 {
            *b = r.i32()?;
        }
        let mut w1 = Aligned64::<i8>::zeroed(L3 * L2_PAD);
        r.i8s(&mut w1)?;
        let b2 = r.i32()?;
        let mut w2 = [0i8; L3];
        r.i8s(&mut w2)?;
        stacks.push(Stack {
            w0_pairs: pairs(&w0, L1, FT),
            w1_pairs: pairs_l2(&w1, L3, L2_PAD),
            b0,
            w0,
            b1,
            w1,
            b2,
            w2,
        });
    }
    if r.remaining() != 0 {
        return Err(malformed(format!(
            "nn.bin: {} bytes after the layer stacks (a section this build does not read)",
            r.remaining()
        )));
    }
    drop(data);

    // The opening network.
    let data = read_file(opn)?;
    let mut r = Reader::new(&data);
    let opn_raw = read_header(&mut r, "opn.bin")?;
    let mut oarch = opn_raw.clone();
    take_marker(&mut oarch, "->I32K8:", "->", "opn.bin")?;
    take_marker(
        &mut oarch,
        "AffineTransformF1P128[",
        "AffineTransform[",
        "opn.bin",
    )?;
    if !oarch.contains("Features=HalfKA_hmK16(Friend)[26064->2048x2]")
        || affines(&oarch) != vec![(1, OPN_L2), (OPN_L2, 2 * OPN_M), (OPN_L1, 2 * OPN_W)]
    {
        return Err(malformed(format!(
            "opn.bin is not HalfKA_hmK16 2048x2-15-32: {opn_raw}"
        )));
    }
    for bad in [
        "PSQT=",
        "Threat",
        "HandCountDense",
        "LSMODE=",
        "AUX",
        "MOB=",
        "L4=",
        "EGTMP",
        "DUAL=",
        "PIN=",
    ] {
        if oarch.contains(bad) {
            return Err(malformed(format!("opn.bin carries `{bad}`")));
        }
    }
    let opn_b = {
        let mut v = Aligned64::<i16>::zeroed(OPN_W);
        r.leb128_i16(&mut v, "opn.bin ft bias")?;
        v
    };
    r.leb128_i16(arena.slice_mut(opn_w), "opn.bin ft weights")?;
    let mut opn_heads = Vec::with_capacity(BUCKETS);
    for _ in 0..BUCKETS {
        let _hash = r.u32()?;
        let mut b0 = [0i32; OPN_L1];
        for b in &mut b0 {
            *b = r.i32()?;
        }
        let mut w0 = Aligned64::<i8>::zeroed(OPN_L1 * OPN_W);
        r.i8s(&mut w0)?;
        let mut b1 = [0i32; OPN_L2];
        for b in &mut b1 {
            *b = r.i32()?;
        }
        let mut w1 = Aligned64::<i8>::zeroed(OPN_L2 * OPN_L2IN_PAD);
        r.i8s(&mut w1)?;
        let b2 = r.i32()?;
        let mut w2 = [0i8; OPN_L2];
        r.i8s(&mut w2)?;
        opn_heads.push(OpnHead {
            w0_pairs: pairs(&w0, OPN_L1, OPN_W),
            w1_pairs: pairs_l2(&w1, OPN_L2, OPN_L2IN_PAD),
            b0,
            w0,
            b1,
            w1,
            b2,
            w2,
        });
    }
    if r.remaining() != 0 {
        return Err(malformed(format!(
            "opn.bin: {} trailing bytes",
            r.remaining()
        )));
    }

    Ok(Loaded {
        tables: Tables::from_arena(arena, ft_w, psqt_w, threat_w, opn_w),
        ft_b,
        psqt_b,
        bucket_group,
        stacks,
        opn_b,
        opn_heads,
        arch: arch_raw,
        opn_arch: opn_raw,
    })
}
