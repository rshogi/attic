//! Threat32 evaluation (`sfnn_halfkahm2_threat_1024_32_32_progress8`).
//!
//! `EvalDir/nn.bin` is read in one of two formats, told apart by its first bytes:
//!
//! * the standard YaneuraOu NNUE layout (version `0x7AF32F16`, the file hash, the
//!   architecture string, the transformer, eight dense stacks); see [`nnue`]. This is
//!   the primary format, in two layouts told apart by the file's length. Either the
//!   file ends after the eighth stack and the four feature tables are raw sidecars
//!   beside it (`progress.bin`, `aux-bases.bin`, `aux-relations.bin`,
//!   `piece-attack-map.bin`), or it is a single file: the architecture string ends
//!   `;Tables=1`, and the four tables follow the eighth stack in that order, then the
//!   SHA-256 of the four together. A single file never reads the sidecars;
//! * the legacy NAGISA-NNBIN v1 container the reference engine reads (a manifest and
//!   nine sections with SHA-256 digests; see [`loader`]), read at most one byte past the
//!   largest such container and validated in full.
//!
//! Only when `symlink_metadata(nn.bin)` reports `NotFound` are the reference's eight
//! split files read from the same directory instead (`ft-bias-int16.bin`,
//! `ft-halfka-hm2-int16.bin`, `aux-ft-int8.bin`, `networks-by-bucket.bin`,
//! `king-piece-float32.bin`, `aux-bases.bin`, `aux-relations.bin`,
//! `piece-attack-map.bin`; no digests, as in the reference). Each must have its exact
//! size and is read at most one byte past it, a wrong one failing the load before the
//! next is opened. An `nn.bin` that exists but cannot be read or does not validate
//! fails the load and never falls back, and so does any other error from the status
//! check.
//!
//! The network, per perspective: a `HalfKA_hm2` transformer of 1024 `i16` columns
//! (73,305 rows, the king mirrored onto files 1 to 5), plus one `i8` auxiliary row for
//! every attack of a non-king piece on another non-king piece (216,720 rows, numbered
//! through `aux-bases.bin` and `aux-relations.bin`). The two halves of each
//! perspective are clipped to `[0, 127]` and multiplied (`>> 7`), side to move first,
//! into 1024 bytes. A progress sum over the king-piece table picks one of eight dense
//! networks (`1024 -> 32`, squared and linear activations, `64 -> 32`, the same again,
//! `128 -> 1` with a shortcut from the first layer), and the result is divided by 28.
//!
//! The reference rebuilds everything at every evaluation; so does [`evaluate`], which
//! stays the oracle. The search instead carries an [`Accumulator`] derived from an
//! ancestor's when its node evaluates, by the rows the squares that changed between the
//! two positions bring in and take out (see [`incremental`] and [`dirty`]), with the
//! `f32` progress sum recomputed in the reference's order. [`evaluate_with`] reads it.

mod api;
mod dirty;
mod eval;
mod finny;
mod incremental;
#[cfg(test)]
mod incremental_tests;
mod loader;
mod model;
mod nnue;
#[cfg(test)]
mod nnue_single_tests;
#[cfg(test)]
mod nnue_tests;
mod simd;
mod snapshot;
#[cfg(test)]
mod tests;

use std::path::Path;

use attic_state::Position;

pub use api::{Accumulator, FinnyCache, MoveDelta, PerspectiveDelta};

use crate::types::NnueError;

/// The fixed scale the reference divides by (`neural_score`'s `/ 28`). The `FV_SCALE`
/// option does not reach it, in the reference or here.
pub const OUTPUT_SCALE: i32 = 28;

/// How errors and warnings name the network.
const NAME: &str = "SFNN_HALFKA_HM2_THREAT_1024_32_32_PROGRESS8";

/// A loaded Threat32 model.
#[derive(Clone)]
pub struct Threat32Network {
    model: model::Model,
    packed: bool,
}

impl std::fmt::Debug for Threat32Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Threat32Network")
            .field("packed", &self.packed)
            .finish_non_exhaustive()
    }
}

impl Threat32Network {
    /// A deep copy with freshly allocated storage.
    pub fn replicate(&self) -> Self {
        self.clone()
    }

    /// Whether the weights came from `nn.bin`, in either layout (rather than the split
    /// files).
    pub fn from_nn_bin(&self) -> bool {
        self.packed
    }

    /// Builds the model from an in-memory legacy NAGISA-NNBIN v1 image.
    pub fn from_nn_bin_bytes(bytes: &[u8]) -> Result<Self, NnueError> {
        Ok(Threat32Network {
            model: model::Model::from_nn_bin(bytes)?,
            packed: true,
        })
    }
}

/// Loads `nn_bin` (the driver passes `EvalDir/nn.bin`) in either layout; see the module
/// documentation for the formats and the split fallback.
pub fn load_network(nn_bin: &Path) -> Result<Threat32Network, NnueError> {
    let io = |source| NnueError::Io {
        path: nn_bin.display().to_string(),
        source,
    };
    let dir = nn_bin.parent().unwrap_or(Path::new("."));
    match std::fs::symlink_metadata(nn_bin) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Threat32Network {
                model: model::Model::from_split(dir)?,
                packed: false,
            });
        }
        Err(e) => return Err(io(e)),
        Ok(_) => {}
    }
    let len = std::fs::metadata(nn_bin).map_err(io)?.len();
    let head = model::read_bounded(nn_bin, 15)?;
    if head.starts_with(b"NAGISA-NNBIN") {
        let limit = model::max_nn_bin_size();
        let bytes = model::read_bounded(nn_bin, limit)?;
        if bytes.len() as u64 > limit {
            return Err(NnueError::InvalidFormat {
                reason: format!("nn.bin is larger than a NAGISA-NNBIN container can be ({limit})"),
            });
        }
        return Threat32Network::from_nn_bin_bytes(&bytes);
    }
    Ok(Threat32Network {
        model: nnue::load(nn_bin, dir, len)?,
        packed: true,
    })
}

/// [`load_network`], with the warnings the driver prints before `readyok`: one when the
/// split files were read because `nn.bin` is absent.
pub fn load_network_with_warnings(
    path: &Path,
) -> Result<(Threat32Network, Vec<String>), NnueError> {
    let net = load_network(path)?;
    let warnings = if net.packed {
        Vec::new()
    } else {
        vec![format!(
            "Threat32: {} not found; read the split files beside it",
            path.display()
        )]
    };
    Ok((net, warnings))
}

/// The static evaluation of `pos` from the side to move's point of view.
///
/// Zero where the reference returns `VALUE_ZERO`: a king missing, more than 38 non-king
/// pieces, or an auxiliary row out of range.
pub fn evaluate(net: &Threat32Network, pos: &Position) -> i32 {
    eval::evaluate_position(&net.model, pos)
}

/// [`evaluate`] through `acc`, the accumulator of `pos` (or of `pos` with the turn
/// passed: the side to move is read from `pos`). An accumulator never filled falls back
/// to [`evaluate`].
#[inline]
pub fn evaluate_with(net: &Threat32Network, acc: &Accumulator, pos: &Position) -> i32 {
    acc.state().evaluate(&net.model, pos)
}

/// The progress bucket (= dense network) the evaluation of `pos` uses, or `None` where
/// the evaluation is the reference's early zero.
pub fn layer_stack_index(net: &Threat32Network, pos: &Position) -> Option<usize> {
    eval::evaluate_parts(&net.model, pos).map(|(bucket, _)| bucket)
}
