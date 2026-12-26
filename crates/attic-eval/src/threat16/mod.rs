//! HalfKaHmMerged + Full Threat + DenseConcat 1024x16x64 (11-bucket) evaluation
//! (`sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3`).
//!
//! Reads `EvalDir/nn.bin` (version `0x7AF32F21`, `FtHash = 0xDF9314E1`,
//! `FcHash = 0x27703F1D`, 102,504 piece + entering-king state rows, 216,720 `i8`
//! threat rows, 11 dense heads `1024 -> 16 -> 64 -> 1`) and `EvalDir/progress.bin`
//! (125,388 little-endian `f64` coefficients).

mod api;
mod finny;
mod incremental;
mod loader;
mod model;
mod pieces;
mod progress;
mod simd;
mod snapshot;
mod threat;
mod threat_delta;

use std::path::Path;

use attic_state::Position;

pub use api::{Accumulator, FinnyCache, MoveDelta, PerspectiveDelta};
pub use model::PIECE_ROWS;

use crate::types::NnueError;

/// Maximum evaluation magnitude (`VALUE_MAX_EVAL = VALUE_MATE - MAX_PLY - 1 = 31_753`).
pub const SCORE_LIMIT: i32 = 31_753;

/// A loaded HalfKaHmMerged + Full Threat DenseConcat 1024x16x64 network.
#[derive(Clone)]
pub struct Threat16Network {
    model: model::Model,
}

impl std::fmt::Debug for Threat16Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Threat16Network")
            .field("model_id", &self.model.id)
            .field("wide_rows", &self.model.wide_count)
            .finish_non_exhaustive()
    }
}

impl Threat16Network {
    /// Returns a deep copy with freshly allocated large-page storage (for NUMA replicas).
    pub fn replicate(&self) -> Self {
        self.clone()
    }

    /// Loads directly from in-memory `nn.bin` and `progress.bin` buffers (for tests).
    pub fn from_slices(nn_bytes: &[u8], progress_bytes: &[u8]) -> Result<Self, NnueError> {
        let model = model::Model::load_from_slices(nn_bytes, progress_bytes)?;
        let _ = threat::tables();
        Ok(Self { model })
    }
}

/// Loads `nn_bin` (`EvalDir/nn.bin`) and the `progress.bin` beside it.
pub fn load_network(nn_bin: &Path) -> Result<Threat16Network, NnueError> {
    let dir = nn_bin.parent().unwrap_or(Path::new("."));
    let progress_bin = dir.join("progress.bin");
    let model = model::Model::load(nn_bin, &progress_bin)?;
    let _ = threat::tables();
    Ok(Threat16Network { model })
}

/// [`load_network`], returning an empty warnings list on success.
pub fn load_network_with_warnings(
    path: &Path,
) -> Result<(Threat16Network, Vec<String>), NnueError> {
    Ok((load_network(path)?, Vec::new()))
}

/// Full scratch static evaluation of `pos` from the side to move's perspective.
pub fn evaluate(net: &Threat16Network, pos: &Position) -> i32 {
    incremental::evaluate_position(&net.model, pos)
}

/// Pure scalar reference evaluation (for SIMD parity verification).
pub fn evaluate_scalar(net: &Threat16Network, pos: &Position) -> i32 {
    incremental::evaluate_position_scalar(&net.model, pos)
}

/// Evaluates `pos` through a materialized [`Accumulator`].
#[inline]
pub fn evaluate_with(net: &Threat16Network, acc: &Accumulator, pos: &Position) -> i32 {
    acc.state().evaluate(&net.model, pos)
}

/// Returns the active bucket (`0..=10`) for `pos`, or `None` if a king is missing.
pub fn layer_stack_index(net: &Threat16Network, pos: &Position) -> Option<usize> {
    incremental::bucket_of(&net.model, pos)
}
