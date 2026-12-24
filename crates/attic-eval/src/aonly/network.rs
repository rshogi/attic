//! The loaded network, the sums over a position's atoms and the integer forward pass.

use attic_state::{Color, Position};

use super::package::{ParsedPackage, parse_package_bytes};
use super::schema::{BaseFeatureDelta, SemanticAtom, base_index, position_atoms, progress_index};
use super::simd::{self, PooledInput};
use super::{
    BUCKETS, Column, CompactColumn, FC1_INPUTS, FC2_INPUTS, HIDDEN, KING_NONE, OUTPUT_SCALE,
    SCORE_LIMIT,
};
use crate::{Aligned64, NnueError};

/// Both perspectives, Black first, as every pair in this module is ordered.
pub(super) const PERSPECTIVES: [Color; Color::COUNT] = [Color::Black, Color::White];

/// The progress sum at which each stack after the first begins.
pub(super) const PROGRESS_THRESHOLDS: [i64; BUCKETS - 1] =
    [-127_527, -71_998, -33_477, 0, 33_478, 71_999, 127_528];

/// The dense stack for a progress sum.
#[inline]
pub(super) fn bucket(progress: i64) -> usize {
    PROGRESS_THRESHOLDS
        .iter()
        .map(|&start| usize::from(progress >= start))
        .sum()
}

/// The squares of both kings, [`KING_NONE`] for a side without one.
#[inline]
pub(super) fn kings_of(pos: &Position) -> [u8; Color::COUNT] {
    PERSPECTIVES.map(|side| pos.king_square(side).map_or(KING_NONE, |sq| sq.index()))
}

/// One dense stack. The matrices are chunk-major, `[input / 4][output][input % 4]`.
#[derive(Debug)]
pub(super) struct LayerStack {
    pub(super) fc0: Aligned64<i8>,
    pub(super) fc0_bias: [i32; HIDDEN],
    pub(super) fc1: Aligned64<i8>,
    pub(super) fc1_bias: [i32; HIDDEN],
    pub(super) fc2: [i8; FC2_INPUTS],
    pub(super) fc2_bias: i32,
}

impl Clone for LayerStack {
    fn clone(&self) -> Self {
        Self {
            fc0: Aligned64::from_slice(&self.fc0),
            fc1: Aligned64::from_slice(&self.fc1),
            ..*self
        }
    }
}

/// A loaded A-only network.
#[derive(Clone)]
pub struct AOnlyNetwork {
    digest: [u8; 32],
    ft_weights: Vec<CompactColumn>,
    ft_bias: Column,
    psqt_weights: Vec<[i32; BUCKETS]>,
    progress_weights: Vec<i32>,
    pub(super) stacks: Vec<LayerStack>,
}

impl std::fmt::Debug for AOnlyNetwork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AOnlyNetwork")
            .field("digest", &self.digest)
            .finish_non_exhaustive()
    }
}

/// The forward pass over the kernels of `$kernels`, side to move first in every pair.
/// `progress` is the sum of both perspectives.
macro_rules! forward {
    ($name:ident, $kernels:path) => {
        pub(super) fn $name(
            &self,
            ft: [&Column; 2],
            psqt: [&[i32; BUCKETS]; 2],
            progress: i64,
        ) -> i32 {
            use $kernels as kernels;

            let bucket = bucket(progress);
            let stack = &self.stacks[bucket];
            let mut pooled = PooledInput::default();
            kernels::pool_nnz(ft, &mut pooled);
            let mut z0 = [0; HIDDEN];
            kernels::dense_sparse(
                &stack.fc0,
                &stack.fc0_bias,
                &pooled.bytes,
                pooled.nnz(),
                &mut z0,
            );
            let mut activations = [0; FC2_INPUTS];
            let (first, second) = activations.split_at_mut(FC1_INPUTS);
            let first: &mut [u8; FC1_INPUTS] = first.try_into().expect("FC1_INPUTS bytes");
            let second: &mut [u8; FC1_INPUTS] = second.try_into().expect("FC1_INPUTS bytes");
            kernels::activate::<7>(&z0, first);
            let mut z1 = [0; HIDDEN];
            kernels::dense_all::<FC1_INPUTS>(&stack.fc1, &stack.fc1_bias, first, &mut z1);
            kernels::activate::<6>(&z1, second);
            let fc2 = stack.fc2_bias + kernels::dot128(&stack.fc2, &activations);
            score([fc2, z0[30], z0[31]], [psqt[0][bucket], psqt[1][bucket]])
        }
    };
}

/// The score of the last layer's sum with the two shortcut outputs of the first layer, and
/// of both perspectives' PSQT. Every division truncates toward zero.
#[inline]
fn score([fc2, plus, minus]: [i32; 3], psqt: [i32; 2]) -> i32 {
    let unscaled = i64::from(fc2) + i64::from(plus) - i64::from(minus);
    let positional = unscaled * (600 * i64::from(OUTPUT_SCALE)) / 16_384;
    let linear = (i64::from(psqt[0]) - i64::from(psqt[1])) / 2;
    ((positional + linear) / i64::from(OUTPUT_SCALE))
        .clamp(-i64::from(SCORE_LIMIT), i64::from(SCORE_LIMIT)) as i32
}

impl AOnlyNetwork {
    /// Checks and decodes a whole package image.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NnueError> {
        parse_package_bytes(bytes).map(Self::from_package)
    }

    pub(super) fn from_package(package: ParsedPackage) -> Self {
        let stacks = (0..BUCKETS)
            .map(|b| LayerStack {
                fc0: Aligned64::from_slice(&package.fc0[b]),
                fc0_bias: package.fc0_bias[b],
                fc1: Aligned64::from_slice(&package.fc1[b]),
                fc1_bias: package.fc1_bias[b],
                fc2: package.fc2[b],
                fc2_bias: package.fc2_bias[b],
            })
            .collect();
        Self {
            digest: package.digest,
            ft_weights: package.ft_base_weight,
            ft_bias: package.ft_bias,
            psqt_weights: package.psqt_weight,
            progress_weights: package.progress_weights,
            stacks,
        }
    }

    /// A deep copy with freshly allocated storage.
    pub fn replicate(&self) -> Self {
        self.clone()
    }

    /// SHA-256 of the package.
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The kernels this build evaluates with, for benchmarks and logs.
    #[doc(hidden)]
    pub fn backend_name(&self) -> &'static str {
        simd::backend_name()
    }

    /// [`super::evaluate`] on the scalar kernels: the reference the other backends are
    /// tested against, and the baseline of the benchmark.
    #[doc(hidden)]
    pub fn evaluate_scalar_for_bench(&self, pos: &Position) -> i32 {
        let Ok(atoms) = position_atoms(pos) else {
            return 0;
        };
        let mut ft = [Column::ZERO; 2];
        let mut psqt = [[0; BUCKETS]; 2];
        let mut progress = 0;
        let kings = kings_of(pos);
        for (p, side) in PERSPECTIVES.into_iter().enumerate() {
            let (rows, count) = self.rows(&atoms, side);
            simd::scalar::update(&mut ft[p], &self.ft_bias, &[], &rows[..count]);
            psqt[p] = self.psqt_sum(&atoms, side);
            progress += self.progress_sum(&atoms, side, kings[p]);
        }
        let us = pos.side_to_move().index();
        self.forward_scalar([&ft[us], &ft[1 - us]], [&psqt[us], &psqt[1 - us]], progress)
    }

    forward!(forward, super::simd);
    forward!(forward_scalar, super::simd::scalar);

    /// The transformer rows of `atoms`, and how many there are.
    fn rows(
        &self,
        atoms: &[SemanticAtom],
        side: Color,
    ) -> ([&CompactColumn; super::BASE_MAX_ACTIVE], usize) {
        let mut rows = [&self.ft_weights[0]; super::BASE_MAX_ACTIVE];
        for (row, &atom) in rows.iter_mut().zip(atoms) {
            *row = &self.ft_weights[base_index(atom, side)];
        }
        (rows, atoms.len())
    }

    fn psqt_sum(&self, atoms: &[SemanticAtom], side: Color) -> [i32; BUCKETS] {
        let mut sums = [0_i32; BUCKETS];
        for &atom in atoms {
            let row = &self.psqt_weights[base_index(atom, side)];
            for (sum, &weight) in sums.iter_mut().zip(row) {
                *sum = sum.wrapping_add(weight);
            }
        }
        sums
    }

    /// `side`'s transformer and PSQT sums over `atoms`, from the biases.
    pub(super) fn refresh_side(
        &self,
        atoms: &[SemanticAtom],
        side: Color,
        ft: &mut Column,
        psqt: &mut [i32; BUCKETS],
    ) {
        let (rows, count) = self.rows(atoms, side);
        simd::update(ft, &self.ft_bias, &[], &rows[..count]);
        *psqt = self.psqt_sum(atoms, side);
    }

    /// `side`'s sums after the move `delta`, from those before it. The loader has shown
    /// that no legal position overflows a sum, so the wrapping arithmetic is exact.
    #[inline]
    pub(super) fn apply_delta(
        &self,
        delta: &BaseFeatureDelta,
        side: Color,
        (src_ft, src_psqt): (&Column, &[i32; BUCKETS]),
        (ft, psqt): (&mut Column, &mut [i32; BUCKETS]),
    ) {
        let transitions = delta.transitions();
        let mut removed = [&self.ft_weights[0]; 2];
        let mut added = [&self.ft_weights[0]; 2];
        *psqt = *src_psqt;
        for (i, &[old, new]) in transitions.iter().enumerate() {
            let (old, new) = (base_index(old, side), base_index(new, side));
            removed[i] = &self.ft_weights[old];
            added[i] = &self.ft_weights[new];
            let rows = self.psqt_weights[old].iter().zip(&self.psqt_weights[new]);
            for (sum, (&old, &new)) in psqt.iter_mut().zip(rows) {
                *sum = sum.wrapping_sub(old).wrapping_add(new);
            }
        }
        let count = transitions.len();
        if count == 0 {
            *ft = *src_ft;
        } else {
            simd::update(ft, src_ft, &removed[..count], &added[..count]);
        }
    }

    #[inline]
    fn progress_weight(&self, atom: SemanticAtom, side: Color, king: u8) -> i64 {
        progress_index(atom, side, king).map_or(0, |row| i64::from(self.progress_weights[row]))
    }

    /// `side`'s progress sum over `atoms`, with its king on `king`.
    pub(super) fn progress_sum(&self, atoms: &[SemanticAtom], side: Color, king: u8) -> i64 {
        atoms
            .iter()
            .map(|&atom| self.progress_weight(atom, side, king))
            .sum()
    }

    /// What the move `delta` adds to `side`'s progress sum when it leaves its king on `king`.
    #[inline]
    pub(super) fn progress_step(&self, delta: &BaseFeatureDelta, side: Color, king: u8) -> i64 {
        delta
            .transitions()
            .iter()
            .map(|&[old, new]| {
                self.progress_weight(new, side, king) - self.progress_weight(old, side, king)
            })
            .sum()
    }

    /// The progress sum of `pos`, `None` for a position no game reaches.
    pub(super) fn progress_of(&self, pos: &Position) -> Option<i64> {
        let atoms = position_atoms(pos).ok()?;
        let kings = kings_of(pos);
        let sides = PERSPECTIVES.into_iter().zip(kings);
        Some(
            sides
                .map(|(side, king)| self.progress_sum(&atoms, side, king))
                .sum(),
        )
    }
}
