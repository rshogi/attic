//! Feature-transformer accumulator and its output transform, ported from the
//! reference engine. The layer-stack forward pass lives in [`crate::network`],
//! the per-lane kernels in [`crate::simd`].
//!
//! ## Incremental update
//!
//! Each perspective is derived from the pre-move accumulator independently: one
//! whose own king moved is rebuilt from scratch, and every other copies the
//! previous half and applies an add/sub feature delta. The accumulator being a
//! linear sum of `i16` weight columns, `prev - removed + added` equals a
//! from-scratch refresh of the post-move position **exactly**, bit for bit
//! under wrapping arithmetic.
//!
//! ## Layout
//!
//! Index `[Color::Black]` always holds Black's half and `[Color::White]`
//! White's; the side-to-move reordering happens only in the output transform,
//! as it does in the reference.
//!
//! ## The threat shape
//!
//! Under `sfnn_halfkahm2_threat_1024_15_64_8gp` each half also carries the sum of the rows of
//! the position's active threat features ([`crate::threat`]), and the accumulator keeps the
//! list of rows each half was built from. Those rows depend on *every* piece's attacks, so a
//! quiet move can change dozens of them and no per-piece delta says which. The update is
//! therefore: enumerate the child's list from scratch, compare it with the parent's, and
//! apply the difference. The child's list is never made by patching the parent's, because
//! the cap at 128 edges makes a list depend on the order of the whole enumeration. A half
//! whose own king moved is rebuilt, threat rows included, as the HalfKA part always is.
//! The search puts all of that off until a node evaluates; see the `threats` submodule.
//!
//! `threat_force_refresh` turns every update into a rebuild; a search must come out the same
//! either way, which is the end-to-end check of the diff.
//!
//! ## Output transform
//!
//! The transform folds each perspective's [`HIDDEN_SIZE`] values to half as
//! many bytes by pairing lane `j` with lane `j + HIDDEN_SIZE/2`, clamping each
//! to `[0, 254]` — the post-×2-scale analogue of `[0, 127]` — then multiplying
//! and shifting right by 9. The two perspectives are laid out
//! `[stm-half | ~stm-half]`. It is in the `output` submodule.

use attic_state::Color;

use crate::aligned::Aligned64;
use crate::features::FeatureIndex;
#[cfg(feature = "nnue_halfkpe9")]
use crate::features::FeatureSet;
use crate::simd::transformer_kernel;
#[cfg(feature = "sfnn_threat")]
use crate::threat::ThreatList;
use crate::types::{FC_0_INPUT_DIMS, HIDDEN_SIZE};

#[cfg(feature = "nnue_halfkpe9")]
mod halfkpe9;
mod output;
#[cfg(feature = "sfnn_threat")]
mod threats;
#[cfg(not(feature = "nnue_halfkpe9"))]
mod writers;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(attic_neon, feature = "nnue_standard")
))]
pub(crate) use output::SparseInput;

/// Width of the byte buffer the output transform fills: one lane per fc_0
/// input.
pub const FT_OUTPUT_DIMS: usize = FC_0_INPUT_DIMS;

/// Per-perspective feature-transformer accumulator: one `i16` vector of
/// [`HIDDEN_SIZE`] per perspective, each in its own cache-line-aligned buffer.
#[derive(Debug)]
pub struct Accumulator {
    /// Indexed by [`Color::index`]; see the module head on the layout.
    perspectives: [Aligned64<i16>; Color::COUNT],
    /// The threat rows each half's sum was built from, so that the next position's list
    /// can be compared with it. Which position they belong to is in [`Self::held`].
    #[cfg(feature = "sfnn_threat")]
    threats: [ThreatList; Color::COUNT],
    /// What each half's threat part holds; see the `threats` submodule.
    #[cfg(feature = "sfnn_threat")]
    held: [threats::Held; Color::COUNT],
    /// The features each half was built from; see the `halfkpe9` submodule.
    #[cfg(feature = "nnue_halfkpe9")]
    active: [FeatureSet; Color::COUNT],
    /// The square of each half's own king, or `halfkpe9::NO_KING` while the half holds nothing.
    #[cfg(feature = "nnue_halfkpe9")]
    king_sq: [u8; Color::COUNT],
}

impl Accumulator {
    /// Allocates a zeroed accumulator (both perspectives all-zero).
    pub fn new() -> Self {
        Accumulator {
            perspectives: [
                Aligned64::<i16>::zeroed(HIDDEN_SIZE),
                Aligned64::<i16>::zeroed(HIDDEN_SIZE),
            ],
            #[cfg(feature = "sfnn_threat")]
            threats: [ThreatList::EMPTY; Color::COUNT],
            #[cfg(feature = "sfnn_threat")]
            held: [threats::Held::Nothing; Color::COUNT],
            #[cfg(feature = "nnue_halfkpe9")]
            active: [const { FeatureSet::new() }; Color::COUNT],
            #[cfg(feature = "nnue_halfkpe9")]
            king_sq: [halfkpe9::NO_KING; Color::COUNT],
        }
    }

    /// Read-only view of one perspective's accumulator half.
    pub fn perspective(&self, color: Color) -> &[i16] {
        &self.perspectives[color.index()]
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// Whether every update is a rebuild (the `threat_force_refresh` checking build). Under
/// Rijin's shape the threat rows are always summed afresh, so what it rebuilds there is the
/// HalfKA half, which the search otherwise derives move by move.
const FORCE_REFRESH: bool = cfg!(all(
    any(
        feature = "sfnn_threat",
        feature = "sfnn_txd",
        feature = "nnue_halfkpe9"
    ),
    feature = "threat_force_refresh"
));

/// Rebuild one perspective's half: copy the biases, then add each active
/// feature's weight column. `ft_weights` is a row-major `[feature][lane]`
/// block.
pub(crate) fn refresh_perspective(
    out: &mut [i16],
    ft_biases: &[i16],
    ft_weights: &[i16],
    indices: &[FeatureIndex],
) {
    out.copy_from_slice(ft_biases);
    transformer_kernel::add_features(out, ft_weights, indices);
}

#[cfg(test)]
#[allow(unused_imports, dead_code)]
mod tests {
    use super::*;
    use crate::features::active_features;
    use crate::types::{NetHeader, NnueNetwork, NnueNetworkBuilder};
    use attic_state::{Move, PieceKind, Position, format_usi_move, parse_sfen, parse_usi_move};

    pub(super) const STARTPOS: &str =
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";
    #[cfg(feature = "sfnn")]
    pub(super) const HALF: usize = HIDDEN_SIZE / 2;

    // Mirrored from the scalar kernel, so that these tests can transcribe the
    // reference formula independently.
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub(super) const EWM_CLAMP: i32 = 127 * 2;
    #[cfg(all(feature = "sfnn", not(feature = "sfnn_threat")))]
    pub(super) const EWM_SHIFT: i32 = 9;

    #[test]
    fn new_is_zeroed_and_cache_line_aligned() {
        let acc = Accumulator::new();
        for color in [Color::Black, Color::White] {
            let half = acc.perspective(color);
            assert_eq!(half.len(), HIDDEN_SIZE);
            assert!(half.iter().all(|&x| x == 0));
            assert_eq!(
                half.as_ptr() as usize % 64,
                0,
                "{color:?} half is not 64-byte aligned"
            );
        }
    }

    #[test]
    fn refresh_perspective_sums_bias_and_active_columns() {
        // With `biases[i] = i` and `weights[c][i] = c*100 + i`, active indices
        // `{2, 5}` give `out[i] = i + (200 + i) + (500 + i)`.
        const N_FEATURES: usize = 8;
        let biases: Vec<i16> = (0..HIDDEN_SIZE as i16).collect();
        let mut weights = vec![0i16; N_FEATURES * HIDDEN_SIZE];
        for c in 0..N_FEATURES {
            for i in 0..HIDDEN_SIZE {
                weights[c * HIDDEN_SIZE + i] = (c as i16) * 100 + i as i16;
            }
        }

        let mut out = vec![0i16; HIDDEN_SIZE];
        refresh_perspective(&mut out, &biases, &weights, &[2, 5]);

        assert_eq!(out[0], 700);
        assert_eq!(out[1], 703);
        assert_eq!(out[10], 730);
        assert_eq!(out[HIDDEN_SIZE - 1], 700 + 3 * (HIDDEN_SIZE as i16 - 1));
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, 700 + 3 * i as i16, "lane {i}");
        }
    }

    #[test]
    fn refresh_perspective_with_no_active_features_is_the_bias_vector() {
        let biases: Vec<i16> = (0..HIDDEN_SIZE).map(|i| (i as i16) % 17 - 8).collect();
        let weights = vec![123i16; 4 * HIDDEN_SIZE];
        let mut out = vec![0i16; HIDDEN_SIZE];
        refresh_perspective(&mut out, &biases, &weights, &[]);
        assert_eq!(out, biases);
    }

    #[test]
    fn add_features_uses_wrapping_i16_arithmetic() {
        let mut out = vec![i16::MAX; HIDDEN_SIZE];
        let weights = vec![1i16; HIDDEN_SIZE];
        transformer_kernel::add_features(&mut out, &weights, &[0]);
        assert!(out.iter().all(|&x| x == i16::MIN));
    }

    /// A full-size network with patterned biases and a deterministic pattern in
    /// only the columns `pos` references, so that the untouched calloc pages of
    /// the ~215 MiB weight block are never faulted in.
    pub(super) fn synthetic_net_for(pos: &Position) -> NnueNetwork {
        synthetic_net_covering(std::slice::from_ref(pos))
    }

    /// [`synthetic_net_for`] over several positions. An incremental-update test
    /// must pass both the pre- and post-move ones, or the add side of its diff
    /// lands on zero pages and is a trivial no-op. The pattern depends only on
    /// `(idx, lane)`, so overlapping fills are idempotent.
    pub(super) fn synthetic_net_covering(positions: &[Position]) -> NnueNetwork {
        synthetic_net_covering_salted(positions, 0)
    }

    /// [`synthetic_net_covering`] with every bias and weight shifted by `salt`,
    /// so that two nets over the same positions hold different parameters.
    pub(super) fn synthetic_net_covering_salted(positions: &[Position], salt: i16) -> NnueNetwork {
        let header = NetHeader {
            version: 0,
            hash: 0,
            arch_id: "synthetic".to_string(),
        };
        // The FC arrays stay zero; only the FT ones are filled.
        let mut builder = NnueNetworkBuilder::new(header, [0u8; 32]);
        for (i, slot) in builder.ft_biases_mut().iter_mut().enumerate() {
            *slot = ((i as i16) % 17 - 8).wrapping_add(salt);
        }
        {
            let ft_weights = builder.ft_weights_mut();
            for pos in positions {
                for color in [Color::Black, Color::White] {
                    for idx in active_features(pos, color) {
                        let base = idx as usize * HIDDEN_SIZE;
                        for (i, slot) in ft_weights[base..base + HIDDEN_SIZE].iter_mut().enumerate()
                        {
                            *slot = (((idx as i32).wrapping_mul(31).wrapping_add(i as i32 * 7) % 23
                                - 11) as i16)
                                .wrapping_add(salt);
                        }
                    }
                }
            }
        }
        builder.build()
    }

    /// Biases plus every active column, wrapping — sharing no code with
    /// `refresh`.
    pub(super) fn expected_half(net: &NnueNetwork, pos: &Position, color: Color) -> Vec<i16> {
        let mut acc: Vec<i16> = net.ft_biases.to_vec();
        for idx in active_features(pos, color) {
            let base = idx as usize * HIDDEN_SIZE;
            let col = &net.ft_weights[base..base + HIDDEN_SIZE];
            for (a, &w) in acc.iter_mut().zip(col.iter()) {
                *a = a.wrapping_add(w);
            }
        }
        acc
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn refresh_matches_independent_recomputation() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut acc = Accumulator::new();
        acc.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(
                acc.perspective(color),
                expected_half(&net, &pos, color).as_slice(),
                "{color:?} perspective mismatch",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn refresh_is_deterministic() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut a = Accumulator::new();
        let mut b = Accumulator::new();
        a.refresh(&net, &pos);
        b.refresh(&net, &pos);
        for color in [Color::Black, Color::White] {
            assert_eq!(a.perspective(color), b.perspective(color));
        }
    }

    /// Apply `mv` incrementally and assert both halves are bit-identical to a
    /// from-scratch refresh of the post-move position, and that `pos` is
    /// unchanged by the call.
    pub(super) fn assert_incremental_matches_refresh(sfen: &str, usi: &str) {
        let mut pos = parse_sfen(sfen).unwrap();
        let mv: Move = parse_usi_move(usi, &pos).unwrap();

        let mut after_pos = pos.clone();
        after_pos.do_move(mv);
        let net = synthetic_net_covering(&[pos.clone(), after_pos]);

        let mut prev = Accumulator::new();
        prev.refresh(&net, &pos);

        let pos_snapshot = pos.clone();
        let next = prev.update_after_move(&net, &mut pos, mv);
        assert_eq!(pos, pos_snapshot, "update_after_move mutated the position");

        let undo = pos.do_move(mv);
        let mut expected = Accumulator::new();
        expected.refresh(&net, &pos);
        pos.undo_move(mv, undo);

        for color in [Color::Black, Color::White] {
            assert_eq!(
                next.perspective(color),
                expected.perspective(color),
                "{color:?}: incremental update != refresh for `{usi}` from `{sfen}`",
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_quiet_move_matches_refresh() {
        assert_incremental_matches_refresh(STARTPOS, "7g7f");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_capture_matches_refresh() {
        assert_incremental_matches_refresh("4k4/1p7/9/9/9/9/9/1R7/4K4 b - 1", "8h8b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_drop_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b P 1", "P*5e");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_promotion_matches_refresh() {
        assert_incremental_matches_refresh("4k4/9/9/1P7/9/9/9/9/4K4 b - 1", "8d8c+");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_black_king_move_matches_refresh() {
        // Black's own king moves, so Black refreshes and White stays
        // incremental.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 b - 1", "5i5h");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_white_king_move_matches_refresh() {
        // The mirror, with White to move.
        assert_incremental_matches_refresh("4k4/9/9/9/9/9/9/9/4K4 w - 1", "5a5b");
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn update_after_move_sequence_stays_bit_exact() {
        const LINE: [&str; 5] = ["7g7f", "3c3d", "8h2b+", "3a2b", "5i5h"];

        // A first pass collects every position the line visits, so that the
        // synthetic net covers all the feature columns the deltas touch.
        let mut walk = parse_sfen(STARTPOS).unwrap();
        let mut visited = vec![walk.clone()];
        for usi in LINE {
            let mv = parse_usi_move(usi, &walk).unwrap();
            walk.do_move(mv);
            visited.push(walk.clone());
        }
        let net = synthetic_net_covering(&visited);

        let mut pos = parse_sfen(STARTPOS).unwrap();
        let mut base = Accumulator::new();
        base.refresh(&net, &pos);

        let mut stack: Vec<Accumulator> = vec![base];
        for usi in LINE {
            let mv = parse_usi_move(usi, &pos).unwrap();
            let next = stack.last().unwrap().update_after_move(&net, &mut pos, mv);
            stack.push(next);
            pos.do_move(mv);

            let mut expected = Accumulator::new();
            expected.refresh(&net, &pos);
            for color in [Color::Black, Color::White] {
                assert_eq!(
                    stack.last().unwrap().perspective(color),
                    expected.perspective(color),
                    "{color:?}: drift after `{usi}`",
                );
            }
        }
    }

    // Bit-identity against a from-scratch rebuild in every cache state: cold
    // entry, warm entry on the same position, warm entry carried over from a
    // *different* position sharing the king square, and across a network change.

    use crate::finny::FinnyCache;

    /// Rebuild `color`'s half through `cache`, assert it equals the independent
    /// recomputation, then re-check the cache's own invariant.
    pub(super) fn assert_cached_refresh_matches(
        cache: &mut FinnyCache,
        net: &NnueNetwork,
        pos: &Position,
        color: Color,
        what: &str,
    ) {
        let mut dst = vec![0i16; HIDDEN_SIZE];
        cache.refresh_into(net, pos, color, &mut dst);
        assert_eq!(
            dst,
            expected_half(net, pos, color),
            "{color:?}: cached rebuild != from-scratch refresh ({what})",
        );
        cache.assert_invariant(net);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    pub(super) fn cached_refresh_matches_a_cold_entry_then_a_warm_one() {
        let pos = parse_sfen(STARTPOS).unwrap();
        let net = synthetic_net_for(&pos);
        let mut cache = FinnyCache::new();

        for color in [Color::Black, Color::White] {
            let king = pos.king_square(color).unwrap();
            assert!(!cache.is_warm(color, king), "entry warm before any rebuild");
            assert_cached_refresh_matches(&mut cache, &net, &pos, color, "cold entry");
            assert!(cache.is_warm(color, king), "entry not warmed by a rebuild");
            // On a second pass the diff is empty, and the cached half must still
            // be exactly right.
            assert_cached_refresh_matches(
                &mut cache,
                &net,
                &pos,
                color,
                "warm entry, same position",
            );
        }
    }
}

#[cfg(test)]
#[path = "transformer_derive_tests.rs"]
mod transformer_derive_tests;

#[cfg(test)]
#[path = "transformer_cache_tests.rs"]
mod transformer_cache_tests;
