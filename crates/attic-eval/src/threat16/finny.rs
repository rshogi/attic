//! Nearest-ancestor caches for incremental evaluation:
//! - 16-set x 16-way king-pair `Directory` + saved full accumulators (port of
//!   `evaluate.cpp::Directory`), keyed by `black_king * 81 + white_king`.
//! - Per-perspective `last[2][81]` single-king fallback cache for partial recovery
//!   when only one king moves.

use attic_state::{Color, Position};

use super::incremental::State;
use super::model::{AlignedRow, SQ_NB};
use super::snapshot::{Snapshot, king_pair_id};

const WAYS: usize = 16;
const SETS: usize = 16;

#[inline(always)]
fn bitboard_signature(bb: attic_state::Bitboard) -> u64 {
    let raw = bb.raw();
    let lo = raw as u64;
    let hi = (raw >> 64) as u64;
    lo ^ (hi << 25)
}

#[derive(Clone)]
#[repr(C, align(64))]
struct Directory {
    keys: [u64; WAYS],
    pieces: [[u64; WAYS]; 2],
    latest: usize,
}

impl Default for Directory {
    fn default() -> Self {
        Self {
            keys: [0; WAYS],
            pieces: [[0; WAYS]; 2],
            latest: 0,
        }
    }
}

impl Directory {
    #[inline]
    fn store(&mut self, pos: &Position, kings_id: u16, slot: usize) {
        self.keys[slot] = u64::from(kings_id) + 1;
        let board = pos.board();
        self.pieces[0][slot] = bitboard_signature(board.pieces_color(Color::Black));
        self.pieces[1][slot] = bitboard_signature(board.pieces_color(Color::White));
        self.latest = slot;
    }

    #[inline]
    fn nearest(&self, pos: &Position, kings_id: u16) -> Option<usize> {
        let key = u64::from(kings_id) + 1;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let mut hit = unsafe {
            use std::arch::x86_64::*;
            let tag = _mm256_set1_epi64x(key as i64);
            let kp = self.keys.as_ptr().cast::<__m256i>();
            let m0 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                tag,
                _mm256_load_si256(kp),
            ))) as u32;
            let m1 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                tag,
                _mm256_load_si256(kp.add(1)),
            ))) as u32;
            let m2 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                tag,
                _mm256_load_si256(kp.add(2)),
            ))) as u32;
            let m3 = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(
                tag,
                _mm256_load_si256(kp.add(3)),
            ))) as u32;
            m0 | (m1 << 4) | (m2 << 8) | (m3 << 12)
        };

        #[cfg(target_arch = "aarch64")]
        let mut hit = unsafe {
            use std::arch::aarch64::*;
            const BITS: [u32; 4] = [1, 2, 4, 8];
            let tag = vdupq_n_u64(key);
            let bits = vld1q_u32(BITS.as_ptr());
            let kp = self.keys.as_ptr();
            let grp = |i: usize| -> u32 {
                let c0 = vreinterpretq_u32_u64(vceqq_u64(tag, vld1q_u64(kp.add(i))));
                let c1 = vreinterpretq_u32_u64(vceqq_u64(tag, vld1q_u64(kp.add(i + 2))));
                vaddvq_u32(vandq_u32(vuzp1q_u32(c0, c1), bits))
            };
            grp(0) | (grp(4) << 4) | (grp(8) << 8) | (grp(12) << 12)
        };

        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx2"),
            target_arch = "aarch64"
        )))]
        let mut hit = {
            let mut m = 0u32;
            for (i, &k) in self.keys.iter().enumerate() {
                if k == key {
                    m |= 1u32 << i;
                }
            }
            m
        };

        if hit == 0 {
            return None;
        }
        if (hit & (hit - 1)) == 0 {
            return Some(hit.trailing_zeros() as usize);
        }
        let board = pos.board();
        let black = bitboard_signature(board.pieces_color(Color::Black));
        let white = bitboard_signature(board.pieces_color(Color::White));
        let mut best_rank = u32::MAX;
        while hit != 0 {
            let i = hit.trailing_zeros() as usize;
            hit &= hit - 1;
            let d =
                (self.pieces[0][i] ^ black).count_ones() + (self.pieces[1][i] ^ white).count_ones();
            let age = (self.latest.wrapping_sub(i) & (WAYS - 1)) as u32;
            let rank = d * (WAYS as u32) + age;
            if rank < best_rank {
                best_rank = rank;
            }
        }
        Some(self.latest.wrapping_sub(best_rank as usize) & (WAYS - 1))
    }
}

/// Single-perspective cached accumulator entry keyed by `(side, own_king_sq)`.
#[derive(Clone)]
#[repr(C, align(64))]
pub struct SideEntry {
    pub acc: AlignedRow,
    pub snapshot: Snapshot,
    pub kings: [usize; 2],
    pub valid: bool,
}

impl SideEntry {
    const EMPTY: Self = Self {
        acc: AlignedRow::ZERO,
        snapshot: Snapshot::EMPTY,
        kings: [0; 2],
        valid: false,
    };
}

/// Combined 16x16 king-pair directory cache + per-side king cache.
#[derive(Clone, Default)]
pub struct Finny {
    model_id: u64,
    index: Vec<Directory>,
    saved: Vec<State>,
    last: Vec<SideEntry>,
}

impl Finny {
    #[inline(always)]
    fn ensure_model(&mut self, model_id: u64) {
        if self.model_id == model_id && !self.index.is_empty() {
            return;
        }
        self.init_model(model_id);
    }

    #[cold]
    #[inline(never)]
    fn init_model(&mut self, model_id: u64) {
        self.model_id = model_id;
        self.index = vec![Directory::default(); SETS];
        self.saved = vec![State::EMPTY; SETS * WAYS];
        self.last = vec![SideEntry::EMPTY; 2 * SQ_NB];
    }

    #[inline(always)]
    fn set_of(kings_id: u16) -> usize {
        ((u32::from(kings_id).wrapping_mul(0x9e37_79b9)) >> 28) as usize
    }

    /// Returns the index into `self.saved` of the nearest cached full state with the same king pair.
    #[inline]
    pub fn nearest_saved_idx(
        &mut self,
        model_id: u64,
        pos: &Position,
        kings: [usize; 2],
    ) -> Option<usize> {
        self.ensure_model(model_id);
        let kings_id = king_pair_id(kings);
        let set = Self::set_of(kings_id);
        let way = self.index[set].nearest(pos, kings_id)?;
        let idx = set * WAYS + way;
        let st = &self.saved[idx];
        if st.model_id == model_id && st.kings == kings {
            Some(idx)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn saved_at(&self, idx: usize) -> &State {
        &self.saved[idx]
    }

    /// Records a full state into the 16-way king-pair directory.
    #[inline]
    pub fn store_saved(&mut self, model_id: u64, pos: &Position, state: &State) {
        self.ensure_model(model_id);
        let kings_id = king_pair_id(state.kings);
        let set = Self::set_of(kings_id);
        let slot = (self.index[set].latest + 1) & (WAYS - 1);
        self.saved[set * WAYS + slot] = state.clone();
        self.index[set].store(pos, kings_id, slot);
    }

    /// Looks up the most recent cached single perspective for `(side, own_king_sq)`.
    #[inline]
    pub fn last_side(&mut self, model_id: u64, side: usize, king_sq: usize) -> Option<&SideEntry> {
        self.ensure_model(model_id);
        let e = &self.last[side * SQ_NB + king_sq];
        if e.valid && e.kings[side] == king_sq {
            Some(e)
        } else {
            None
        }
    }

    /// Updates a single perspective's cached entry (called on king-move / rebuild).
    #[inline]
    pub fn store_side(&mut self, model_id: u64, state: &State, side: usize) {
        self.ensure_model(model_id);
        let e = &mut self.last[side * SQ_NB + state.kings[side]];
        e.acc = state.accs[side];
        e.snapshot = state.snapshot;
        e.kings = state.kings;
        e.valid = true;
    }
}
