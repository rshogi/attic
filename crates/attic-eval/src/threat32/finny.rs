//! Nearest-ancestor caches for Threat32 incremental evaluation:
//! - 16-set x 32-way king-pair `Directory` + saved full `State`s, keyed by
//!   `black_king * 81 + white_king` (ported from `threat16/finny.rs`).
//! - Per-perspective `[perspective][own_king_sq]` single-king fallback cache for partial
//!   recovery when one king moves.

use std::mem::MaybeUninit;

use attic_state::{Board, Color, Position};

use super::dirty::Dirty;
use super::incremental::State;
use super::model::{Model, SQ_NB, WIDTH};
use super::snapshot::Snapshot;

/// Changed squares past which a single-perspective entry is rebuilt rather than diffed.
const MAX_CHANGED: u32 = 12;
const WAYS: usize = 32;
const SETS: usize = 16;

#[inline(always)]
fn king_pair_id(kings: [usize; 2]) -> u16 {
    (kings[0] * SQ_NB + kings[1]) as u16
}

#[inline(always)]
fn bitboard_signature(bb: attic_state::Bitboard) -> u64 {
    let raw = bb.raw();
    let lo = raw as u64;
    let hi = (raw >> 64) as u64;
    lo ^ (hi << 25)
}

#[inline(always)]
fn pair_popcnt(a: u64, b: u64) -> u32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "popcnt"))]
    // SAFETY: `popcnt` is enabled at compile time; prevents SLP vectorization into vpshufb+vpsadbw.
    unsafe {
        use std::arch::x86_64::_popcnt64;
        (_popcnt64(a as i64) + _popcnt64(b as i64)) as u32
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "popcnt")))]
    {
        a.count_ones() + b.count_ones()
    }
}

#[derive(Clone)]
#[repr(C, align(64))]
struct Directory {
    keys: [u16; WAYS],
    pieces: [[u64; 2]; WAYS],
    latest: usize,
}

impl Default for Directory {
    fn default() -> Self {
        Self {
            keys: [0; WAYS],
            pieces: [[0; 2]; WAYS],
            latest: 0,
        }
    }
}

impl Directory {
    #[inline]
    fn store(&mut self, pos: &Position, kings_id: u16, slot: usize) {
        self.keys[slot] = kings_id + 1;
        let board = pos.board();
        self.pieces[slot] = [
            bitboard_signature(board.pieces_color(Color::Black)),
            bitboard_signature(board.pieces_color(Color::White)),
        ];
        self.latest = slot;
    }

    #[inline]
    fn nearest(&self, pos: &Position, kings_id: u16) -> Option<usize> {
        let key = kings_id + 1;

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let mut hit = unsafe {
            use std::arch::x86_64::*;
            let tag = _mm256_set1_epi16(key as i16);
            let kp = self.keys.as_ptr().cast::<__m256i>();
            let c0 = _mm256_cmpeq_epi16(tag, _mm256_load_si256(kp));
            let c1 = _mm256_cmpeq_epi16(tag, _mm256_load_si256(kp.add(1)));
            let packed = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(c0, c1));
            _mm256_movemask_epi8(packed) as u32
        };

        #[cfg(target_arch = "aarch64")]
        let mut hit = unsafe {
            use std::arch::aarch64::*;
            const MASK_BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            let tag = vdupq_n_u16(key);
            let mask = vld1q_u8(MASK_BITS.as_ptr());
            let kp = self.keys.as_ptr();
            let c0 = vreinterpretq_u8_u16(vceqq_u16(tag, vld1q_u16(kp)));
            let c1 = vreinterpretq_u8_u16(vceqq_u16(tag, vld1q_u16(kp.add(8))));
            let c2 = vreinterpretq_u8_u16(vceqq_u16(tag, vld1q_u16(kp.add(16))));
            let c3 = vreinterpretq_u8_u16(vceqq_u16(tag, vld1q_u16(kp.add(24))));
            let m01 = vandq_u8(vuzp1q_u8(c0, c1), mask);
            let m23 = vandq_u8(vuzp1q_u8(c2, c3), mask);
            let p = vpaddq_u8(m01, m23);
            let q = vpaddq_u8(p, p);
            vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vpaddq_u8(q, q)))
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
            // SAFETY: `i < 32 == WAYS` because `hit` is a `u32`.
            let [p0, p1] = unsafe { *self.pieces.get_unchecked(i) };
            let d = pair_popcnt(p0 ^ black, p1 ^ white);
            let age = (self.latest.wrapping_sub(i) & (WAYS - 1)) as u32;
            let rank = d * (WAYS as u32) + age;
            if rank < best_rank {
                best_rank = rank;
            }
        }
        Some(self.latest.wrapping_sub(best_rank as usize) & (WAYS - 1))
    }
}

/// One cached single perspective: its sum and the position it was built for.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Entry {
    acc: [i16; WIDTH],
    snapshot: Snapshot,
    kings: [usize; 2],
}

const _: () = assert!(!std::mem::needs_drop::<Entry>() && !std::mem::needs_drop::<State>());

/// Combined 16x32 king-pair directory cache + per-perspective `[side][own_king_sq]` cache,
/// both allocated uninitialized on first use.
pub(super) struct Finny {
    index: Vec<Directory>,
    saved: Box<[MaybeUninit<State>]>,
    entries: Option<Box<[MaybeUninit<Entry>]>>,
    valid: [u8; 2 * SQ_NB],
    /// The [`Model::id`] the entries were built from.
    model_id: u64,
    /// How many rebuilds went through an entry by difference.
    pub(super) hits: usize,
}

impl Default for Finny {
    fn default() -> Self {
        Self {
            index: Vec::new(),
            saved: Box::new([]),
            entries: None,
            valid: [0; 2 * SQ_NB],
            model_id: 0,
            hits: 0,
        }
    }
}

impl Clone for Finny {
    fn clone(&self) -> Self {
        let saved = if self.index.is_empty() {
            Box::new([])
        } else {
            let mut dst = Box::<[State]>::new_uninit_slice(SETS * WAYS);
            for (set, dir) in self.index.iter().enumerate() {
                for (way, &k) in dir.keys.iter().enumerate() {
                    if k != 0 {
                        let idx = set * WAYS + way;
                        // SAFETY: `keys[way] != 0` guarantees `self.saved[idx]` was initialized.
                        dst[idx].write(unsafe { self.saved[idx].assume_init_ref() }.clone());
                    }
                }
            }
            dst
        };
        let entries = self.entries.as_ref().map(|src| {
            let mut dst = Box::<[Entry]>::new_uninit_slice(2 * SQ_NB);
            for (i, &v) in self.valid.iter().enumerate() {
                if v != 0 {
                    // SAFETY: `self.valid[i] != 0` guarantees `src[i]` was initialized.
                    dst[i].write(unsafe { src[i].assume_init() });
                }
            }
            dst
        });
        Self {
            index: self.index.clone(),
            saved,
            entries,
            valid: self.valid,
            model_id: self.model_id,
            hits: self.hits,
        }
    }
}

impl Finny {
    #[inline(always)]
    fn ensure_ready(&mut self, model_id: u64) {
        if self.model_id == model_id && self.entries.is_some() {
            return;
        }
        self.ensure_model(model_id);
    }

    #[cold]
    #[inline(never)]
    fn ensure_model(&mut self, model_id: u64) {
        if self.index.len() == SETS {
            self.index.fill(Directory::default());
        } else {
            self.index = vec![Directory::default(); SETS];
            self.saved = Box::<[State]>::new_uninit_slice(SETS * WAYS);
        }
        if self.entries.is_none() {
            self.entries = Some(Box::<[Entry]>::new_uninit_slice(2 * SQ_NB));
        }
        self.valid.fill(0);
        self.model_id = model_id;
    }

    #[inline(always)]
    fn set_of(kings_id: u16) -> usize {
        ((u32::from(kings_id).wrapping_mul(0x9e37_79b9)) >> 28) as usize
    }

    /// Returns the index into `self.saved` of the nearest cached full state with the same king pair.
    #[inline]
    pub(super) fn nearest_saved_idx(
        &mut self,
        model_id: u64,
        pos: &Position,
        kings: [usize; 2],
    ) -> Option<usize> {
        self.ensure_ready(model_id);
        let kings_id = king_pair_id(kings);
        let set = Self::set_of(kings_id);
        let way = self.index[set].nearest(pos, kings_id)?;
        let idx = set * WAYS + way;
        // SAFETY: `nearest` only returns `way` when `index[set].keys[way] != 0`, set after write.
        let st = unsafe { self.saved[idx].assume_init_ref() };
        if st.model_id == model_id && st.kings == kings {
            Some(idx)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(super) fn saved_at(&self, idx: usize) -> &State {
        // SAFETY: callers only pass `idx` returned by `nearest_saved_idx`.
        unsafe { self.saved[idx].assume_init_ref() }
    }

    /// Records a full valid state into the 32-way king-pair directory.
    #[inline]
    pub(super) fn store_saved(&mut self, model_id: u64, pos: &Position, state: &State) {
        self.ensure_ready(model_id);
        let kings_id = king_pair_id(state.kings);
        let set = Self::set_of(kings_id);
        let slot = (self.index[set].latest + 1) & (WAYS - 1);
        self.saved[set * WAYS + slot].write(state.clone());
        self.index[set].store(pos, kings_id, slot);
    }

    /// Perspective `p`'s sum of `state` from the entry for `p`'s king square, moved by difference.
    pub(super) fn reach(
        &mut self,
        model: &Model,
        board: &Board,
        state: &mut State,
        p: usize,
    ) -> bool {
        self.ensure_ready(model.id);
        let idx = p * SQ_NB + state.kings[p];
        if self.valid[idx] == 0 {
            return false;
        }
        // SAFETY: `ensure_ready` populated `self.entries` and `self.valid[idx] != 0`
        // guarantees `entries[idx]` was written by `store`.
        let entry = unsafe { self.entries.as_deref().unwrap_unchecked()[idx].assume_init_ref() };
        debug_assert_eq!(entry.kings[p], state.kings[p]);
        let mut keep = [false; 2];
        keep[p] = true;
        let mut dirty = Dirty::new();
        let moved = dirty.between(
            model,
            board,
            &entry.snapshot,
            &state.snapshot,
            entry.kings,
            state.kings,
            keep,
            MAX_CHANGED,
            None,
        );
        if moved.is_err() {
            return false;
        }
        // SAFETY: `Dirty::between` produces valid in-bounds row indices.
        unsafe {
            super::simd::update_unchecked(&mut state.accs[p], &entry.acc, model, &dirty.delta(p))
        };
        self.hits += 1;
        true
    }

    /// Leaves the entry for `p`'s king square holding `state`'s perspective `p`.
    pub(super) fn store(&mut self, state: &State, p: usize) {
        let idx = p * SQ_NB + state.kings[p];
        // SAFETY: `store` is only called after `reach` (which ran `ensure_ready`).
        let entries = unsafe { self.entries.as_deref_mut().unwrap_unchecked() };
        entries[idx].write(Entry {
            acc: state.accs[p],
            snapshot: state.snapshot,
            kings: state.kings,
        });
        self.valid[idx] = 1;
    }
}
