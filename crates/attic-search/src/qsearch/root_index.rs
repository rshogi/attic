//! O(1) open-addressed index from `Move` to its slot in `root_moves[pv_idx..]`.
//!
//! Eliminates the two O(N) linear scans over 96-byte `RootMove` structs inside
//! `QSearch::search` at `ply == 0`.

use attic_state::Move;

use crate::root::RootMove;

const MASK: usize = 1023;
const CAP: usize = MASK + 1;

/// Open-addressed map storing `((mv.to_bits() as u64) << 16) | ((idx as u64) + 1)`.
/// Zero indicates an empty slot (valid `idx + 1 >= 1`).
pub(super) struct RootMoveIndex {
    slots: Box<[u64; CAP]>,
}

impl RootMoveIndex {
    pub(super) fn new() -> Self {
        Self {
            slots: Box::new([0u64; CAP]),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn build(&mut self, rms: &[RootMove], pv_idx: usize) {
        self.slots.fill(0);
        for (offset, rm) in rms[pv_idx..].iter().enumerate() {
            let bits = rm.mv.to_bits();
            let tag = u64::from(bits) << 16;
            let entry = tag | ((pv_idx + offset + 1) as u64);
            let mut h = hash(bits);
            while self.slots[h] != 0 {
                if (self.slots[h] & !0xFFFF) == tag {
                    break;
                }
                h = (h + 1) & MASK;
            }
            if self.slots[h] == 0 {
                self.slots[h] = entry;
            }
        }
    }

    #[inline(always)]
    pub(super) fn get(&self, mv: Move) -> Option<usize> {
        let bits = mv.to_bits();
        let tag = u64::from(bits) << 16;
        let mut h = hash(bits);
        loop {
            // SAFETY: `h <= MASK < CAP`.
            let entry = unsafe { *self.slots.get_unchecked(h) };
            if entry == 0 {
                return None;
            }
            if (entry & !0xFFFF) == tag {
                return Some((entry as usize & 0xFFFF) - 1);
            }
            h = (h + 1) & MASK;
        }
    }
}

#[inline(always)]
fn hash(bits: u32) -> usize {
    (bits.wrapping_mul(0x9E37_79B1) >> 22) as usize
}
