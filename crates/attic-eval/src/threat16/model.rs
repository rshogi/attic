//! Model parameter types and dimensions for the HalfKaHmMerged + Full Threat
//! DenseConcat 1024x16x64 (11-bucket) evaluation network.

use std::sync::atomic::{AtomicU64, Ordering};

use attic_storage::{ArenaSlice, LargePageArena, Section};

pub const FT_WIDTH: usize = 1024;
pub const HALF_FT: usize = FT_WIDTH / 2;
pub const L1_OUT: usize = 16;
pub const L2_OUT: usize = 64;
pub const L2_IN: usize = 2 * L1_OUT;
pub const CONCAT_DIM: usize = 2 * L1_OUT + 2 * L2_OUT;
pub const NUM_BUCKETS: usize = 11;
pub const SQ_NB: usize = 81;
pub const FE_OLD_END: usize = 1548;
pub const KING_STRIDE: usize = 1629 + 4 * 2 * 81;
pub const EK_STATE_BASE: usize = 45 * KING_STRIDE;
pub const EK_STATE_ROWS: usize = 39;
pub const PIECE_ROWS: usize = EK_STATE_BASE + EK_STATE_ROWS;
pub const THREAT_ROWS: usize = 216_720;
pub const PROGRESS_SIZE: usize = SQ_NB * FE_OLD_END;
pub const EK_STATE_ACTIVE: usize = 4;
pub const MAX_PIECE_FEATURES: usize = 40 + EK_STATE_ACTIVE + 1;
pub const L1_GROUPS: usize = FT_WIDTH / 4;
pub const SPARSE_BLOCKS: usize = HALF_FT / 16;

pub const VERSION: u32 = 0x7af3_2f21;
pub const FT_HASH: u32 = 0xdf93_14e1;
pub const FC_HASH: u32 = 0x2770_3f1d;
pub const NO_WIDE: u32 = u32::MAX;

/// `2^48`: fixed-point unit for exact dyadic progress coefficients.
pub const PROGRESS_UNIT: i64 = 1i64 << 48;

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_model_id() -> u64 {
    NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct AlignedRow(pub [i16; FT_WIDTH]);

impl AlignedRow {
    pub const ZERO: Self = Self([0; FT_WIDTH]);
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct WideIds(pub [u32; 16]);

impl Default for WideIds {
    fn default() -> Self {
        Self([NO_WIDE; 16])
    }
}

/// One bucket's dense head (`1024 -> 16 -> 64 -> 1` DenseConcat).
#[derive(Clone)]
#[repr(C, align(64))]
pub struct Head {
    pub b1: [i32; L1_OUT],
    pub b2: [i32; L2_OUT],
    /// `[in_group_4][out][4]` layout (original input order).
    pub w1: [i8; L1_OUT * FT_WIDTH],
    /// Initial per-16-input-block permutation (sorted by ascending bias activity).
    pub selector: [u8; HALF_FT],
    /// `w1` reordered according to `selector`, in `[in_group_4][out][4]` layout.
    pub grouped: [i8; L1_OUT * FT_WIDTH],
    /// Pre-permutation column slices `[side + block * 16 + j][out]` for fast runtime
    /// block-local weight repacking.
    pub block_columns: [[i8; L1_OUT]; FT_WIDTH],
    /// `[in_group_4][out][4]` layout.
    pub w2: [i8; L2_OUT * L2_IN],
    pub w3: [i8; CONCAT_DIM],
    pub b3: i32,
}

impl Head {
    pub(super) fn boxed_zeroed() -> Box<Self> {
        // SAFETY: `Head` contains only plain integers and arrays of integers; all-zero is valid.
        unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        }
    }
}

/// Column index within a single perspective (`0..HALF_FT`) corresponding to lane `j`
/// of 16-input sparse block `block`. Matches `model.cpp::block_column`.
#[inline]
pub const fn block_column(block: usize, j: usize) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        block * 16 + j
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (block / 2) * 32 + (block % 2) * 8 + (j / 8) * 16 + (j % 8)
    }
}

/// Build the initial sparse block permutation and transposed column tables for a head.
pub(super) fn prepare_sparse(h: &mut Head, bias: &AlignedRow) {
    let slot = |x: usize, y: usize| -> usize { ((x / 4) * L1_OUT + y) * 4 + (x % 4) };
    for block in 0..SPARSE_BLOCKS {
        let mut order: [usize; 16] = std::array::from_fn(|j| j);
        order.sort_by_key(|&j| {
            let k = block_column(block, j);
            let a = bias.0[k];
            let b = bias.0[k + HALF_FT];
            (a.min(b), a.max(b), j)
        });
        for (i, &j) in order.iter().enumerate() {
            h.selector[block * 16 + i] = j as u8;
            for side in [0, HALF_FT] {
                let src_col = side + block_column(block, j);
                let dst_col = side + block * 16 + i;
                for y in 0..L1_OUT {
                    let w = h.w1[slot(src_col, y)];
                    h.grouped[slot(dst_col, y)] = w;
                    h.block_columns[side + block * 16 + j][y] = w;
                }
            }
        }
    }
}

pub struct Model {
    pub id: u64,
    pub(super) arena: LargePageArena,
    pub(super) narrow_sec: Section<i8>,
    pub(super) threats_sec: Section<i8>,
    pub bias: AlignedRow,
    pub narrow: ArenaSlice<i8>,
    pub wide: Vec<AlignedRow>,
    pub wide_slot: Vec<u32>,
    pub wide_ids: WideIds,
    pub wide_count: u32,
    pub threats: ArenaSlice<i8>,
    pub heads: Vec<Box<Head>>,
    pub progress: Vec<f32>,
    pub progress_units: Vec<i64>,
}

impl Clone for Model {
    fn clone(&self) -> Self {
        let arena = self.arena.clone_backing();
        let narrow = arena.view(self.narrow_sec);
        let threats = arena.view(self.threats_sec);
        Self {
            id: self.id,
            arena,
            narrow_sec: self.narrow_sec,
            threats_sec: self.threats_sec,
            bias: self.bias,
            narrow,
            wide: self.wide.clone(),
            wide_slot: self.wide_slot.clone(),
            wide_ids: self.wide_ids,
            wide_count: self.wide_count,
            threats,
            heads: self.heads.clone(),
            progress: self.progress.clone(),
            progress_units: self.progress_units.clone(),
        }
    }
}

impl Model {
    #[inline]
    pub fn wide_row(&self, id: u32) -> Option<&AlignedRow> {
        if self.wide_count == 0 {
            return None;
        }
        let slot = self.wide_slot[id as usize];
        if slot == NO_WIDE {
            None
        } else {
            Some(&self.wide[slot as usize])
        }
    }
}
