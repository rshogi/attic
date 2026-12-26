//! SIMD dispatch for accumulator updates and DenseConcat 1024x16x64 forward pass.
//!
//! Uses compile-time target-feature fast paths when compiled with AVX2 / NEON,
//! avoiding runtime feature checks on the hot path, and `UnsafeCell` inside
//! `thread_local!` for zero-overhead non-reentrant `LocalSparse` access.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx2_update;
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_update;
pub mod scalar;

use std::cell::UnsafeCell;

use super::model::{
    AlignedRow, FT_WIDTH, HALF_FT, Head, L1_OUT, MAX_PIECE_FEATURES, Model, NO_WIDE, NUM_BUCKETS,
};

/// One perspective's row update lists (`narrow` and `threat` as indices, outlier `wide` as refs).
pub struct RowLists<'a> {
    pub narrow_plus: &'a [u32],
    pub narrow_minus: &'a [u32],
    pub threat_plus: &'a [u32],
    pub threat_minus: &'a [u32],
    pub wide_plus: &'a [&'a AlignedRow],
    pub wide_minus: &'a [&'a AlignedRow],
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C, align(64))]
pub(super) struct AlignedOffsets(pub(super) [[u16; 8]; 256]);

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl std::ops::Index<usize> for AlignedOffsets {
    type Output = [u16; 8];
    #[inline(always)]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.0[idx]
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) static NNZ_OFFSETS: AlignedOffsets = {
    let mut table = [[0u16; 8]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut n = 0usize;
        let mut bit = 0usize;
        while bit < 8 {
            if (mask & (1 << bit)) != 0 {
                table[mask][n] = bit as u16;
                n += 1;
            }
            bit += 1;
        }
        mask += 1;
    }
    AlignedOffsets(table)
};

/// Per-thread, per-bucket adaptive block permutation and weight copy (`model.cpp::LocalSparse`).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C, align(64))]
pub(super) struct LocalSparse {
    pub weights: [i8; L1_OUT * FT_WIDTH],
    pub index: [u8; HALF_FT],
    pub seen: [u8; HALF_FT],
    pub model_id: u64,
    pub calls: u32,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl LocalSparse {
    #[cold]
    #[inline(never)]
    fn new_for(h: &Head, model_id: u64) -> Box<Self> {
        // SAFETY: all fields are plain integers/arrays.
        let mut b = unsafe {
            let layout = std::alloc::Layout::new::<Self>();
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Self;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(ptr)
        };
        b.weights.copy_from_slice(&h.grouped);
        b.index.copy_from_slice(&h.selector);
        b.model_id = model_id;
        b.calls = 0;
        b
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
thread_local! {
    static LOCAL_SPARSE: UnsafeCell<[Option<Box<LocalSparse>>; NUM_BUCKETS]> =
        const { UnsafeCell::new([const { None }; NUM_BUCKETS]) };
}

#[inline(always)]
pub fn has_wide(net: &Model, ids: &[u32]) -> bool {
    if net.wide_count == 0 {
        return false;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if net.wide_count <= 16 {
        return unsafe { avx2::has_wide_small(net, ids) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if net.wide_count <= 16 && is_x86_feature_detected!("avx2") {
        return unsafe { avx2::has_wide_small(net, ids) };
    }
    #[cfg(target_arch = "aarch64")]
    if net.wide_count <= 16 {
        return unsafe { neon::has_wide_small(net, ids) };
    }
    ids.iter().any(|&id| net.wide_slot[id as usize] != NO_WIDE)
}

#[inline(always)]
pub fn update_rows(net: &Model, base: &AlignedRow, dst: &mut AlignedRow, d: &RowLists<'_>) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        unsafe { avx2::update_rows(net, base, dst, d) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2::update_rows(net, base, dst, d) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_rows(net, base, dst, d) };
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    scalar::update_rows_scalar(net, base, dst, d);
}

#[cold]
#[inline(never)]
fn apply_rows_with_wide(
    net: &Model,
    base: &AlignedRow,
    dst: &mut AlignedRow,
    piece_plus: &[u32],
    piece_minus: &[u32],
    threat_plus: &[u32],
    threat_minus: &[u32],
) {
    let mut narrow_plus = [0u32; MAX_PIECE_FEATURES];
    let mut narrow_minus = [0u32; MAX_PIECE_FEATURES];
    let mut wide_plus: [&AlignedRow; MAX_PIECE_FEATURES] = [&net.bias; MAX_PIECE_FEATURES];
    let mut wide_minus: [&AlignedRow; MAX_PIECE_FEATURES] = [&net.bias; MAX_PIECE_FEATURES];
    let (mut np, mut wp) = (0usize, 0usize);
    for &id in piece_plus {
        if let Some(row) = net.wide_row(id) {
            wide_plus[wp] = row;
            wp += 1;
        } else {
            narrow_plus[np] = id;
            np += 1;
        }
    }
    let (mut nm, mut wm) = (0usize, 0usize);
    for &id in piece_minus {
        if let Some(row) = net.wide_row(id) {
            wide_minus[wm] = row;
            wm += 1;
        } else {
            narrow_minus[nm] = id;
            nm += 1;
        }
    }
    let lists = RowLists {
        narrow_plus: &narrow_plus[..np],
        narrow_minus: &narrow_minus[..nm],
        threat_plus,
        threat_minus,
        wide_plus: &wide_plus[..wp],
        wide_minus: &wide_minus[..wm],
    };
    update_rows(net, base, dst, &lists);
}

/// Applies piece + threat deltas, keeping the common `wide_count == 0` path branchless and
/// pushing the rare wide-row split out of line.
#[inline(always)]
pub fn apply_rows(
    net: &Model,
    base: &AlignedRow,
    dst: &mut AlignedRow,
    piece_plus: &[u32],
    piece_minus: &[u32],
    threat_plus: &[u32],
    threat_minus: &[u32],
) {
    if net.wide_count != 0 && (has_wide(net, piece_plus) || has_wide(net, piece_minus)) {
        apply_rows_with_wide(
            net,
            base,
            dst,
            piece_plus,
            piece_minus,
            threat_plus,
            threat_minus,
        );
        return;
    }
    let lists = RowLists {
        narrow_plus: piece_plus,
        narrow_minus: piece_minus,
        threat_plus,
        threat_minus,
        wide_plus: &[],
        wide_minus: &[],
    };
    update_rows(net, base, dst, &lists);
}

#[inline(always)]
pub fn prefetch_narrow(net: &Model, ids: &[u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    avx2::prefetch_rows(net.narrow.as_ptr(), ids);
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if is_x86_feature_detected!("avx2") {
        avx2::prefetch_rows(net.narrow.as_ptr(), ids);
    }
    #[cfg(target_arch = "aarch64")]
    neon::prefetch_rows(net.narrow.as_ptr(), ids);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (net, ids);
}

#[inline(always)]
pub fn prefetch_one_row(table: *const i8, id: u32) {
    let base = table.wrapping_add(id as usize * FT_WIDTH);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(base);
        _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add(512));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            "prfm pldl1keep, [{p}, #512]",
            p = in(reg) base,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    let _ = base;
}

#[inline(always)]
pub fn prefetch_threats(net: &Model, ids: &[u32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    avx2::prefetch_rows(net.threats.as_ptr(), ids);
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if is_x86_feature_detected!("avx2") {
        avx2::prefetch_rows(net.threats.as_ptr(), ids);
    }
    #[cfg(target_arch = "aarch64")]
    neon::prefetch_rows(net.threats.as_ptr(), ids);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = (net, ids);
}

/// Evaluates the dense head (`1024 -> 16 -> 64 -> 1`) for `bucket` with the fastest SIMD
/// path available on the host CPU. Bit-exact with `scalar::reference_forward`.
#[inline(always)]
pub fn forward(net: &Model, bucket: usize, us: &AlignedRow, them: &AlignedRow, scale: i32) -> i32 {
    let h = &net.heads[bucket];

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        LOCAL_SPARSE.with(|cell| unsafe {
            // SAFETY: `LOCAL_SPARSE` is thread-local and `sparse_forward` never re-enters `forward`.
            let slots = &mut *cell.get();
            let slot = slots.get_unchecked_mut(bucket);
            let work = match slot {
                Some(w) if w.model_id == net.id => w.as_mut(),
                _ => {
                    *slot = Some(LocalSparse::new_for(h, net.id));
                    slot.as_mut().unwrap_unchecked().as_mut()
                }
            };
            avx2::sparse_forward(h, work, us, them, scale)
        })
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if is_x86_feature_detected!("avx2") {
        return LOCAL_SPARSE.with(|cell| unsafe {
            let slots = &mut *cell.get();
            let slot = &mut slots[bucket];
            let work = match slot {
                Some(w) if w.model_id == net.id => w.as_mut(),
                _ => {
                    *slot = Some(LocalSparse::new_for(h, net.id));
                    slot.as_mut().unwrap().as_mut()
                }
            };
            avx2::sparse_forward(h, work, us, them, scale)
        });
    }

    #[cfg(target_arch = "aarch64")]
    {
        LOCAL_SPARSE.with(|cell| unsafe {
            let slots = &mut *cell.get();
            let slot = slots.get_unchecked_mut(bucket);
            let work = match slot {
                Some(w) if w.model_id == net.id => w.as_mut(),
                _ => {
                    *slot = Some(LocalSparse::new_for(h, net.id));
                    slot.as_mut().unwrap_unchecked().as_mut()
                }
            };
            neon::sparse_forward(h, work, us, them, scale)
        })
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    scalar::reference_forward(h, us, them, scale)
}
