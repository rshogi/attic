//! Persistent per-worker scratch buffers and cache-line-padded Lazy-SMP counters.
//!
//! Keeping `stack`, `acc_stack`, `acc_deltas`, `finny`, and `root_index` inside
//! [`WorkerScratch`] (stored alongside [`crate::update::WorkerHistories`]) avoids
//! multi-megabyte allocation/munmap churn and Finny table cold-starts on every
//! `go` / `bench` position, matching YaneuraOu's persistent `Search::Worker`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

#[cfg(not(any(feature = "lazy_diff_acc", feature = "hce")))]
use attic_eval::MoveDelta;
use attic_eval::{Accumulator, FinnyCache};

use super::root_index::RootMoveIndex;
use super::stack::UncheckedBoxArray;
use super::{ACC_LEN, STACK_LEN};
use crate::tune::T;
use crate::update::SearchStackCell;

/// 128-byte-aligned `AtomicU64` slot to eliminate false sharing between Lazy-SMP
/// workers (covers both x86_64 2x64B spatial prefetcher pairs and Apple Silicon
/// 128B cache lines).
#[repr(align(128))]
#[derive(Debug, Default)]
pub struct CachePaddedAtomicU64(pub AtomicU64);

impl CachePaddedAtomicU64 {
    #[inline(always)]
    pub const fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }

    /// Allocate `n` zero-initialized cache-line-padded counters.
    pub fn arc_vec(n: usize) -> Arc<Vec<Self>> {
        Arc::new((0..n).map(|_| Self::new(0)).collect())
    }

    #[inline(always)]
    pub fn load(&self, order: Ordering) -> u64 {
        self.0.load(order)
    }

    #[inline(always)]
    pub fn store(&self, val: u64, order: Ordering) {
        self.0.store(val, order);
    }

    #[inline(always)]
    pub fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
        self.0.fetch_add(val, order)
    }

    #[inline(always)]
    pub fn swap(&self, val: u64, order: Ordering) -> u64 {
        self.0.swap(val, order)
    }
}

/// Shared static LMR reduction base table (`reductions[i] = int(coeff/128 * ln(i))`).
/// Immutable on all non-`p2nnue` builds, eliminating a 2.4 KiB heap copy per `go`.
#[inline(always)]
pub(super) fn lmr_base() -> &'static [i32; 600] {
    static BASE: LazyLock<[i32; 600]> = LazyLock::new(|| {
        let mut r = [0i32; 600];
        for (i, slot) in r.iter_mut().enumerate().skip(1) {
            *slot = (f64::from(T.lmr_table_coeff) / 128.0 * (i as f64).ln()) as i32;
        }
        r
    });
    &BASE
}

/// Reusable per-worker buffers carried across `go`s inside [`crate::update::WorkerHistories`].
pub(crate) struct WorkerScratch {
    pub(super) stack: UncheckedBoxArray<SearchStackCell, STACK_LEN>,
    pub(super) acc_stack: UncheckedBoxArray<Accumulator, ACC_LEN>,
    #[cfg(not(any(feature = "lazy_diff_acc", feature = "hce")))]
    pub(super) acc_deltas: Box<[MoveDelta; ACC_LEN]>,
    #[cfg_attr(feature = "aonly", allow(dead_code))]
    pub(super) finny: FinnyCache,
    pub(super) root_index: RootMoveIndex,
}

impl WorkerScratch {
    pub(super) fn new() -> Self {
        Self {
            stack: UncheckedBoxArray::new(
                (0..STACK_LEN)
                    .map(|i| {
                        let mut cell = SearchStackCell::default();
                        if i < 32 {
                            cell.pv.reserve_exact(32);
                        }
                        cell
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .map_err(|_| ())
                    .expect("STACK_LEN cells collected"),
            ),
            acc_stack: UncheckedBoxArray::new(
                (0..ACC_LEN)
                    .map(|_| Accumulator::new())
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
                    .try_into()
                    .map_err(|_| ())
                    .expect("ACC_LEN slots collected"),
            ),
            #[cfg(not(any(feature = "lazy_diff_acc", feature = "hce")))]
            acc_deltas: Box::new([MoveDelta::EMPTY; ACC_LEN]),
            finny: FinnyCache::new(),
            root_index: RootMoveIndex::new(),
        }
    }
}
