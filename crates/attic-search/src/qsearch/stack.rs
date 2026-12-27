//! Fixed-size boxed array with debug-asserted unchecked `usize` indexing for
//! the ply-indexed search and accumulator stacks.

use std::ops::{Deref, DerefMut, Index, IndexMut, RangeFull};

/// Fixed-size boxed array whose `usize` indexing uses `get_unchecked` in
/// release builds (with a `debug_assert!` in debug builds).
#[repr(transparent)]
pub(super) struct UncheckedBoxArray<T, const N: usize>(Box<[T; N]>);

impl<T, const N: usize> UncheckedBoxArray<T, N> {
    pub(super) fn new(inner: Box<[T; N]>) -> Self {
        Self(inner)
    }
}

impl<T, const N: usize> Deref for UncheckedBoxArray<T, N> {
    type Target = [T; N];

    #[inline(always)]
    fn deref(&self) -> &[T; N] {
        &self.0
    }
}

impl<T, const N: usize> DerefMut for UncheckedBoxArray<T, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T; N] {
        &mut self.0
    }
}

impl<T, const N: usize> Index<usize> for UncheckedBoxArray<T, N> {
    type Output = T;

    #[inline(always)]
    fn index(&self, idx: usize) -> &T {
        debug_assert!(idx < N, "UncheckedBoxArray index {idx} out of bounds {N}");
        // SAFETY: search stack indices (`STACK_BASE + ply` with offset `-6..=+2`)
        // and accumulator depth indices (`acc_depth <= MAX_PLY`) stay strictly `< N`.
        unsafe { self.0.get_unchecked(idx) }
    }
}

impl<T, const N: usize> IndexMut<usize> for UncheckedBoxArray<T, N> {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        debug_assert!(idx < N, "UncheckedBoxArray index {idx} out of bounds {N}");
        // SAFETY: same invariant as `Index::index`.
        unsafe { self.0.get_unchecked_mut(idx) }
    }
}

impl<T, const N: usize> Index<RangeFull> for UncheckedBoxArray<T, N> {
    type Output = [T];

    #[inline(always)]
    fn index(&self, _: RangeFull) -> &[T] {
        &self.0[..]
    }
}
