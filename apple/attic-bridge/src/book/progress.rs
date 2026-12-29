//! The host's synchronous progress / cancellation callback.

use std::ffi::c_void;

use super::ConvertError;

/// `ArtemisBookProgressCallback` from `artemis_attic.h`: returns nonzero to cancel.
pub type ArtemisBookProgressCallback =
    unsafe extern "C" fn(context: *mut c_void, phase: u32, done: u64, total: u64) -> i32;

/// Conversion phase, as passed to the callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Phase {
    Parse = 1,
    Merge = 2,
    Finalize = 3,
}

/// Wraps an optional callback and its context. Invoked only on the converting
/// thread, synchronously.
pub struct Progress {
    callback: Option<ArtemisBookProgressCallback>,
    context: *mut c_void,
}

impl Progress {
    /// No callback: progress is not reported and conversion cannot be cancelled.
    pub fn none() -> Self {
        Progress { callback: None, context: std::ptr::null_mut() }
    }

    /// # Safety
    /// `callback` must be safe to call with `context` on this thread for as
    /// long as the conversion runs.
    pub unsafe fn new(callback: Option<ArtemisBookProgressCallback>, context: *mut c_void) -> Self {
        Progress { callback, context }
    }

    /// Report `done` of `total` for `phase` (`done` clamped to `total`);
    /// `Err(Cancelled)` if the host asked to stop.
    pub fn report(&self, phase: Phase, done: u64, total: u64) -> Result<(), ConvertError> {
        let Some(callback) = self.callback else {
            return Ok(());
        };
        // SAFETY: guaranteed by the constructor's contract.
        let verdict = unsafe { callback(self.context, phase as u32, done.min(total), total) };
        if verdict == 0 { Ok(()) } else { Err(ConvertError::Cancelled) }
    }
}

/// Throttles reports to one per `stride` units of progress.
pub struct Meter<'a> {
    progress: &'a Progress,
    phase: Phase,
    total: u64,
    done: u64,
    next: u64,
    stride: u64,
}

impl<'a> Meter<'a> {
    /// Starts the phase with a `(0, total)` report.
    pub fn start(progress: &'a Progress, phase: Phase, total: u64, stride: u64) -> Result<Self, ConvertError> {
        progress.report(phase, 0, total)?;
        Ok(Meter { progress, phase, total, done: 0, next: stride, stride: stride.max(1) })
    }

    pub fn done(&self) -> u64 {
        self.done
    }

    /// Advance by `delta`, reporting once per stride.
    pub fn advance(&mut self, delta: u64) -> Result<(), ConvertError> {
        self.done = self.done.saturating_add(delta);
        if self.done >= self.next {
            self.next = self.done.saturating_add(self.stride);
            self.progress.report(self.phase, self.done, self.total.max(self.done))?;
        }
        Ok(())
    }

    /// A final `(total, total)` report; `total` grows to `done` if the
    /// estimate was short.
    pub fn finish(self) -> Result<(), ConvertError> {
        let total = self.total.max(self.done);
        self.progress.report(self.phase, total, total)
    }
}
