//! Test harness driving the bridge purely through its C ABI.

#![allow(dead_code)]

use std::ffi::{CStr, c_char, c_void};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use artemis_attic::{ArtemisEngineHandle, artemis_attic_create, artemis_attic_destroy, artemis_attic_send};

pub const TIMEOUT: Duration = Duration::from_secs(60);

/// Everything the callbacks observed.
#[derive(Default)]
pub struct Observed {
    pub lines: Vec<String>,
    pub exits: Vec<i32>,
    /// Set after destroy returns; any later callback is a contract violation.
    pub destroyed: bool,
    pub after_destroy: usize,
    /// Lines that broke the callback contract (not NUL-terminated at `len`,
    /// not UTF-8, empty, or containing CR/LF).
    pub malformed: Vec<String>,
}

#[derive(Default)]
pub struct Collector {
    state: Mutex<Observed>,
    changed: Condvar,
}

impl Collector {
    /// Poison-tolerant: a failed assertion on one thread must not turn every
    /// later callback into a panic across `extern "C"` (an abort).
    fn lock(&self) -> MutexGuard<'_, Observed> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

unsafe extern "C" fn on_output(user_data: *mut c_void, line: *const c_char, len: usize) {
    // SAFETY: user_data is the `Collector` owned by the `Engine` below, which
    // outlives every callback (destroy joins before it is dropped).
    let collector = unsafe { &*(user_data as *const Collector) };
    // SAFETY: the bridge passes `len` bytes followed by a NUL.
    let bytes = unsafe { std::slice::from_raw_parts(line.cast::<u8>(), len) };
    // Never panic here: unwinding out of `extern "C"` aborts the test binary.
    // Contract violations are recorded and asserted on in `destroy`.
    // SAFETY: as above, NUL-terminated.
    let terminated = unsafe { CStr::from_ptr(line) }.to_bytes() == bytes;
    let text = String::from_utf8_lossy(bytes).into_owned();
    let well_formed =
        terminated && std::str::from_utf8(bytes).is_ok() && !text.is_empty() && !text.contains(['\n', '\r']);
    let mut state = collector.lock();
    if !well_formed {
        state.malformed.push(text.clone());
    }
    if state.destroyed {
        state.after_destroy += 1;
    }
    state.lines.push(text);
    collector.changed.notify_all();
}

unsafe extern "C" fn on_exit(user_data: *mut c_void, code: i32) {
    // SAFETY: as for `on_output`.
    let collector = unsafe { &*(user_data as *const Collector) };
    let mut state = collector.lock();
    if state.destroyed {
        state.after_destroy += 1;
    }
    state.exits.push(code);
    collector.changed.notify_all();
}

/// An engine handle plus the collector its callbacks write into.
pub struct Engine {
    handle: *mut ArtemisEngineHandle,
    collector: Box<Collector>,
}

impl Engine {
    pub fn create(threads: u32) -> Self {
        let collector = Box::<Collector>::default();
        let user_data = &*collector as *const Collector as *mut c_void;
        // SAFETY: callbacks and user_data outlive the handle (see `destroy`).
        let handle = unsafe { artemis_attic_create(threads, Some(on_output), Some(on_exit), user_data) };
        assert!(!handle.is_null(), "artemis_attic_create returned NULL");
        Self { handle, collector }
    }

    pub fn raw(&self) -> *mut ArtemisEngineHandle {
        self.handle
    }

    pub fn send_bytes(&self, bytes: &[u8]) -> i32 {
        // SAFETY: live handle, `bytes` readable for its length.
        unsafe { artemis_attic_send(self.handle, bytes.as_ptr().cast(), bytes.len()) }
    }

    pub fn send(&self, command: &str) {
        assert_eq!(self.send_bytes(command.as_bytes()), 0, "send {command:?}");
    }

    /// Wait until some line satisfies `pred`; returns it.
    pub fn wait_line(&self, pred: impl Fn(&str) -> bool) -> String {
        let deadline = Instant::now() + TIMEOUT;
        let mut state = self.collector.lock();
        loop {
            if let Some(line) = state.lines.iter().find(|l| pred(l)) {
                return line.clone();
            }
            let left = deadline.checked_duration_since(Instant::now()).expect("timed out waiting for engine line");
            state = self.collector.changed.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    pub fn wait_exact(&self, expected: &str) -> String {
        self.wait_line(|l| l == expected)
    }

    /// Wait for the single `on_exit` call.
    pub fn wait_exit(&self) -> i32 {
        let deadline = Instant::now() + TIMEOUT;
        let mut state = self.collector.lock();
        while state.exits.is_empty() {
            let left = deadline.checked_duration_since(Instant::now()).expect("timed out waiting for on_exit");
            state = self.collector.changed.wait_timeout(state, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        state.exits[0]
    }

    pub fn lines(&self) -> Vec<String> {
        self.collector.lock().lines.clone()
    }

    pub fn clear_lines(&self) {
        self.collector.lock().lines.clear();
    }

    /// Destroy the handle and return what was observed, after checking that no
    /// callback fires once destroy has returned.
    pub fn destroy(mut self) -> Observed {
        let handle = std::mem::replace(&mut self.handle, std::ptr::null_mut());
        // SAFETY: the live handle, used by nobody else.
        unsafe { artemis_attic_destroy(handle) };
        self.collector.lock().destroyed = true;
        std::thread::sleep(Duration::from_millis(50));
        let observed = std::mem::take(&mut *self.collector.lock());
        assert!(observed.malformed.is_empty(), "malformed callback lines: {:?}", observed.malformed);
        observed
    }

    /// The USI handshake up to `readyok` with a small hash.
    pub fn handshake(&self, threads: u32) {
        self.send("usi");
        self.wait_exact("usiok");
        self.send("setoption name USI_Hash value 16");
        self.send(&format!("setoption name Threads value {threads}"));
        self.send("isready");
        self.wait_exact("readyok");
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: still the live handle.
            unsafe { artemis_attic_destroy(self.handle) };
        }
    }
}
