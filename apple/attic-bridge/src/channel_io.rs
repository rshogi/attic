//! Per-handle I/O adapters between the C ABI and `UsiDriver`.
//!
//! * [`ChannelReader`] feeds the driver one queued command line at a time from
//!   an `mpsc` channel; once every sender is dropped it reports EOF, which the
//!   driver treats as `quit`.
//! * [`CallbackWriter`] line-buffers the driver's output and hands each
//!   complete, non-empty line to the host's [`ArtemisOutputCallback`]. The
//!   driver already serialises every write through its own `Arc<Mutex<W>>`, and
//!   the callback runs while the [`OutputSlot`] lock is held too, so lines are
//!   delivered in exact order and a cleared slot can never be called again.

use std::ffi::{c_char, c_void};
use std::io::{self, Read, Write};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, MutexGuard};

/// `ArtemisOutputCallback` from `artemis_attic.h`.
pub type ArtemisOutputCallback =
    unsafe extern "C" fn(user_data: *mut c_void, line_utf8: *const c_char, line_len: usize);

/// `ArtemisExitCallback` from `artemis_attic.h`.
pub type ArtemisExitCallback = unsafe extern "C" fn(user_data: *mut c_void, exit_code: i32);

/// The host's opaque `user_data`, carried across threads as an address. The
/// header contract makes the host responsible for its thread safety.
#[derive(Clone, Copy, Debug)]
pub struct UserData(usize);

impl UserData {
    pub fn new(ptr: *mut c_void) -> Self {
        Self(ptr as usize)
    }

    pub fn as_ptr(self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

/// The output callback together with its `user_data`.
#[derive(Clone, Copy)]
pub struct OutputSink {
    pub callback: ArtemisOutputCallback,
    pub user_data: UserData,
}

/// The shared, clearable output target. `None` once the handle is destroyed.
pub type OutputSlot = Arc<Mutex<Option<OutputSink>>>;

/// Lock a slot, recovering from poisoning (a panicking test callback must not
/// wedge teardown).
pub fn lock_slot(slot: &OutputSlot) -> MutexGuard<'_, Option<OutputSink>> {
    slot.lock().unwrap_or_else(|e| e.into_inner())
}

/// Blocking command source for `UsiDriver`. Wrap in a `BufReader`.
pub struct ChannelReader {
    rx: Receiver<Vec<u8>>,
    current: io::Cursor<Vec<u8>>,
}

impl ChannelReader {
    pub fn new(rx: Receiver<Vec<u8>>) -> Self {
        Self { rx, current: io::Cursor::new(Vec::new()) }
    }
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.current.read(out)?;
            if n != 0 {
                return Ok(n);
            }
            match self.rx.recv() {
                Ok(chunk) => self.current = io::Cursor::new(chunk),
                // Every sender dropped: EOF.
                Err(_) => return Ok(0),
            }
        }
    }
}

/// Line-buffering writer that forwards complete lines to the host callback.
pub struct CallbackWriter {
    slot: OutputSlot,
    pending: Vec<u8>,
}

impl CallbackWriter {
    pub fn new(slot: OutputSlot) -> Self {
        Self { slot, pending: Vec::with_capacity(256) }
    }

    fn emit(&self, line: &[u8]) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        // `isready` keep-alives and the reference's trailing blank lines carry
        // no information.
        if line.is_empty() {
            return;
        }
        let mut owned = Vec::with_capacity(line.len() + 1);
        owned.extend_from_slice(line);
        // NUL-terminate for C consumers; `line_len` excludes it.
        owned.push(0);
        let guard = lock_slot(&self.slot);
        if let Some(sink) = *guard {
            // SAFETY: the host guarantees `callback` is valid for the handle's
            // lifetime; the slot is cleared before the handle is freed, and the
            // lock held here keeps that clear from racing this call.
            unsafe { (sink.callback)(sink.user_data.as_ptr(), owned.as_ptr().cast(), line.len()) };
        }
    }
}

impl Write for CallbackWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut rest = buf;
        while let Some(pos) = rest.iter().position(|&b| b == b'\n') {
            if self.pending.is_empty() {
                self.emit(&rest[..pos]);
            } else {
                self.pending.extend_from_slice(&rest[..pos]);
                let line = std::mem::take(&mut self.pending);
                self.emit(&line);
                self.pending = line;
                self.pending.clear();
            }
            rest = &rest[pos + 1..];
        }
        self.pending.extend_from_slice(rest);
        Ok(buf.len())
    }

    /// Partial lines stay buffered: the host only ever sees complete lines.
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::sync::mpsc;

    unsafe extern "C" fn collect(user_data: *mut c_void, line: *const c_char, len: usize) {
        // SAFETY: tests pass a `Mutex<Vec<String>>` as user_data.
        let lines = unsafe { &*(user_data as *const Mutex<Vec<String>>) };
        // SAFETY: `emit` passes a NUL-terminated buffer of `len` bytes.
        let text = unsafe { CStr::from_ptr(line) }.to_str().unwrap().to_string();
        assert_eq!(text.len(), len);
        lines.lock().unwrap().push(text);
    }

    fn writer_for(lines: &Mutex<Vec<String>>) -> (CallbackWriter, OutputSlot) {
        let sink = OutputSink {
            callback: collect,
            user_data: UserData::new(lines as *const Mutex<Vec<String>> as *mut c_void),
        };
        let slot: OutputSlot = Arc::new(Mutex::new(Some(sink)));
        (CallbackWriter::new(Arc::clone(&slot)), slot)
    }

    #[test]
    fn writer_splits_lines_strips_crlf_and_drops_blank_lines() {
        let lines = Mutex::new(Vec::new());
        let (mut w, _slot) = writer_for(&lines);
        w.write_all(b"id name attic\r\nusi").unwrap();
        w.write_all(b"ok\n\n\r\n").unwrap();
        w.write_all(b"info string a\ninfo string b\npartial").unwrap();
        w.flush().unwrap();
        assert_eq!(*lines.lock().unwrap(), ["id name attic", "usiok", "info string a", "info string b"]);
    }

    #[test]
    fn cleared_slot_suppresses_callbacks() {
        let lines = Mutex::new(Vec::new());
        let (mut w, slot) = writer_for(&lines);
        w.write_all(b"before\n").unwrap();
        *lock_slot(&slot) = None;
        w.write_all(b"after\n").unwrap();
        assert_eq!(*lines.lock().unwrap(), ["before"]);
    }

    #[test]
    fn reader_concatenates_chunks_and_reports_eof_when_senders_drop() {
        let (tx, rx) = mpsc::channel();
        tx.send(b"usi\n".to_vec()).unwrap();
        tx.send(b"isready\n".to_vec()).unwrap();
        drop(tx);
        let mut out = String::new();
        ChannelReader::new(rx).read_to_string(&mut out).unwrap();
        assert_eq!(out, "usi\nisready\n");
    }
}
