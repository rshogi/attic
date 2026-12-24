//! The engine handle: one `UsiDriver` thread per handle, fed by a command
//! channel and reporting through the host callbacks.

use std::io::BufReader;
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, Once};
use std::thread::{self, JoinHandle};

use attic_protocol::UsiDriver;

use crate::channel_io::{
    ArtemisExitCallback, ArtemisOutputCallback, CallbackWriter, ChannelReader, OutputSink, OutputSlot, UserData,
    lock_slot,
};

/// `ARTEMIS_ATTIC_MAX_COMMAND_BYTES`.
pub const MAX_COMMAND_BYTES: usize = 65_536;

/// Exit code reported when `UsiDriver::run` ends with an error (an embedded
/// critical error or an I/O failure).
pub const EXIT_FAILURE: i32 = 1;

/// Why [`EngineHandle::send`] rejected a command; maps 1:1 onto the C codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SendError {
    /// The handle is closed (driver exited or destroy in progress): `-1`.
    Closed,
    /// Invalid UTF-8, or an embedded NUL / CR / LF: `-2`.
    Invalid,
    /// Longer than [`MAX_COMMAND_BYTES`]: `-3`.
    TooLong,
}

impl SendError {
    pub fn code(self) -> i32 {
        match self {
            Self::Closed => -1,
            Self::Invalid => -2,
            Self::TooLong => -3,
        }
    }
}

/// The opaque `ArtemisEngineHandle`.
pub struct EngineHandle {
    /// `None` once destroy has closed the channel.
    commands: Mutex<Option<Sender<Vec<u8>>>>,
    driver: Option<JoinHandle<()>>,
    slot: OutputSlot,
}

static PANIC_HOOK: Once = Once::new();

/// Install a process-wide (per-dylib) panic hook, once, that records where a
/// panic happened before `panic = "abort"` takes the process down.
pub fn install_panic_hook() {
    PANIC_HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let thread = thread::current();
            let name = thread.name().unwrap_or("<unnamed>");
            let location = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
            let message = info
                .payload()
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
                .unwrap_or("<non-string panic payload>");
            eprintln!("[artemis_attic] panic on thread '{name}' at {location}: {message}");
            previous(info);
        }));
    });
}

/// Validate one command line without copying it.
pub fn validate_command(bytes: &[u8]) -> Result<&str, SendError> {
    if bytes.len() > MAX_COMMAND_BYTES {
        return Err(SendError::TooLong);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| SendError::Invalid)?;
    if text.bytes().any(|b| matches!(b, b'\0' | b'\r' | b'\n')) {
        return Err(SendError::Invalid);
    }
    Ok(text)
}

impl EngineHandle {
    /// Spawn the driver thread. `None` if the OS refuses a new thread.
    pub fn spawn(
        initial_threads: u32,
        on_output: ArtemisOutputCallback,
        on_exit: Option<ArtemisExitCallback>,
        user_data: UserData,
    ) -> Option<Self> {
        install_panic_hook();
        let slot: OutputSlot = Arc::new(Mutex::new(Some(OutputSink { callback: on_output, user_data })));
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let threads = usize::try_from(initial_threads).unwrap_or(usize::MAX).max(1);
        let writer_slot = Arc::clone(&slot);
        let driver = thread::Builder::new()
            .name("artemis-attic-usi".to_string())
            .spawn(move || {
                let code = run_driver(rx, writer_slot, threads);
                if let Some(on_exit) = on_exit {
                    // SAFETY: the host keeps `on_exit` and `user_data` valid
                    // until `artemis_attic_destroy` returns, and destroy joins
                    // this thread before returning.
                    unsafe { on_exit(user_data.as_ptr(), code) };
                }
            })
            .ok()?;
        Some(Self { commands: Mutex::new(Some(tx)), driver: Some(driver), slot })
    }

    /// Queue one validated command line (a `\n` is appended).
    pub fn send(&self, bytes: &[u8]) -> Result<(), SendError> {
        let text = validate_command(bytes)?;
        let mut line = Vec::with_capacity(text.len() + 1);
        line.extend_from_slice(text.as_bytes());
        line.push(b'\n');
        let guard = self.commands.lock().unwrap_or_else(|e| e.into_inner());
        let sender = guard.as_ref().ok_or(SendError::Closed)?;
        // Fails once the driver has exited and dropped its receiver.
        sender.send(line).map_err(|_| SendError::Closed)
    }

    /// Stop any search, quit, close the channel, join the driver (which joins
    /// every search worker), then clear the callback slot.
    pub fn shutdown(&mut self) {
        let sender = self.commands.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(sender) = sender {
            let _ = sender.send(b"stop\n".to_vec());
            let _ = sender.send(b"quit\n".to_vec());
            // Dropping the last sender turns any remaining read into EOF.
        }
        if let Some(driver) = self.driver.take() {
            let _ = driver.join();
        }
        *lock_slot(&self.slot) = None;
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Body of the driver thread. `UsiDriver::run` consumes the driver, so its
/// `Drop` (under `embedded`) joins any still-running search before this
/// returns, whether `run` ended in `quit`, EOF, or an error.
fn run_driver(rx: mpsc::Receiver<Vec<u8>>, slot: OutputSlot, threads: usize) -> i32 {
    let reader = BufReader::new(ChannelReader::new(rx));
    let writer = Arc::new(Mutex::new(CallbackWriter::new(slot)));
    match UsiDriver::with_initial_threads(reader, writer, threads).run() {
        Ok(()) => 0,
        Err(error) => {
            eprintln!("[artemis_attic] usi driver ended: {error}");
            EXIT_FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_codes() {
        assert_eq!(validate_command(b"usi"), Ok("usi"));
        assert_eq!(validate_command(b""), Ok(""));
        assert_eq!(validate_command(&[0xff, 0xfe]), Err(SendError::Invalid));
        assert_eq!(validate_command(b"usi\n"), Err(SendError::Invalid));
        assert_eq!(validate_command(b"usi\r"), Err(SendError::Invalid));
        assert_eq!(validate_command(b"us\0i"), Err(SendError::Invalid));
        assert_eq!(validate_command(&vec![b'a'; MAX_COMMAND_BYTES]).map(str::len), Ok(MAX_COMMAND_BYTES));
        assert_eq!(validate_command(&vec![b'a'; MAX_COMMAND_BYTES + 1]), Err(SendError::TooLong));
        assert_eq!(SendError::Closed.code(), -1);
        assert_eq!(SendError::Invalid.code(), -2);
        assert_eq!(SendError::TooLong.code(), -3);
    }
}
