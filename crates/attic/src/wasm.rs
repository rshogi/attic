//! The USI driver runs on Emscripten's proxied main pthread. Its input blocks
//! here, leaving the JavaScript event loop free to send stop and other commands.

use std::ffi::{CStr, c_char};
use std::io::{self, Read};
use std::sync::{LazyLock, Mutex, mpsc};

static COMMANDS: LazyLock<(mpsc::Sender<Vec<u8>>, Mutex<mpsc::Receiver<Vec<u8>>>)> =
    LazyLock::new(|| {
        let (send, recv) = mpsc::channel();
        (send, Mutex::new(recv))
    });

/// # Safety
/// Emscripten ccall supplies a valid, nul-terminated string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn attic_command(command: *const c_char) {
    let mut line = unsafe { CStr::from_ptr(command) }.to_bytes().to_vec();
    line.push(b'\n');
    let _ = COMMANDS.0.send(line);
}

#[derive(Default)]
pub(crate) struct CommandReader(io::Cursor<Vec<u8>>);

impl Read for CommandReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let n = self.0.read(out)?;
        if n != 0 {
            return Ok(n);
        }
        let Ok(line) = COMMANDS.1.lock().unwrap().recv() else {
            return Ok(0);
        };
        self.0 = io::Cursor::new(line);
        self.0.read(out)
    }
}
