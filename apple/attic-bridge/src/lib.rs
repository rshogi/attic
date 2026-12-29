//! C ABI embedding the `rshogi/attic` USI engine (see `include/artemis_attic.h`).
//!
//! One build of this crate selects exactly one network shape; each shape ships
//! as its own `<name>.framework`. Only the six
//! `artemis_attic_*` symbols are exported (`artemis_attic.exp`): the engine
//! lifecycle plus [`artemis_attic_convert_book_archive`], the `.db` → `.ybb`
//! opening-book converter ([`book`]).

#![deny(unsafe_op_in_unsafe_fn)]

pub mod book;
mod channel_io;
mod runtime;

use std::ffi::{CStr, OsStr, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

pub use book::ArtemisBookProgressCallback;
pub use channel_io::{ArtemisExitCallback, ArtemisOutputCallback};
pub use runtime::{EngineHandle, MAX_COMMAND_BYTES, SendError};

use channel_io::UserData;

/// Every network shape one build can select; exactly one must be enabled.
#[cfg(not(any(
    feature = "hce_mobility_107_57",
    feature = "nnue_halfkp_256x2_32_32",
    feature = "nnue_halfkp_128x2_32_32",
    feature = "sfnn_halfkahm2_1536_15_32_k3k3",
    feature = "nnue_kp_256x2_32_32",
    feature = "nnue_halfkp_768x2_16_64",
    feature = "nnue_halfkp_1024x2_8_32",
    feature = "nnue_halfkp_512x2_8_64",
    feature = "nnue_halfkpe9_256x2_32_32",
    feature = "sfnn_halfkahm2_threat_1024_15_64_8gp",
    feature = "sfnn_halfkahm2txd_768_15_32_k3k3",
    feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs",
    feature = "sfnn_halfkahm2_1024_15_64_progress8ek",
    feature = "sfnn_ka2_2048_8_64_progress8x",
    feature = "sfnn_ka2_4096_8_64_progress8x",
    feature = "sfnn_halfkahm2_2304_15_64_progress8ek",
    feature = "p2nnue_halfkahm_1024_15_32_opn_kh",
    feature = "sfnn_halfkahm2_threat_1024_32_32_progress8",
    feature = "aonly_1024_i8_progress8",
)))]
compile_error!("select one network shape feature (see `[features]` in Cargo.toml)");

/// `ARTEMIS_ATTIC_ABI_VERSION`.
pub const ABI_VERSION: u32 = 2;

/// The network shape this build was compiled for, NUL-terminated.
#[cfg(feature = "hce_mobility_107_57")]
const ARCH_ID: &CStr = c"hce_mobility_107_57";
#[cfg(feature = "nnue_halfkp_256x2_32_32")]
const ARCH_ID: &CStr = c"nnue_halfkp_256x2_32_32";
#[cfg(feature = "nnue_halfkp_128x2_32_32")]
const ARCH_ID: &CStr = c"nnue_halfkp_128x2_32_32";
#[cfg(feature = "sfnn_halfkahm2_1536_15_32_k3k3")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_1536_15_32_k3k3";
#[cfg(feature = "nnue_kp_256x2_32_32")]
const ARCH_ID: &CStr = c"nnue_kp_256x2_32_32";
#[cfg(feature = "nnue_halfkp_768x2_16_64")]
const ARCH_ID: &CStr = c"nnue_halfkp_768x2_16_64";
#[cfg(feature = "nnue_halfkp_1024x2_8_32")]
const ARCH_ID: &CStr = c"nnue_halfkp_1024x2_8_32";
#[cfg(feature = "nnue_halfkp_512x2_8_64")]
const ARCH_ID: &CStr = c"nnue_halfkp_512x2_8_64";
#[cfg(feature = "nnue_halfkpe9_256x2_32_32")]
const ARCH_ID: &CStr = c"nnue_halfkpe9_256x2_32_32";
#[cfg(feature = "sfnn_halfkahm2_threat_1024_15_64_8gp")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_threat_1024_15_64_8gp";
#[cfg(feature = "sfnn_halfkahm2txd_768_15_32_k3k3")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2txd_768_15_32_k3k3";
#[cfg(feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_1024_15_64_progress8kpabs";
#[cfg(feature = "sfnn_halfkahm2_1024_15_64_progress8ek")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_1024_15_64_progress8ek";
#[cfg(feature = "sfnn_ka2_2048_8_64_progress8x")]
const ARCH_ID: &CStr = c"sfnn_ka2_2048_8_64_progress8x";
#[cfg(feature = "sfnn_ka2_4096_8_64_progress8x")]
const ARCH_ID: &CStr = c"sfnn_ka2_4096_8_64_progress8x";
#[cfg(feature = "sfnn_halfkahm2_2304_15_64_progress8ek")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_2304_15_64_progress8ek";
#[cfg(feature = "p2nnue_halfkahm_1024_15_32_opn_kh")]
const ARCH_ID: &CStr = c"p2nnue_halfkahm_1024_15_32_opn_kh";
#[cfg(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8")]
const ARCH_ID: &CStr = c"sfnn_halfkahm2_threat_1024_32_32_progress8";
#[cfg(feature = "aonly_1024_i8_progress8")]
const ARCH_ID: &CStr = c"aonly_1024_i8_progress8";

/// Opaque `ArtemisEngineHandle *` as seen from C.
pub type ArtemisEngineHandle = EngineHandle;

#[unsafe(no_mangle)]
pub extern "C" fn artemis_attic_abi_version() -> u32 {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn artemis_attic_arch_id() -> *const c_char {
    ARCH_ID.as_ptr()
}

/// Spawn a `UsiDriver` thread sized to `initial_threads` (clamped to `>= 1`).
/// Returns NULL if `on_output` is NULL or the thread cannot be spawned.
///
/// # Safety
/// `on_output`, `on_exit` and `user_data` must stay valid until
/// [`artemis_attic_destroy`] returns for the returned handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn artemis_attic_create(
    initial_threads: u32,
    on_output: Option<ArtemisOutputCallback>,
    on_exit: Option<ArtemisExitCallback>,
    user_data: *mut c_void,
) -> *mut ArtemisEngineHandle {
    let Some(on_output) = on_output else {
        return std::ptr::null_mut();
    };
    match EngineHandle::spawn(initial_threads, on_output, on_exit, UserData::new(user_data)) {
        Some(handle) => Box::into_raw(Box::new(handle)),
        None => std::ptr::null_mut(),
    }
}

/// Queue one USI command (a newline is appended). Returns `0`, or `-1`
/// (NULL / closed), `-2` (invalid UTF-8 or embedded NUL/CR/LF), `-3`
/// (`command_len > ARTEMIS_ATTIC_MAX_COMMAND_BYTES`).
///
/// # Safety
/// `handle` must be NULL or a live handle from [`artemis_attic_create`] not yet
/// passed to [`artemis_attic_destroy`]; `command_utf8` must be NULL or point to
/// `command_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn artemis_attic_send(
    handle: *const ArtemisEngineHandle,
    command_utf8: *const c_char,
    command_len: usize,
) -> i32 {
    if handle.is_null() || command_utf8.is_null() {
        return SendError::Closed.code();
    }
    // Checked before the bytes are touched, so a bogus length is never read.
    if command_len > MAX_COMMAND_BYTES {
        return SendError::TooLong.code();
    }
    // SAFETY: non-null and live per the contract above.
    let handle = unsafe { &*handle };
    // SAFETY: the caller guarantees `command_len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(command_utf8.cast::<u8>(), command_len) };
    match handle.send(bytes) {
        Ok(()) => 0,
        Err(error) => error.code(),
    }
}

/// Send `stop` + `quit`, close the channel, join the driver thread (and with
/// it every search worker), clear the callback slot and free the handle.
/// Blocking. NULL is a no-op.
///
/// # Safety
/// `handle` must be NULL or a live handle from [`artemis_attic_create`], and
/// no other thread may use it concurrently or afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn artemis_attic_destroy(handle: *mut ArtemisEngineHandle) {
    if handle.is_null() {
        return;
    }
    // SAFETY: ownership returns from the `Box::into_raw` in `create`.
    let mut handle = unsafe { Box::from_raw(handle) };
    handle.shutdown();
    drop(handle);
}

/// Convert the text book inside a ZIP (`format == 1`) or 7z (`format == 2`)
/// archive, or a raw YaneuraOu DB2016 `.db` (`format == 4`), into a `.ybb`
/// opening book at `output_path`, or wrap a raw Apery `book.bin`
/// (`format == 3`) for the engine's native lookup.
///
/// `scratch_directory` must be an existing directory; the run files created in
/// it are removed before returning (the host owns the directory itself). On
/// any failure `output_path` is removed. `callback`, if non-NULL, is invoked
/// synchronously on this thread with `(context, phase, done, total)` — phase
/// `1` parse, `2` merge, `3` finalize — and cancels with a nonzero return.
///
/// Returns `0` ok, `1` cancelled, `2` invalid argument / archive / book,
/// `3` I/O error. Blocking: run it off the main thread.
///
/// # Safety
/// The three paths must be NULL or NUL-terminated strings, and `callback`
/// must be safe to call with `context` for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn artemis_attic_convert_book_archive(
    archive_path: *const c_char,
    format: u32,
    scratch_directory: *const c_char,
    output_path: *const c_char,
    callback: Option<ArtemisBookProgressCallback>,
    context: *mut c_void,
) -> i32 {
    // SAFETY: NULL or NUL-terminated, per the contract above.
    let (archive, scratch, output) = unsafe { (c_path(archive_path), c_path(scratch_directory), c_path(output_path)) };
    let (Some(archive), Some(scratch), Some(output), Some(format)) =
        (archive, scratch, output, book::ArchiveFormat::from_code(format))
    else {
        return book::ConvertError::Invalid.code();
    };
    if !scratch.is_dir() {
        return book::ConvertError::Invalid.code();
    }
    // SAFETY: forwarded from the caller's contract.
    let progress = unsafe { book::Progress::new(callback, context) };
    let run =
        || book::convert_book_archive(archive, format, scratch, output, book::ConvertOptions::default(), &progress);
    // Release builds abort on panic; this only shields unwinding test builds.
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(_)) => 0,
        Ok(Err(error)) => error.code(),
        Err(_) => book::ConvertError::Invalid.code(),
    }
}

/// A non-empty path from a NUL-terminated C string.
///
/// # Safety
/// `ptr` must be NULL or point to a NUL-terminated string valid for `'a`.
unsafe fn c_path<'a>(ptr: *const c_char) -> Option<&'a Path> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: per the contract above.
    let bytes = unsafe { CStr::from_ptr(ptr) }.to_bytes();
    (!bytes.is_empty()).then(|| Path::new(OsStr::from_bytes(bytes)))
}
