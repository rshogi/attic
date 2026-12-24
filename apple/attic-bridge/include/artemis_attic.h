#ifndef ARTEMIS_ATTIC_H
#define ARTEMIS_ATTIC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARTEMIS_ATTIC_ABI_VERSION 2u
#define ARTEMIS_ATTIC_MAX_COMMAND_BYTES 65536u

typedef struct ArtemisEngineHandle ArtemisEngineHandle;

/// Invoked synchronously under the driver's output mutex for each complete,
/// newline-stripped UTF-8 USI line. Guarantees strict output ordering across
/// driver, search coordinator, and KeepAlive threads.
/// Implementations MUST NOT block, call back into artemis_attic_*, or hop
/// synchronously onto MainActor. `line_utf8` is valid only for this call.
typedef void (*ArtemisOutputCallback)(
    void * _Nullable user_data,
    const char * _Nonnull line_utf8,
    size_t line_len
);

/// Invoked once when the UsiDriver thread exits cleanly (`exit_code == 0`) or
/// terminates on an embedded critical/I/O error (`exit_code != 0`).
/// Do NOT release `user_data` inside `on_exit`; release only after
/// `artemis_attic_destroy` returns.
/// Non-reentrant: `on_exit` runs on the driver thread, so it MUST NOT call
/// `artemis_attic_send` or `artemis_attic_destroy` (destroy would join the
/// calling thread and deadlock); signal another thread instead.
typedef void (*ArtemisExitCallback)(
    void * _Nullable user_data,
    int32_t exit_code
);

uint32_t artemis_attic_abi_version(void);
const char * _Nonnull artemis_attic_arch_id(void);

/// Spawns a UsiDriver thread configured with `initial_threads` (>= 1) so
/// search histories start sized to the target thread count. Returns NULL on error.
ArtemisEngineHandle * _Nullable artemis_attic_create(
    uint32_t initial_threads,
    ArtemisOutputCallback _Nonnull on_output,
    ArtemisExitCallback _Nullable on_exit,
    void * _Nullable user_data
);

/// Enqueues one USI command line (newline appended automatically).
/// Rejects NULL/closed (-1), invalid UTF-8 or embedded NUL/CR/LF (-2),
/// or command_len > ARTEMIS_ATTIC_MAX_COMMAND_BYTES (-3).
/// Thread-safe and non-blocking.
int32_t artemis_attic_send(
    ArtemisEngineHandle * _Nonnull handle,
    const char * _Nonnull command_utf8,
    size_t command_len
);

/// Sends "stop" + "quit", closes the command channel, joins the driver thread
/// (joining all search workers), clears the callback slot under lock, and frees
/// the handle. Blocking — MUST run off MainActor and off the Swift cooperative pool.
///
/// Exclusive ownership: the caller must own `handle` exclusively. `destroy` MUST NOT
/// race with any `artemis_attic_send` on the same handle or with another `destroy`
/// (the handle is freed; any concurrent or later use is a use-after-free), so callers
/// must quiesce and serialize every sender before destroying, and call it exactly once.
/// MUST NEVER be called from inside `on_output` or `on_exit` (it joins the thread that
/// runs those callbacks and would deadlock).
void artemis_attic_destroy(ArtemisEngineHandle * _Nullable handle);

/// `format` values for `artemis_attic_convert_book_archive`.
#define ARTEMIS_BOOK_ARCHIVE_ZIP 1u
#define ARTEMIS_BOOK_ARCHIVE_7Z 2u
/// A raw Apery `book.bin`, not an archive.
#define ARTEMIS_BOOK_APERY 3u
/// A raw YaneuraOu `#YANEURAOU-DB2016 1.00` text book (`.db`), not an archive.
#define ARTEMIS_BOOK_YANEURAOU_DB 4u

/// Phases reported to `ArtemisBookProgressCallback`.
#define ARTEMIS_BOOK_PHASE_PARSE 1u
#define ARTEMIS_BOOK_PHASE_MERGE 2u
#define ARTEMIS_BOOK_PHASE_FINALIZE 3u

/// Return codes of `artemis_attic_convert_book_archive`.
#define ARTEMIS_BOOK_OK 0
#define ARTEMIS_BOOK_CANCELLED 1
#define ARTEMIS_BOOK_INVALID 2
#define ARTEMIS_BOOK_IO 3

/// Invoked synchronously on the converting thread with `done` of `total`
/// units of `phase` (`done <= total`; `total` may grow within a phase).
/// Return nonzero to cancel; the conversion then returns
/// `ARTEMIS_BOOK_CANCELLED` promptly. MUST NOT call back into artemis_attic_*.
typedef int32_t (*ArtemisBookProgressCallback)(
    void * _Nullable context,
    uint32_t phase,
    uint64_t done,
    uint64_t total
);

/// Converts the YaneuraOu `#YANEURAOU-DB2016 1.00` text book inside a ZIP
/// (`ARTEMIS_BOOK_ARCHIVE_ZIP`, deflate) or 7z (`ARTEMIS_BOOK_ARCHIVE_7Z`,
/// LZMA) archive into a `.ybb` binary book (v1, flags 1: per-move depth) at
/// `output_path`, streaming: the `.db` is never extracted to disk. The book
/// entry is `user_book1.db`; a ZIP without one may instead hold
/// `standard_book.db`, `yaneura_book1.db` or `yaneura_book3.db` (first match in
/// that order). Sorted run files go to `scratch_directory`, which must
/// already exist; they are removed before return, and the caller owns and
/// removes the directory itself. `output_path` is created or truncated; on
/// failure no partial output is left there.
///
/// With `ARTEMIS_BOOK_YANEURAOU_DB`, `archive_path` is the uncompressed text
/// book itself, converted the same way. It must start with
/// `#YANEURAOU-DB2016`, optionally after a UTF-8 BOM.
///
/// With `ARTEMIS_BOOK_APERY`, `archive_path` is an uncompressed Apery `book.bin`
/// (16-byte records sorted by key). Its records are validated and copied
/// unchanged behind a 32-byte header: "ART-APERY-BOOK1\0", the record count and
/// flags 0, both little-endian u64. Only this framework's engine reads the
/// result; it is loaded like a `.ybb`, so `output_path` must be named
/// `<book>.ybb`. `scratch_directory` must still exist but stays unused, and
/// `ARTEMIS_BOOK_PHASE_MERGE` is not reported.
///
/// Returns `ARTEMIS_BOOK_OK` (0), `ARTEMIS_BOOK_CANCELLED` (1),
/// `ARTEMIS_BOOK_INVALID` (2: bad argument, unsupported/corrupt archive or
/// Apery book, no book entry or DB2016 header, or no usable position) or
/// `ARTEMIS_BOOK_IO` (3).
/// Blocking — MUST run off MainActor and off the Swift cooperative pool.
int32_t artemis_attic_convert_book_archive(
    const char * _Nonnull archive_path,
    uint32_t format,
    const char * _Nonnull scratch_directory,
    const char * _Nonnull output_path,
    ArtemisBookProgressCallback _Nullable callback,
    void * _Nullable context
);

#ifdef __cplusplus
}
#endif

#endif /* ARTEMIS_ATTIC_H */
