//! YaneuraOu `#YANEURAOU-DB2016 1.00` text book → `.ybb` conversion, streamed
//! straight out of a ZIP or 7z archive, or from a raw `.db` file.
//!
//! An archived `.db` never touches disk: the archive entry is decompressed as a
//! stream and parsed line by line into a bounded in-memory buffer (~16 MiB),
//! which is sorted by packed key, merged per position, and spilled to a run
//! file in the scratch directory. A k-way merge of the runs then writes the
//! `.ybb` index straight into the output and the move records into one scratch
//! file, which is appended to the output last.
//!
//! Phases reported to the progress callback: 1 parse, 2 merge, 3 finalize.
//!
//! A raw Apery `book.bin` is not converted but wrapped; see [`apery`].

mod apery;
mod archive;
mod merge;
mod parse;
mod progress;
mod record;
mod runs;

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

pub use progress::{ArtemisBookProgressCallback, Phase, Progress};
pub use record::{BookMove, merge_moves};

/// What the input file is: an archive holding a text book, or a bare book.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveFormat {
    /// ZIP, stored or deflate, holding `user_book1.db`, `standard_book.db`,
    /// `yaneura_book1.db` or `yaneura_book3.db` (preferred in that order).
    Zip,
    /// 7z, LZMA (LZMA1) or LZMA2, holding `user_book1.db`.
    SevenZip,
    /// An uncompressed Apery `book.bin`, not an archive at all.
    AperyBook,
    /// An uncompressed YaneuraOu DB2016 text book, not an archive either.
    YaneuraOuDb,
}

impl ArchiveFormat {
    /// The ABI's `format` argument: `1` ZIP, `2` 7z, `3` Apery `book.bin`,
    /// `4` raw YaneuraOu DB2016 `.db`.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            1 => Some(ArchiveFormat::Zip),
            2 => Some(ArchiveFormat::SevenZip),
            3 => Some(ArchiveFormat::AperyBook),
            4 => Some(ArchiveFormat::YaneuraOuDb),
            _ => None,
        }
    }
}

/// Why a conversion stopped. [`code`](Self::code) is the ABI return value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvertError {
    /// The progress callback asked to stop (`1`).
    Cancelled,
    /// Bad arguments, a corrupt or unsupported archive, a missing book entry or
    /// DB2016 header, or a book without one usable position (`2`).
    Invalid,
    /// An operating-system I/O failure reading the archive or writing the
    /// scratch / output files (`3`).
    Io,
}

impl ConvertError {
    pub fn code(self) -> i32 {
        match self {
            ConvertError::Cancelled => 1,
            ConvertError::Invalid => 2,
            ConvertError::Io => 3,
        }
    }

    /// An error writing or reading our own scratch / output files.
    pub(crate) fn local(_: io::Error) -> Self {
        ConvertError::Io
    }

    /// An error surfaced while reading the archive: an OS-level failure is
    /// I/O, anything else (bad CRC, corrupt stream, truncation) is invalid data.
    pub(crate) fn archive(e: &io::Error) -> Self {
        if e.raw_os_error().is_some() { ConvertError::Io } else { ConvertError::Invalid }
    }
}

/// Tunables; the defaults are what the C ABI uses.
#[derive(Clone, Copy, Debug)]
pub struct ConvertOptions {
    /// In-memory run buffer budget in bytes before a sorted run is spilled.
    pub run_budget_bytes: usize,
    /// Maximum runs merged at once (open files); more runs merge in passes.
    pub max_fan_in: usize,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions { run_budget_bytes: 16 << 20, max_fan_in: 64 }
    }
}

/// Counts from one conversion, for tests and diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConversionStats {
    /// Uncompressed `.db` bytes parsed.
    pub bytes_parsed: u64,
    /// `sfen` lines accepted with at least one usable move.
    pub positions: u64,
    /// `sfen` lines rejected (malformed, illegal piece counts) or left without moves.
    pub skipped_positions: u64,
    /// Move lines accepted.
    pub moves: u64,
    /// Move lines rejected (malformed, orphaned, or under a rejected position).
    pub skipped_moves: u64,
    /// Lines over the length limit, dropped whole.
    pub overlong_lines: u64,
    /// Sorted runs spilled to scratch.
    pub runs: u64,
    /// Unique positions written to the `.ybb`.
    pub records: u64,
    /// Move records written to the `.ybb` after merging duplicates.
    pub written_moves: u64,
}

/// Convert the text book in (or at) `archive_path` to a `.ybb` at
/// `output_path`, using `scratch_directory` (which must exist) for run files.
///
/// Scratch files this call creates are removed before it returns; on any
/// error the partial output is removed too. An [`ArchiveFormat::AperyBook`] is
/// wrapped by [`apery::wrap_book`] instead, without scratch files.
pub fn convert_book_archive(
    archive_path: &Path,
    format: ArchiveFormat,
    scratch_directory: &Path,
    output_path: &Path,
    options: ConvertOptions,
    progress: &Progress,
) -> Result<ConversionStats, ConvertError> {
    if format == ArchiveFormat::AperyBook {
        return apery::wrap_book(archive_path, output_path, progress);
    }
    let mut stats = ConversionStats::default();
    let mut runs = runs::RunWriter::new(scratch_directory, options.run_budget_bytes);
    archive::with_book_entry(archive_path, format, &mut |reader, total| {
        parse::parse_db(reader, total, &mut runs, progress, &mut stats)
    })?;
    let runs = runs.finish()?;
    stats.runs = runs.len() as u64;
    if runs.is_empty() {
        return Err(ConvertError::Invalid);
    }

    let mut output = OutputGuard::create(output_path)?;
    let (records, moves) = merge::write_ybb(runs, scratch_directory, &mut output.file, options.max_fan_in, progress)?;
    stats.records = records;
    stats.written_moves = moves;
    output.commit();
    Ok(stats)
}

/// The output file, removed on drop unless committed.
struct OutputGuard {
    path: PathBuf,
    file: File,
    committed: bool,
}

impl OutputGuard {
    fn create(path: &Path) -> Result<Self, ConvertError> {
        let file = File::create(path).map_err(ConvertError::local)?;
        Ok(OutputGuard { path: path.to_path_buf(), file, committed: false })
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for OutputGuard {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
