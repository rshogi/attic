//! Locate the text book in a ZIP or 7z archive and hand its decompressed
//! stream to a consumer, without extracting anything to disk. A raw `.db` file
//! is streamed as is.

use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use sevenz_rust2::{ArchiveReader, EntryDecision, Password};
use zip::ZipArchive;
use zip::result::ZipError;

use super::{ArchiveFormat, ConvertError};

/// The book entry of a 7z archive, and the preferred one of a ZIP.
const BOOK_ENTRY: &[u8] = b"user_book1.db";
/// Book entries accepted in a ZIP, most preferred first.
const ZIP_BOOK_ENTRIES: [&[u8]; 4] = [BOOK_ENTRY, b"standard_book.db", b"yaneura_book1.db", b"yaneura_book3.db"];
const UTF8_BOM: &[u8] = b"\xEF\xBB\xBF";
/// What a raw `.db` must start with, after an optional UTF-8 BOM.
const DB_MAGIC: &[u8] = b"#YANEURAOU-DB2016";

/// Consumes the entry's stream; the `u64` is its declared uncompressed size.
pub type EntryConsumer<'a> = dyn FnMut(&mut dyn Read, u64) -> Result<(), ConvertError> + 'a;

/// Stream the archive's book entry, or the raw `.db` itself, into `consume`.
/// `Invalid` if the archive has no such entry or the raw file no DB2016 header.
pub fn with_book_entry(
    path: &Path,
    format: ArchiveFormat,
    consume: &mut EntryConsumer<'_>,
) -> Result<(), ConvertError> {
    let file = File::open(path).map_err(ConvertError::local)?;
    match format {
        ArchiveFormat::Zip => zip_entry(file, consume),
        ArchiveFormat::SevenZip => seven_zip_entry(file, consume),
        ArchiveFormat::YaneuraOuDb => raw_db(file, consume),
        // Not an archive; `convert_book_archive` never sends it here.
        ArchiveFormat::AperyBook => Err(ConvertError::Invalid),
    }
}

/// The final path component of a raw entry name. Names are compared as bytes, so
/// Shift-JIS (non-UTF-8) names elsewhere in the archive are simply skipped.
fn file_name(raw_name: &[u8]) -> &[u8] {
    raw_name.rsplit(|&b| b == b'/' || b == b'\\').next().unwrap_or_default()
}

fn is_book_entry(raw_name: &[u8]) -> bool {
    file_name(raw_name) == BOOK_ENTRY
}

/// Preference of a ZIP entry among [`ZIP_BOOK_ENTRIES`] (`0` is best).
fn zip_book_rank(raw_name: &[u8]) -> Option<usize> {
    ZIP_BOOK_ENTRIES.iter().position(|&name| name == file_name(raw_name))
}

/// A bare `.db`. The header is checked first, so a file of another kind is
/// rejected without being read through.
fn raw_db(mut file: File, consume: &mut EntryConsumer<'_>) -> Result<(), ConvertError> {
    let size = file.metadata().map_err(ConvertError::local)?.len();
    let mut head = Vec::with_capacity(UTF8_BOM.len() + DB_MAGIC.len());
    let head_len = head.capacity() as u64;
    file.by_ref().take(head_len).read_to_end(&mut head).map_err(|e| ConvertError::archive(&e))?;
    if !head.strip_prefix(UTF8_BOM).unwrap_or(&head).starts_with(DB_MAGIC) {
        return Err(ConvertError::Invalid);
    }
    consume(&mut Cursor::new(head).chain(file), size)
}

fn zip_entry(file: File, consume: &mut EntryConsumer<'_>) -> Result<(), ConvertError> {
    let mut archive = ZipArchive::new(BufReader::new(file)).map_err(zip_error)?;
    // The best-ranked entry, the earliest among equals.
    let mut found: Option<(usize, usize)> = None;
    for index in 0..archive.len() {
        let entry = archive.by_index_raw(index).map_err(zip_error)?;
        let Some(rank) = zip_book_rank(entry.name_raw()).filter(|_| !entry.is_dir()) else {
            continue;
        };
        if found.is_none_or(|(best, _)| rank < best) {
            found = Some((rank, index));
        }
        if rank == 0 {
            break;
        }
    }
    let (_, index) = found.ok_or(ConvertError::Invalid)?;
    let mut entry = archive.by_index(index).map_err(zip_error)?;
    let size = entry.size();
    consume(&mut entry, size)?;
    // The CRC is verified once the stream reports EOF; make sure it did.
    let mut probe = [0u8; 1];
    match entry.read(&mut probe) {
        Ok(0) => Ok(()),
        Ok(_) => Err(ConvertError::Invalid),
        Err(e) => Err(ConvertError::archive(&e)),
    }
}

fn zip_error(e: ZipError) -> ConvertError {
    match e {
        ZipError::Io(e) => ConvertError::archive(&e),
        _ => ConvertError::Invalid,
    }
}

fn seven_zip_entry(file: File, consume: &mut EntryConsumer<'_>) -> Result<(), ConvertError> {
    let mut archive = ArchiveReader::new(BufReader::new(file), Password::empty()).map_err(seven_zip_error)?;
    // LZMA1 is single-threaded anyway; never spawn LZMA2 helper threads on device.
    archive.set_thread_count(1);
    let mut found = false;
    let mut failure = None;
    let walked = archive.for_each_entries_with_decision(|entry, reader| {
        if found {
            return Ok(EntryDecision::Stop);
        }
        if entry.is_directory() || !is_book_entry(entry.name().as_bytes()) {
            // Solid blocks must be decoded through earlier entries anyway.
            return Ok(EntryDecision::Continue);
        }
        found = true;
        match consume(reader, entry.size()) {
            // `Continue` drains nothing further and verifies the entry's CRC.
            Ok(()) => Ok(EntryDecision::Continue),
            Err(e) => {
                failure = Some(e);
                Ok(EntryDecision::Stop)
            }
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }
    walked.map_err(seven_zip_error)?;
    if found { Ok(()) } else { Err(ConvertError::Invalid) }
}

fn seven_zip_error(e: sevenz_rust2::Error) -> ConvertError {
    match e {
        sevenz_rust2::Error::Io(e, _) | sevenz_rust2::Error::FileOpen(e, _) => ConvertError::archive(&e),
        _ => ConvertError::Invalid,
    }
}

#[cfg(test)]
mod tests {
    use super::{is_book_entry, zip_book_rank};

    #[test]
    fn matches_the_final_raw_component_only() {
        assert!(is_book_entry(b"user_book1.db"));
        assert!(is_book_entry(b"book/user_book1.db"));
        assert!(is_book_entry(b"book\\user_book1.db"));
        assert!(!is_book_entry(b"user_book1.db.bak"));
        assert!(!is_book_entry(b"\x83V\x83\x87\x83b\x83N.txt"));
        assert!(!is_book_entry(b""));
    }

    #[test]
    fn zip_whitelist_prefers_user_book1_and_7z_keeps_it_alone() {
        assert_eq!(zip_book_rank(b"user_book1.db"), Some(0));
        assert_eq!(zip_book_rank(b"dir/standard_book.db"), Some(1));
        assert_eq!(zip_book_rank(b"dir\\yaneura_book1.db"), Some(2));
        assert_eq!(zip_book_rank(b"yaneura_book3.db"), Some(3));
        for other in [&b"user_book2.db"[..], b"yaneura_book2.db", b"xstandard_book.db", b"standard_book.db/", b""] {
            assert_eq!(zip_book_rank(other), None);
        }
        assert!(!is_book_entry(b"standard_book.db"));
    }
}
