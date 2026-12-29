//! Shared helpers for the book-conversion tests: fixture archives, a naive
//! reference model of the `.db` text, the C ABI call, and `.ybb` checks.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::io::{Cursor, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use artemis_attic::artemis_attic_convert_book_archive;
use attic_state::{parse_sfen, parse_usi_move, sfen_pack};
use attic_storage::Book;

pub const ZIP: u32 = 1;
pub const SEVEN_ZIP: u32 = 2;
pub const RAW_DB: u32 = 4;

/// A fresh, empty scratch directory removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("artemis-book-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    pub fn entries(&self) -> usize {
        std::fs::read_dir(&self.0).unwrap().count()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A ZIP with a Shift-JIS-named text entry first, then `user_book1.db` (deflate).
pub fn zip_archive(db: &[u8]) -> Vec<u8> {
    use zip::write::SimpleFileOptions;
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    // ASCII placeholder of the same length, patched to Shift-JIS bytes below.
    writer.start_file("PLACEHOLDR.txt", options).unwrap();
    writer.write_all(b"readme").unwrap();
    writer.start_file("user_book1.db", options).unwrap();
    writer.write_all(db).unwrap();
    let mut bytes = writer.finish().unwrap().into_inner();
    let sjis: &[u8] = b"\x83V\x83\x87\x83b\x83N\x94\xc5.txt"; // 14 bytes, not UTF-8
    let placeholder = b"PLACEHOLDR.txt";
    assert_eq!(sjis.len(), placeholder.len());
    let mut patched = 0;
    let mut i = 0;
    while i + placeholder.len() <= bytes.len() {
        if &bytes[i..i + placeholder.len()] == placeholder {
            bytes[i..i + placeholder.len()].copy_from_slice(sjis);
            patched += 1;
        }
        i += 1;
    }
    assert_eq!(patched, 2, "local + central header");
    bytes
}

/// A deflate ZIP of `(name, contents)` entries, in order.
pub fn zip_of(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use zip::write::SimpleFileOptions;
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (name, contents) in entries {
        writer.start_file(*name, options).unwrap();
        writer.write_all(contents).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

/// A 7z holding a text entry and `user_book1.db`, compressed with LZMA (LZMA1).
pub fn seven_zip_archive(db: &[u8]) -> Vec<u8> {
    use sevenz_rust2::{ArchiveEntry, ArchiveWriter, EncoderConfiguration, EncoderMethod};
    let mut writer = ArchiveWriter::new(Cursor::new(Vec::new())).unwrap();
    writer.set_content_methods(vec![EncoderConfiguration::new(EncoderMethod::LZMA)]);
    writer.push_archive_entry(ArchiveEntry::new_file("readme.txt"), Some(&b"readme"[..])).unwrap();
    writer.push_archive_entry(ArchiveEntry::new_file("user_book1.db"), Some(db)).unwrap();
    writer.finish().unwrap().into_inner()
}

/// Run the C ABI; `cancel_after` cancels on that callback invocation.
pub fn convert(
    archive: &Path,
    format: u32,
    scratch: &Path,
    output: &Path,
    cancel_after: Option<u64>,
) -> (i32, Vec<Call>) {
    let c = |p: &Path| CString::new(p.as_os_str().as_bytes()).unwrap();
    let (archive, scratch, output) = (c(archive), c(scratch), c(output));
    let mut state = Observer { calls: Vec::new(), cancel_after };
    // SAFETY: valid C strings; `state` outlives the synchronous call.
    let code = unsafe {
        artemis_attic_convert_book_archive(
            archive.as_ptr(),
            format,
            scratch.as_ptr(),
            output.as_ptr(),
            Some(observe),
            (&raw mut state).cast(),
        )
    };
    (code, state.calls)
}

/// The Rust entry point behind the C ABI, observed the same way, for its stats.
pub fn convert_with_stats(
    archive: &Path,
    format: u32,
    scratch: &Path,
    output: &Path,
) -> (Result<artemis_attic::book::ConversionStats, artemis_attic::book::ConvertError>, Vec<Call>) {
    use artemis_attic::book::{ArchiveFormat, ConvertOptions, Progress, convert_book_archive};
    let mut state = Observer { calls: Vec::new(), cancel_after: None };
    // SAFETY: `state` outlives the synchronous call.
    let progress = unsafe { Progress::new(Some(observe), (&raw mut state).cast()) };
    let format = ArchiveFormat::from_code(format).unwrap();
    let result = convert_book_archive(archive, format, scratch, output, ConvertOptions::default(), &progress);
    (result, state.calls)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub phase: u32,
    pub done: u64,
    pub total: u64,
}

struct Observer {
    calls: Vec<Call>,
    cancel_after: Option<u64>,
}

unsafe extern "C" fn observe(context: *mut c_void, phase: u32, done: u64, total: u64) -> i32 {
    // SAFETY: `context` is the `Observer` passed by `convert`.
    let state = unsafe { &mut *context.cast::<Observer>() };
    state.calls.push(Call { phase, done, total });
    i32::from(state.cancel_after.is_some_and(|n| state.calls.len() as u64 >= n))
}

/// Reference model: packed key → (min ply, move16 → (depth, value) best).
pub type Model = HashMap<[u8; 32], (u16, HashMap<u16, (u16, i16)>)>;

/// Naive, independent `.db` reader (well-formed lines only).
pub fn model(db: &str) -> Model {
    model_from(std::io::Cursor::new(db.as_bytes()), |_| true)
}

/// [`model`] over a stream, keeping only positions whose key passes `keep`.
pub fn model_from(input: impl std::io::BufRead, keep: impl Fn(&[u8; 32]) -> bool) -> Model {
    let mut model = Model::new();
    let mut current = None;
    for line in input.split(b'\n') {
        let line = line.unwrap();
        let Ok(line) = std::str::from_utf8(&line) else {
            current = None;
            continue;
        };
        let line = line.trim();
        if line.len() > 4096 {
            current = None;
            continue;
        }
        if let Some(sfen) = line.strip_prefix("sfen ") {
            current = parse_sfen(sfen.trim())
                .ok()
                .filter(|_| standard_pieces(sfen))
                .map(|pos| (sfen_pack(&pos), pos))
                .filter(|(key, _)| keep(key));
            continue;
        }
        let (Some((key, pos)), false) = (current.as_ref(), line.is_empty() || line.starts_with('#')) else {
            continue;
        };
        let f: Vec<&str> = line.split_whitespace().collect();
        let (Some(best), Some(_), Some(value), Some(depth)) = (f.first(), f.get(1), f.get(2), f.get(3)) else {
            continue;
        };
        let (Ok(mv), Ok(value), Ok(depth)) = (parse_usi_move(best, pos), value.parse::<i64>(), depth.parse::<i64>())
        else {
            continue;
        };
        let (value, depth) = (value.clamp(-32000, 32000) as i16, depth.clamp(0, 65535) as u16);
        let entry = model.entry(*key).or_insert((pos.ply(), HashMap::new()));
        entry.0 = entry.0.min(pos.ply());
        let slot = entry.1.entry(mv.move16()).or_insert((depth, value));
        *slot = (*slot).max((depth, value));
    }
    model
}

/// One king per side and at most the standard set of each other kind,
/// counted from the sfen text.
fn standard_pieces(sfen: &str) -> bool {
    let mut fields = sfen.split_whitespace();
    let (board, hand) = (fields.next().unwrap_or(""), fields.nth(1).unwrap_or("-"));
    let mut counts: HashMap<char, u32> = HashMap::new();
    for c in board.chars().filter(char::is_ascii_alphabetic) {
        *counts.entry(if c == 'k' { 'k' } else { c.to_ascii_uppercase() }).or_default() += 1;
    }
    let mut n = 0;
    for c in hand.chars().filter(|c| *c != '-') {
        match c.to_digit(10) {
            Some(d) => n = n * 10 + d,
            None => {
                *counts.entry(c.to_ascii_uppercase()).or_default() += n.max(1);
                n = 0;
            }
        }
    }
    let limits = [('P', 18), ('L', 4), ('N', 4), ('S', 4), ('G', 4), ('B', 2), ('R', 2), ('K', 1), ('k', 1)];
    counts.get(&'K') == Some(&1)
        && counts.get(&'k') == Some(&1)
        && counts.iter().all(|(c, n)| limits.iter().any(|(l, max)| l == c && n <= max))
}

/// Probe every model key with `Book::open_on_the_fly` and compare exactly;
/// `complete` models must also account for every record.
pub fn assert_matches_model(ybb: &Path, model: &Model, complete: bool) {
    let book = Book::open_on_the_fly(ybb).unwrap();
    assert!(book.has_move_depth());
    if complete {
        assert_eq!(book.record_count(), model.len() as u64);
    }
    for (key, (ply, moves)) in model {
        let got = book.probe(key, *ply, false).unwrap().expect("position present at its min ply");
        assert_eq!(got.len(), moves.len());
        for pair in got.windows(2) {
            assert!((pair[0].value, pair[0].depth) >= (pair[1].value, pair[1].depth), "best-first order");
        }
        for m in got {
            assert_eq!(moves.get(&m.move16), Some(&(m.depth, m.value)), "move {}", m.move16);
        }
    }
}

/// Structural checks on a whole `.ybb`: strictly ascending keys, contiguous
/// move offsets, exact file size. Returns `(records, moves)`.
pub fn assert_well_formed(ybb: &Path) -> (u64, u64) {
    use std::io::{BufReader, Read};
    let len = std::fs::metadata(ybb).unwrap().len();
    let mut r = BufReader::with_capacity(1 << 20, std::fs::File::open(ybb).unwrap());
    let mut head = [0u8; 32];
    r.read_exact(&mut head).unwrap();
    assert_eq!(&head[..16], b"YANE-BINBOOK-V1\0");
    let records = u64::from_le_bytes(head[16..24].try_into().unwrap());
    assert_eq!(u64::from_le_bytes(head[24..32].try_into().unwrap()), 1);
    let mut prev: Option<[u8; 32]> = None;
    let mut offset = 0u64;
    let mut entry = [0u8; 44];
    for _ in 0..records {
        r.read_exact(&mut entry).unwrap();
        let key: [u8; 32] = entry[..32].try_into().unwrap();
        assert!(prev.is_none_or(|p| p < key), "keys strictly ascending");
        prev = Some(key);
        assert_eq!(u64::from_le_bytes(entry[32..40].try_into().unwrap()), offset);
        let count = u64::from(u16::from_le_bytes([entry[42], entry[43]]));
        assert!(count > 0);
        offset += count * 6;
    }
    assert_eq!(len, 32 + records * 44 + offset, "file size");
    (records, offset / 6)
}
