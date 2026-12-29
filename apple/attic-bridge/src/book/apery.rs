//! Wrap a raw Apery `book.bin` for the engine's native Apery lookup.
//!
//! Apery files a move under a 64-bit hash of its position, which cannot be
//! turned back into the packed position a `.ybb` is keyed by, and walking the
//! book from the initial position reaches only a sliver of a real one. So the
//! records are kept as they are, behind a 32-byte header the embedded engine
//! recognizes in place of the `.ybb` magic:
//!
//! ```text
//! header  32 B   "ART-APERY-BOOK1\0" record_count:u64 flags:u64 (0)
//! records 16 B   key:u64 fromToPro:u16 count:u16 score:i32   (sorted by key)
//! ```
//!
//! Every record is checked on the way through: the lookup is a binary search,
//! so an unsorted file would silently lose positions.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::progress::{Meter, Phase, Progress};
use super::{ConversionStats, ConvertError, OutputGuard};

const MAGIC: &[u8; 16] = b"ART-APERY-BOOK1\0";
const HEADER_LEN: usize = 32;
const RECORD_LEN: usize = 16;
/// Copy buffer, and so the progress / cancellation interval: whole records.
const CHUNK: usize = 256 << 10;
/// No shogi position has more legal moves; the engine reads no further.
const MAX_MOVES: u32 = 593;

/// Validate the `book.bin` at `input_path` and write it, wrapped, to `output_path`.
///
/// Memory use is one [`CHUNK`]-sized buffer each way. The header is written
/// last, so an interrupted output is never a readable book.
pub fn wrap_book(input_path: &Path, output_path: &Path, progress: &Progress) -> Result<ConversionStats, ConvertError> {
    let input = File::open(input_path).map_err(ConvertError::local)?;
    let total = input.metadata().map_err(ConvertError::local)?.len();
    if total == 0 || !total.is_multiple_of(RECORD_LEN as u64) {
        return Err(ConvertError::Invalid);
    }
    let mut input = BufReader::with_capacity(CHUNK, input);
    let mut output = OutputGuard::create(output_path)?;
    let mut check = Check::default();
    let mut stats = ConversionStats { bytes_parsed: total, ..ConversionStats::default() };
    {
        let mut out = BufWriter::with_capacity(CHUNK, &mut output.file);
        out.write_all(&[0; HEADER_LEN]).map_err(ConvertError::local)?;
        let mut meter = Meter::start(progress, Phase::Parse, total, CHUNK as u64)?;
        let mut record = [0u8; RECORD_LEN];
        for _ in 0..total / RECORD_LEN as u64 {
            // A file that shrank since `metadata` ends early: invalid, not I/O.
            input.read_exact(&mut record).map_err(|e| ConvertError::archive(&e))?;
            stats.records += u64::from(check.accept(&record)?);
            stats.moves += 1;
            out.write_all(&record).map_err(ConvertError::local)?;
            meter.advance(RECORD_LEN as u64)?;
        }
        out.flush().map_err(ConvertError::local)?;
        meter.finish()?;
    }
    stats.positions = stats.records;
    stats.written_moves = stats.moves;

    let finalize = Meter::start(progress, Phase::Finalize, HEADER_LEN as u64, HEADER_LEN as u64)?;
    let mut header = [0u8; HEADER_LEN];
    header[..16].copy_from_slice(MAGIC);
    header[16..24].copy_from_slice(&stats.moves.to_le_bytes());
    output.file.seek(SeekFrom::Start(0)).map_err(ConvertError::local)?;
    output.file.write_all(&header).map_err(ConvertError::local)?;
    output.file.sync_all().map_err(ConvertError::local)?;
    finalize.finish()?;
    output.commit();
    Ok(stats)
}

/// Record-by-record validation.
#[derive(Default)]
struct Check {
    /// The previous record's key and how many records it has had.
    previous: Option<(u64, u32)>,
}

impl Check {
    /// `Ok(true)` if `record` is the first of a new position.
    fn accept(&mut self, record: &[u8; RECORD_LEN]) -> Result<bool, ConvertError> {
        let (key, rest) = record.split_first_chunk::<8>().ok_or(ConvertError::Invalid)?;
        let key = u64::from_le_bytes(*key);
        if !is_well_formed_move(u16::from_le_bytes([rest[0], rest[1]])) {
            return Err(ConvertError::Invalid);
        }
        let run = match self.previous {
            Some((last, _)) if key < last => return Err(ConvertError::Invalid),
            Some((last, run)) if key == last => run + 1,
            _ => 1,
        };
        if run > MAX_MOVES {
            return Err(ConvertError::Invalid);
        }
        self.previous = Some((key, run));
        Ok(run == 1)
    }
}

/// `to` in bits 0..6, `from` in bits 7..13 (`80 + piece type` for a drop, pawn
/// to gold), promotion in bit 14.
fn is_well_formed_move(raw: u16) -> bool {
    let (to, from, promote) = (raw & 0x7f, (raw >> 7) & 0x7f, raw & (1 << 14) != 0);
    raw >> 15 == 0 && to <= 80 && from <= 87 && from != to && !(promote && from > 80)
}

#[cfg(test)]
mod tests {
    use super::is_well_formed_move;

    #[test]
    fn move_bits_are_checked() {
        for good in [59 | 60 << 7, 10 | 70 << 7 | 1 << 14, 40 | 81 << 7, 40 | 87 << 7] {
            assert!(is_well_formed_move(good), "{good:#x}");
        }
        for bad in [0, 3 | 3 << 7, 81 | 1 << 7, 1 | 88 << 7, 1 | 81 << 7 | 1 << 14, 59 | 60 << 7 | 1 << 15] {
            assert!(!is_well_formed_move(bad), "{bad:#x}");
        }
    }
}
