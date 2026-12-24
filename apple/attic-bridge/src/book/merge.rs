//! K-way merge of the sorted runs into the final `.ybb`.
//!
//! Layout (YaneuraOu `YANE-BINBOOK-V1`, flags bit 0 = 6-byte moves with depth):
//!
//! ```text
//! header  32 B   magic[16] record_count:u64 flags:u64
//! index   44 B   packed[32] moves_offset:u64 ply:u16 move_count:u16   (sorted by packed, bytewise)
//! moves    6 B   move16:u16 value:i16 depth:u16                       (offsets relative to this region)
//! ```
//!
//! The index streams straight into the output after a placeholder header; the
//! moves go to one scratch file that is appended at the end, and the header is
//! patched with the final record count.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::ConvertError;
use super::progress::{Meter, Phase, Progress};
use super::record::{BookMove, KEY_LEN, Key, Record, merge_moves};
use super::runs::{IO_BUFFER, RunWriter, ScratchFile};

const MAGIC: &[u8; 16] = b"YANE-BINBOOK-V1\0";
const FLAG_MOVE_DEPTH: u64 = 1;
const HEADER_LEN: u64 = 32;
/// Per-run read-ahead during the merge, kept small so a wide fan-in stays cheap.
const MERGE_READ_BUFFER: usize = 128 << 10;
/// Report (and poll for cancellation) every this many run bytes merged / copied.
const PROGRESS_STRIDE: u64 = 1 << 20;

/// Merge `runs` into a `.ybb` written to `output`. Returns `(records, moves)`.
pub fn write_ybb(
    mut runs: Vec<ScratchFile>,
    scratch: &Path,
    output: &mut File,
    max_fan_in: usize,
    progress: &Progress,
) -> Result<(u64, u64), ConvertError> {
    let fan_in = max_fan_in.max(2);
    let total = runs.iter().map(|r| r.len).sum::<u64>().saturating_mul(merge_passes(runs.len(), fan_in));
    let mut meter = Meter::start(progress, Phase::Merge, total, PROGRESS_STRIDE)?;

    let mut next_id = 0u64;
    while runs.len() > fan_in {
        let mut merged = Vec::with_capacity(runs.len().div_ceil(fan_in));
        for group in runs.chunks(fan_in) {
            let (mut file, handle) = ScratchFile::create(scratch, &RunWriter::intermediate_name(next_id))?;
            next_id += 1;
            let mut out = BufWriter::with_capacity(IO_BUFFER, handle);
            merge_group(group, &mut meter, |record| {
                file.len += record.write_to(&mut out).map_err(ConvertError::local)?;
                Ok(())
            })?;
            out.flush().map_err(ConvertError::local)?;
            merged.push(file);
        }
        runs = merged; // drops (deletes) the inputs of this pass
    }

    let (moves_file, moves_handle) = ScratchFile::create(scratch, "artemis-book-moves.bin")?;
    let mut moves_out = BufWriter::with_capacity(IO_BUFFER, moves_handle);
    let mut index_out = BufWriter::with_capacity(IO_BUFFER, &mut *output);
    index_out.write_all(&[0u8; HEADER_LEN as usize]).map_err(ConvertError::local)?;
    let mut records = 0u64;
    let mut moves_written = 0u64;
    let mut moves_offset = 0u64;
    merge_group(&runs, &mut meter, |record| {
        let count = record.moves.len();
        let mut entry = [0u8; KEY_LEN + 12];
        entry[..KEY_LEN].copy_from_slice(&record.key);
        entry[KEY_LEN..KEY_LEN + 8].copy_from_slice(&moves_offset.to_le_bytes());
        entry[KEY_LEN + 8..KEY_LEN + 10].copy_from_slice(&record.ply.to_le_bytes());
        entry[KEY_LEN + 10..].copy_from_slice(&(count as u16).to_le_bytes());
        index_out.write_all(&entry).map_err(ConvertError::local)?;
        for m in &record.moves {
            moves_out.write_all(&m.encode()).map_err(ConvertError::local)?;
        }
        records += 1;
        moves_written += count as u64;
        moves_offset += (count * BookMove::ENCODED_LEN) as u64;
        Ok(())
    })?;
    index_out.flush().map_err(ConvertError::local)?;
    drop(index_out);
    moves_out.flush().map_err(ConvertError::local)?;
    drop(moves_out);
    drop(runs);
    meter.finish()?;

    let mut finalize = Meter::start(progress, Phase::Finalize, moves_offset, PROGRESS_STRIDE)?;
    append(&mut moves_file.open(IO_BUFFER)?, output, &mut finalize)?;
    let mut header = [0u8; HEADER_LEN as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..24].copy_from_slice(&records.to_le_bytes());
    header[24..].copy_from_slice(&FLAG_MOVE_DEPTH.to_le_bytes());
    output.seek(SeekFrom::Start(0)).map_err(ConvertError::local)?;
    output.write_all(&header).map_err(ConvertError::local)?;
    output.sync_all().map_err(ConvertError::local)?;
    finalize.finish()?;
    Ok((records, moves_written))
}

/// Number of times each run byte is read: intermediate passes plus the final one.
fn merge_passes(mut runs: usize, fan_in: usize) -> u64 {
    let mut passes = 1;
    while runs > fan_in {
        runs = runs.div_ceil(fan_in);
        passes += 1;
    }
    passes
}

/// Copy the moves scratch file onto the end of `output`.
fn append(input: &mut BufReader<File>, output: &mut File, meter: &mut Meter<'_>) -> Result<(), ConvertError> {
    output.seek(SeekFrom::End(0)).map_err(ConvertError::local)?;
    let mut buf = vec![0u8; IO_BUFFER];
    loop {
        let n = match input.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(ConvertError::local(e)),
        };
        output.write_all(&buf[..n]).map_err(ConvertError::local)?;
        meter.advance(n as u64)?;
    }
}

/// One run being merged: its reader and current (head) record.
struct Cursor {
    reader: BufReader<File>,
    head: Record,
}

/// Merge `group` in key order, folding equal keys, and hand each merged
/// record to `emit`.
fn merge_group(
    group: &[ScratchFile],
    meter: &mut Meter<'_>,
    mut emit: impl FnMut(&Record) -> Result<(), ConvertError>,
) -> Result<(), ConvertError> {
    let mut cursors = Vec::with_capacity(group.len());
    let mut heap: BinaryHeap<Reverse<(Key, usize)>> = BinaryHeap::with_capacity(group.len());
    for run in group {
        let mut cursor = Cursor { reader: run.open(MERGE_READ_BUFFER)?, head: Record::default() };
        if let Some(n) = cursor.head.read_from(&mut cursor.reader).map_err(ConvertError::local)? {
            meter.advance(n)?;
            heap.push(Reverse((cursor.head.key, cursors.len())));
        }
        cursors.push(cursor);
    }
    let mut current = Record::default();
    while let Some(Reverse((key, slot))) = heap.pop() {
        current.key = key;
        current.ply = cursors[slot].head.ply;
        current.moves.clear();
        let mut duplicates = 0usize;
        let mut next = Some(slot);
        while let Some(slot) = next {
            let cursor = &mut cursors[slot];
            if duplicates > 0 {
                current.absorb(&cursor.head);
            } else {
                current.moves.extend_from_slice(&cursor.head.moves);
            }
            duplicates += 1;
            if let Some(n) = cursor.head.read_from(&mut cursor.reader).map_err(ConvertError::local)? {
                meter.advance(n)?;
                heap.push(Reverse((cursor.head.key, slot)));
            }
            next = match heap.peek() {
                Some(Reverse((k, s))) if *k == key => {
                    let s = *s;
                    heap.pop();
                    Some(s)
                }
                _ => None,
            };
        }
        if duplicates > 1 {
            merge_moves(&mut current.moves);
        }
        emit(&current)?;
    }
    Ok(())
}
