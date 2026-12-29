//! Embedded host: Apery's `book.bin`, wrapped so that it opens like a `.ybb`.
//!
//! The 32-byte header has the `.ybb` header's shape (magic, record count, flags, always zero),
//! and the original `book.bin` follows it untouched: 16-byte records
//! `key:u64 fromToPro:u16 count:u16 score:i32`, little-endian, sorted ascending by key, one
//! record per move. The keys are hashes that cannot be turned back into positions, which is
//! why such a book is read natively instead of being converted.
//!
//! [`Book`] keeps its totality here: a bad header is an error at open time, a truncated or
//! malformed record a miss at probe time.

use std::fs::File;

use super::{Book, BookError, BookMove, HEADER_SIZE, Source, read_at, read_u16_le, read_u64_le};

/// 16-byte magic of a wrapped Apery book.
const APERY_MAGIC: &[u8; 16] = b"ART-APERY-BOOK1\0";
/// Apery record stride in bytes.
const APERY_RECORD_SIZE: u64 = 16;
/// The most records read for one Apery key: no shogi position has more legal moves.
const APERY_MAX_MOVES: usize = 593;
/// The depth an Apery move reports. The format stores none; this one passes the default
/// `BookDepthLimit` (16) and `BookDepthWhiteLimit` (5), which would drop a depth of zero.
const APERY_MOVE_DEPTH: u16 = 256;
/// Apery scores are clamped to the engine's mate-free range.
const APERY_SCORE_LIMIT: i32 = 31753;

/// Whether the header (`head.len() >= 16`) opens a wrapped Apery book.
pub(super) fn is_apery(head: &[u8]) -> bool {
    &head[..16] == APERY_MAGIC
}

/// The record count of an Apery header (`head.len() >= 32`) and the end of its records.
fn parse_header(head: &[u8]) -> Result<(u64, u64), BookError> {
    let record_count = read_u64_le(&head[16..24]);
    let flags = read_u64_le(&head[24..32]);
    if flags != 0 {
        return Err(BookError::UnknownFlags(flags));
    }
    record_count
        .checked_mul(APERY_RECORD_SIZE)
        .and_then(|body| body.checked_add(HEADER_SIZE))
        .map(|end| (record_count, end))
        .ok_or(BookError::RecordCountOverflow)
}

impl Book {
    /// [`Self::from_memory`] for a buffer that opens with the Apery magic.
    pub(super) fn apery_from_memory(data: Vec<u8>) -> Result<Self, BookError> {
        let (record_count, end) = parse_header(&data)?;
        if (data.len() as u64) < end {
            return Err(BookError::TruncatedIndex);
        }
        Ok(Self::apery(record_count, end, Source::Memory(data)))
    }

    /// [`Self::open_on_the_fly`] for a file that opens with the Apery magic.
    pub(super) fn apery_on_the_fly(
        head: &[u8],
        index: File,
        moves: File,
    ) -> Result<Self, BookError> {
        let (record_count, end) = parse_header(head)?;
        Ok(Self::apery(
            record_count,
            end,
            Source::File { index, moves },
        ))
    }

    /// An Apery book has no moves region, so `moves_base` is the end of its records.
    fn apery(record_count: u64, moves_base: u64, source: Source) -> Self {
        Self {
            record_count,
            flags: 0,
            apery: true,
            moves_base,
            source,
        }
    }

    /// Whether this is a wrapped Apery book: [`Self::probe_apery`] answers for it, and
    /// [`Self::probe`] always misses.
    pub fn is_apery(&self) -> bool {
        self.apery
    }

    /// Probe an Apery book for the position whose Apery book key is `key`.
    ///
    /// Moves come back in the file's stored order, re-encoded as `move16`; a malformed one is
    /// left out. The format stores no ply, so there is none to compare. A miss, a truncated
    /// file and an I/O failure are reported as [`Self::probe`] reports them.
    pub fn probe_apery(&self, key: u64) -> Result<Option<Vec<BookMove>>, BookError> {
        if !self.apery {
            return Ok(None);
        }
        // The first record whose key is not below `key`.
        let mut left = 0u64;
        let mut right = self.record_count;
        while left < right {
            let middle = left + (right - left) / 2;
            match self.read_apery_record(middle)? {
                Some(record) if read_u64_le(&record) < key => left = middle + 1,
                Some(_) => right = middle,
                None => return Ok(None),
            }
        }
        let mut found = false;
        let mut moves = Vec::new();
        let end = self
            .record_count
            .min(left.saturating_add(APERY_MAX_MOVES as u64));
        for index in left..end {
            let Some(record) = self.read_apery_record(index)? else {
                return Ok(None);
            };
            if read_u64_le(&record) != key {
                break;
            }
            found = true;
            moves.extend(decode_apery_move(&record));
        }
        Ok(found.then_some(moves))
    }

    /// Read Apery record `index`, with [`Self::read_index_entry`]'s contract.
    fn read_apery_record(
        &self,
        index: u64,
    ) -> Result<Option<[u8; APERY_RECORD_SIZE as usize]>, BookError> {
        // As in `read_index_entry`, this offset cannot overflow.
        let offset = HEADER_SIZE + index * APERY_RECORD_SIZE;
        let mut buf = [0u8; APERY_RECORD_SIZE as usize];
        match &self.source {
            Source::Memory(data) => {
                let end = offset + APERY_RECORD_SIZE;
                let Some(record) = data.get(offset as usize..end as usize) else {
                    return Ok(None);
                };
                buf.copy_from_slice(record);
                Ok(Some(buf))
            }
            Source::File { index, .. } => Ok(read_at(index, offset, &mut buf)?.then_some(buf)),
        }
    }
}

/// Decode one Apery record's move, or `None` if its move bits are malformed.
///
/// `fromToPro` is `to` in bits 0..6 and `from` in bits 7..13, over the same square numbering
/// as `move16`, with promotion in bit 14. A drop has `from = 80 + piece type`, whose codes are
/// `move16`'s too.
fn decode_apery_move(record: &[u8; APERY_RECORD_SIZE as usize]) -> Option<BookMove> {
    let raw = read_u16_le(&record[8..10]);
    let (to, from) = (raw & 0x7f, (raw >> 7) & 0x7f);
    let promote = raw & (1 << 14) != 0;
    if raw >> 15 != 0 || to > 80 || from == to {
        return None;
    }
    let move16 = match from {
        0..=80 => to | (from << 7) | (u16::from(promote) << 15),
        81..=87 if !promote => to | ((from - 80) << 7) | (1 << 14),
        _ => return None,
    };
    let score = i32::from_le_bytes([record[12], record[13], record[14], record[15]]);
    Some(BookMove {
        move16,
        value: score.clamp(-APERY_SCORE_LIMIT, APERY_SCORE_LIMIT) as i16,
        depth: APERY_MOVE_DEPTH,
        count: read_u16_le(&record[10..12]),
    })
}

#[cfg(test)]
mod tests;
