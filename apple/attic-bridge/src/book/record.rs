//! In-memory book records and the shared duplicate-merge policy.
//!
//! A position is keyed by its 32-byte `PackedSfen` (which omits the ply). Two
//! records with the same key merge into one: the smallest ply wins, and their
//! move lists union by `move16`, keeping the deepest entry (ties: the higher
//! value). The merged list is ordered best-first by value, then depth, then
//! `move16`, so the output is deterministic whatever order the inputs came in.

use std::cmp::Ordering;
use std::io::{self, Read, Write};

/// `PackedSfen` key length.
pub const KEY_LEN: usize = 32;
/// The `.ybb` move-count field is a `u16`.
pub const MAX_MOVES: usize = u16::MAX as usize;

pub type Key = [u8; KEY_LEN];

/// One `.ybb` move record (flags bit 0: 6 bytes, with depth).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BookMove {
    pub move16: u16,
    pub value: i16,
    pub depth: u16,
}

impl BookMove {
    pub const ENCODED_LEN: usize = 6;

    pub fn encode(self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[0..2].copy_from_slice(&self.move16.to_le_bytes());
        out[2..4].copy_from_slice(&self.value.to_le_bytes());
        out[4..6].copy_from_slice(&self.depth.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8; Self::ENCODED_LEN]) -> Self {
        BookMove {
            move16: u16::from_le_bytes([b[0], b[1]]),
            value: i16::from_le_bytes([b[2], b[3]]),
            depth: u16::from_le_bytes([b[4], b[5]]),
        }
    }

    /// The order duplicates of one `move16` are ranked by: deeper, then higher value.
    fn strength(self) -> (u16, i16) {
        (self.depth, self.value)
    }
}

/// Union `moves` by `move16` (keeping the strongest duplicate), order them
/// best-first, and cap the list at [`MAX_MOVES`].
pub fn merge_moves(moves: &mut Vec<BookMove>) {
    moves.sort_unstable_by(|a, b| a.move16.cmp(&b.move16).then_with(|| b.strength().cmp(&a.strength())));
    moves.dedup_by_key(|m| m.move16);
    moves.sort_unstable_by(best_first);
    moves.truncate(MAX_MOVES);
}

fn best_first(a: &BookMove, b: &BookMove) -> Ordering {
    b.value.cmp(&a.value).then_with(|| b.depth.cmp(&a.depth)).then_with(|| a.move16.cmp(&b.move16))
}

/// A merged position as it travels through runs: key, ply and move list.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub key: Key,
    pub ply: u16,
    pub moves: Vec<BookMove>,
}

impl Record {
    /// Fold `other` (same key) into `self`. The caller runs [`merge_moves`] once
    /// every duplicate has been folded in.
    pub fn absorb(&mut self, other: &Record) {
        self.ply = self.ply.min(other.ply);
        self.moves.extend_from_slice(&other.moves);
    }

    /// Run-file encoding: key, ply, move count, then the 6-byte moves.
    /// Returns the number of bytes written.
    pub fn write_to(&self, out: &mut impl Write) -> io::Result<u64> {
        let count = self.moves.len().min(MAX_MOVES);
        out.write_all(&self.key)?;
        out.write_all(&self.ply.to_le_bytes())?;
        out.write_all(&(count as u16).to_le_bytes())?;
        for m in &self.moves[..count] {
            out.write_all(&m.encode())?;
        }
        Ok((KEY_LEN + 4 + count * BookMove::ENCODED_LEN) as u64)
    }

    /// Read the next run-file record into `self`, reusing its move buffer.
    /// `Ok(None)` at a clean end of file; otherwise the bytes consumed.
    pub fn read_from(&mut self, input: &mut impl Read) -> io::Result<Option<u64>> {
        let mut head = [0u8; KEY_LEN + 4];
        let mut filled = 0;
        while filled < head.len() {
            match input.read(&mut head[filled..]) {
                Ok(0) if filled == 0 => return Ok(None),
                Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        self.key.copy_from_slice(&head[..KEY_LEN]);
        self.ply = u16::from_le_bytes([head[KEY_LEN], head[KEY_LEN + 1]]);
        let count = usize::from(u16::from_le_bytes([head[KEY_LEN + 2], head[KEY_LEN + 3]]));
        self.moves.clear();
        let mut buf = [0u8; BookMove::ENCODED_LEN];
        for _ in 0..count {
            input.read_exact(&mut buf)?;
            self.moves.push(BookMove::decode(&buf));
        }
        Ok(Some((KEY_LEN + 4 + count * BookMove::ENCODED_LEN) as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(move16: u16, value: i16, depth: u16) -> BookMove {
        BookMove { move16, value, depth }
    }

    #[test]
    fn merge_keeps_max_depth_then_value_and_orders_best_first() {
        let mut moves = vec![mv(7, 10, 3), mv(5, 50, 1), mv(7, 90, 2), mv(5, 40, 1), mv(9, 50, 4), mv(7, 20, 3)];
        merge_moves(&mut moves);
        assert_eq!(moves, vec![mv(9, 50, 4), mv(5, 50, 1), mv(7, 20, 3)]);
    }

    #[test]
    fn absorb_takes_the_minimum_ply() {
        let mut a = Record { key: [1; KEY_LEN], ply: 40, moves: vec![mv(1, 0, 0)] };
        a.absorb(&Record { key: [1; KEY_LEN], ply: 0, moves: vec![mv(2, 0, 0)] });
        assert_eq!(a.ply, 0);
        assert_eq!(a.moves.len(), 2);
    }

    #[test]
    fn run_encoding_round_trips() {
        let rec = Record { key: [3; KEY_LEN], ply: 77, moves: vec![mv(1, -32000, 65535), mv(2, 32000, 0)] };
        let mut buf = Vec::new();
        let written = rec.write_to(&mut buf).unwrap();
        assert_eq!(written as usize, buf.len());
        let mut back = Record::default();
        let mut slice = buf.as_slice();
        assert_eq!(back.read_from(&mut slice).unwrap(), Some(written));
        assert_eq!(back, rec);
        assert_eq!(back.read_from(&mut slice).unwrap(), None);
    }

    #[test]
    fn truncated_run_record_is_an_error() {
        let rec = Record { key: [3; KEY_LEN], ply: 1, moves: vec![mv(1, 1, 1)] };
        let mut buf = Vec::new();
        rec.write_to(&mut buf).unwrap();
        for cut in [1, KEY_LEN + 4, buf.len() - 1] {
            assert!(Record::default().read_from(&mut &buf[..cut]).is_err());
        }
    }
}
