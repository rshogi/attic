//! Bounded in-memory buffering of parsed positions, spilled as sorted,
//! per-key merged run files in the scratch directory.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use super::ConvertError;
use super::record::{BookMove, Key, Record, merge_moves};

/// Buffered I/O size for run files.
pub const IO_BUFFER: usize = 1 << 20;
/// Approximate in-memory cost of one buffered position besides its moves.
const ENTRY_COST: usize = std::mem::size_of::<Entry>();

/// A scratch file removed when dropped.
pub struct ScratchFile {
    path: PathBuf,
    /// Encoded size in bytes.
    pub len: u64,
}

impl ScratchFile {
    /// Create `name` in `dir`; fails if it already exists.
    pub fn create(dir: &Path, name: &str) -> Result<(Self, File), ConvertError> {
        let path = dir.join(name);
        let file = OpenOptions::new().write(true).create_new(true).open(&path).map_err(ConvertError::local)?;
        Ok((ScratchFile { path, len: 0 }, file))
    }

    /// Open for reading with a `buffer`-byte read-ahead.
    pub fn open(&self, buffer: usize) -> Result<BufReader<File>, ConvertError> {
        let file = File::open(&self.path).map_err(ConvertError::local)?;
        Ok(BufReader::with_capacity(buffer, file))
    }
}

impl Drop for ScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// One buffered position; its moves live in [`RunWriter::moves`].
struct Entry {
    key: Key,
    ply: u16,
    count: u16,
    start: u32,
}

/// Accumulates positions up to a byte budget, then writes them as a sorted run.
pub struct RunWriter<'a> {
    dir: &'a Path,
    budget: usize,
    entries: Vec<Entry>,
    moves: Vec<BookMove>,
    runs: Vec<ScratchFile>,
    next_id: u64,
}

impl<'a> RunWriter<'a> {
    pub fn new(dir: &'a Path, budget: usize) -> Self {
        RunWriter { dir, budget: budget.max(1), entries: Vec::new(), moves: Vec::new(), runs: Vec::new(), next_id: 0 }
    }

    /// Buffer one position (moves already merged and capped), spilling first
    /// when the buffer is full.
    pub fn push(&mut self, key: &Key, ply: u16, moves: &[BookMove]) -> Result<(), ConvertError> {
        let incoming = ENTRY_COST + std::mem::size_of_val(moves);
        if !self.entries.is_empty() && self.used() + incoming > self.budget {
            self.spill()?;
        }
        let start = u32::try_from(self.moves.len()).map_err(|_| ConvertError::Invalid)?;
        self.entries.push(Entry { key: *key, ply, count: moves.len() as u16, start });
        self.moves.extend_from_slice(moves);
        Ok(())
    }

    fn used(&self) -> usize {
        self.entries.len() * ENTRY_COST + self.moves.len() * std::mem::size_of::<BookMove>()
    }

    /// Sort the buffer by key, merge duplicates, and write it as a run.
    fn spill(&mut self) -> Result<(), ConvertError> {
        if self.entries.is_empty() {
            return Ok(());
        }
        self.entries.sort_unstable_by_key(|e| e.key);
        let (mut scratch, file) = ScratchFile::create(self.dir, &run_name(self.next_id))?;
        self.next_id += 1;
        let mut out = BufWriter::with_capacity(IO_BUFFER, file);
        let mut record = Record::default();
        let mut index = 0;
        while index < self.entries.len() {
            let first = &self.entries[index];
            record.key = first.key;
            record.ply = first.ply;
            record.moves.clear();
            let mut end = index;
            while end < self.entries.len() && self.entries[end].key == first.key {
                let entry = &self.entries[end];
                record.ply = record.ply.min(entry.ply);
                let start = entry.start as usize;
                record.moves.extend_from_slice(&self.moves[start..start + usize::from(entry.count)]);
                end += 1;
            }
            if end - index > 1 {
                merge_moves(&mut record.moves);
            }
            scratch.len += record.write_to(&mut out).map_err(ConvertError::local)?;
            index = end;
        }
        out.flush().map_err(ConvertError::local)?;
        self.runs.push(scratch);
        self.entries.clear();
        self.moves.clear();
        Ok(())
    }

    /// Spill what is left and return every run.
    pub fn finish(mut self) -> Result<Vec<ScratchFile>, ConvertError> {
        self.spill()?;
        Ok(std::mem::take(&mut self.runs))
    }

    /// A fresh scratch-file name for an intermediate merge pass.
    pub fn intermediate_name(id: u64) -> String {
        format!("artemis-book-merge-{id}.run")
    }
}

fn run_name(id: u64) -> String {
    format!("artemis-book-{id}.run")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::record::KEY_LEN;

    fn mv(move16: u16) -> BookMove {
        BookMove { move16, value: 0, depth: 0 }
    }

    #[test]
    fn spills_sorted_merged_runs_within_budget_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("artemis-runs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let budget = 4 * (ENTRY_COST + std::mem::size_of::<BookMove>());
        let mut writer = RunWriter::new(&dir, budget);
        for (k, ply, m) in [(3u8, 5u16, 1u16), (1, 9, 2), (3, 2, 3), (2, 0, 4), (1, 1, 5)] {
            writer.push(&[k; KEY_LEN], ply, &[mv(m)]).unwrap();
        }
        let runs = writer.finish().unwrap();
        assert_eq!(runs.len(), 2);
        let mut first = runs[0].open(IO_BUFFER).unwrap();
        let mut keys = Vec::new();
        let mut record = Record::default();
        while record.read_from(&mut first).unwrap().is_some() {
            keys.push((record.key[0], record.ply, record.moves.len()));
        }
        assert_eq!(keys, vec![(1, 9, 1), (2, 0, 1), (3, 2, 2)]);
        drop(runs);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        std::fs::remove_dir(&dir).unwrap();
    }
}
