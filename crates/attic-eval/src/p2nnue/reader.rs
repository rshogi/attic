//! Byte reader for p2shogi's network files: little-endian scalars, raw blocks and
//! the `COMPRESSED_LEB128` blocks the trainer writes the feature transformer in.
//!
//! Ported from `p2nnue_reader.h`.

use crate::types::NnueError;

const LEB128_MAGIC: &[u8; 17] = b"COMPRESSED_LEB128";

pub(super) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

fn malformed(reason: impl Into<String>) -> NnueError {
    NnueError::InvalidFormat {
        reason: reason.into(),
    }
}

impl<'a> Reader<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    pub(super) fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    pub(super) fn bytes(&mut self, n: usize) -> Result<&'a [u8], NnueError> {
        if self.remaining() < n {
            return Err(malformed(format!(
                "truncated: wanted {n} bytes at offset {}, {} left",
                self.pos,
                self.remaining()
            )));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    pub(super) fn u32(&mut self) -> Result<u32, NnueError> {
        let b = self.bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(super) fn i32(&mut self) -> Result<i32, NnueError> {
        Ok(self.u32()? as i32)
    }

    pub(super) fn i8s(&mut self, out: &mut [i8]) -> Result<(), NnueError> {
        let b = self.bytes(out.len())?;
        for (o, &x) in out.iter_mut().zip(b) {
            *o = x as i8;
        }
        Ok(())
    }

    fn signed_leb128(&mut self) -> Result<i64, NnueError> {
        let mut result: i64 = 0;
        let mut shift = 0u32;
        loop {
            let b = *self
                .data
                .get(self.pos)
                .ok_or_else(|| malformed("LEB128 value runs past the end of the file"))?;
            self.pos += 1;
            result |= i64::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    result |= !0i64 << shift;
                }
                return Ok(result);
            }
            if shift >= 64 {
                return Err(malformed("LEB128 value overflows 64 bits"));
            }
        }
    }

    /// One `COMPRESSED_LEB128` block, decoded into `out` (which must have exactly
    /// as many elements as the block holds). Values outside `i16` are refused: the
    /// reference stores them with a truncating cast, which no file the trainer
    /// writes needs.
    pub(super) fn leb128_i16(&mut self, out: &mut [i16], what: &str) -> Result<(), NnueError> {
        let magic = self.bytes(17)?;
        if magic != LEB128_MAGIC {
            return Err(malformed(format!(
                "{what}: missing COMPRESSED_LEB128 magic"
            )));
        }
        let comp = self.u32()? as usize;
        if comp == 0 || comp > self.remaining() {
            return Err(malformed(format!("{what}: bad compressed size {comp}")));
        }
        let end = self.pos + comp;
        let mut n = 0usize;
        while self.pos < end {
            let v = self.signed_leb128()?;
            if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&v) {
                return Err(malformed(format!("{what}: value {v} does not fit in i16")));
            }
            if n >= out.len() {
                return Err(malformed(format!(
                    "{what}: more than the {} values expected",
                    out.len()
                )));
            }
            out[n] = v as i16;
            n += 1;
        }
        if self.pos != end || n != out.len() {
            return Err(malformed(format!(
                "{what}: {n} values where {} were expected",
                out.len()
            )));
        }
        Ok(())
    }

    /// One `COMPRESSED_LEB128` block of unknown length.
    pub(super) fn leb128_i16_vec(&mut self, what: &str) -> Result<Vec<i16>, NnueError> {
        let magic = self.bytes(17)?;
        if magic != LEB128_MAGIC {
            return Err(malformed(format!(
                "{what}: missing COMPRESSED_LEB128 magic"
            )));
        }
        let comp = self.u32()? as usize;
        if comp == 0 || comp > self.remaining() {
            return Err(malformed(format!("{what}: bad compressed size {comp}")));
        }
        let end = self.pos + comp;
        let mut out = Vec::new();
        while self.pos < end {
            let v = self.signed_leb128()?;
            if !(i64::from(i16::MIN)..=i64::from(i16::MAX)).contains(&v) {
                return Err(malformed(format!("{what}: value {v} does not fit in i16")));
            }
            out.push(v as i16);
        }
        if self.pos != end {
            return Err(malformed(format!(
                "{what}: block overruns its compressed size"
            )));
        }
        Ok(out)
    }
}
