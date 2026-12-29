//! Streaming parser for the `#YANEURAOU-DB2016 1.00` text book format:
//!
//! ```text
//! sfen <board> <side> <hand> <ply>
//! <best> <ponder> <value> <depth> [<count>]
//! ```
//!
//! Lines may end in CRLF. `ponder` (often `none`) and `count` are ignored;
//! `value` clamps to ±32000 and `depth` to `u16`. A ply of `0` is kept as is.
//! Malformed positions and moves are skipped and counted, never fatal; moves
//! are encoded with `parse_usi_move` without a legality search (the published
//! archives are pinned by SHA-256).

use std::io::{BufRead, BufReader, Read};

use attic_state::{Color, PieceKind, Position, Square, parse_sfen, parse_usi_move, sfen_pack};

use super::progress::{Meter, Phase, Progress};
use super::record::{BookMove, Key, merge_moves};
use super::runs::RunWriter;
use super::{ConversionStats, ConvertError};

/// Longest accepted line; anything longer is dropped whole.
const MAX_LINE: usize = 4096;
/// Decompression read-ahead.
const READ_BUFFER: usize = 256 << 10;
/// Report (and poll for cancellation) every this many parsed bytes.
const PROGRESS_STRIDE: u64 = 256 << 10;
/// Compact a position's move buffer (duplicates merged) at this many moves.
const COMPACT_MOVES: usize = 1 << 17;
/// Book values are clamped to the engine's mate-free range.
const VALUE_LIMIT: i64 = 32000;
/// Standard piece complement, Pawn..=Rook (one king per side checked separately).
const PIECE_LIMITS: [(PieceKind, u32); 7] = [
    (PieceKind::Pawn, 18),
    (PieceKind::Lance, 4),
    (PieceKind::Knight, 4),
    (PieceKind::Silver, 4),
    (PieceKind::Gold, 4),
    (PieceKind::Bishop, 2),
    (PieceKind::Rook, 2),
];

/// Parse the whole `.db` stream into `runs`.
pub fn parse_db(
    input: &mut dyn Read,
    total: u64,
    runs: &mut RunWriter<'_>,
    progress: &Progress,
    stats: &mut ConversionStats,
) -> Result<(), ConvertError> {
    let mut lines = Lines { inner: BufReader::with_capacity(READ_BUFFER, input), line: Vec::new() };
    let mut parser = Parser { pending: None, sfen: String::new() };
    let mut meter = Meter::start(progress, Phase::Parse, total, PROGRESS_STRIDE)?;
    let mut first = true;
    while let Some((line, consumed)) = lines.next_line().map_err(|e| ConvertError::archive(&e))? {
        meter.advance(consumed)?;
        match line {
            Some(mut text) => {
                if first {
                    text = text.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(text);
                }
                parser.line(text, runs, stats)?;
            }
            None => {
                stats.overlong_lines += 1;
                // An overlong `sfen` line would leave its moves attached to the
                // previous position; close that position so they are skipped.
                parser.flush(runs, stats)?;
            }
        }
        first = false;
    }
    parser.flush(runs, stats)?;
    stats.bytes_parsed = meter.done();
    meter.finish()
}

/// Bounded line splitter over the decompressed stream.
struct Lines<R> {
    inner: BufReader<R>,
    line: Vec<u8>,
}

/// One raw line: its text without `\n` (`None` if overlong), and the bytes it consumed.
type RawLine<'a> = (Option<&'a [u8]>, u64);

impl<R: Read> Lines<R> {
    /// The next line, or `Ok(None)` at end of stream.
    fn next_line(&mut self) -> std::io::Result<Option<RawLine<'_>>> {
        self.line.clear();
        let mut overlong = false;
        let mut consumed = 0u64;
        loop {
            let buf = match self.inner.fill_buf() {
                Ok(buf) => buf,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if buf.is_empty() {
                break;
            }
            let (chunk, used, complete) = match buf.iter().position(|&b| b == b'\n') {
                Some(i) => (&buf[..i], i + 1, true),
                None => (buf, buf.len(), false),
            };
            if !overlong {
                if self.line.len() + chunk.len() > MAX_LINE {
                    overlong = true;
                    self.line.clear();
                } else {
                    self.line.extend_from_slice(chunk);
                }
            }
            self.inner.consume(used);
            consumed += used as u64;
            if complete {
                break;
            }
        }
        if consumed == 0 {
            return Ok(None);
        }
        Ok(Some((if overlong { None } else { Some(self.line.as_slice()) }, consumed)))
    }
}

/// The position whose move lines are being read.
struct Pending {
    pos: Position,
    key: Key,
    moves: Vec<BookMove>,
}

struct Parser {
    /// `None` before the first `sfen` line or after a rejected one, so the
    /// move lines that follow are skipped.
    pending: Option<Pending>,
    /// Reused normalized-sfen buffer.
    sfen: String,
}

impl Parser {
    fn line(&mut self, raw: &[u8], runs: &mut RunWriter<'_>, stats: &mut ConversionStats) -> Result<(), ConvertError> {
        let line = raw.trim_ascii();
        if line.is_empty() || line.starts_with(b"#") || line.starts_with(b"//") {
            return Ok(());
        }
        if let Some(rest) = line.strip_prefix(b"sfen").filter(|r| r.first().is_some_and(u8::is_ascii_whitespace)) {
            self.flush(runs, stats)?;
            match self.position(rest) {
                Some(pending) => self.pending = Some(pending),
                None => stats.skipped_positions += 1,
            }
            return Ok(());
        }
        let parsed = self.pending.as_ref().and_then(|p| parse_move(line, &p.pos));
        match (parsed, self.pending.as_mut()) {
            (Some(mv), Some(pending)) => {
                pending.moves.push(mv);
                stats.moves += 1;
                // At most 65536 distinct `move16`s exist, so compacting keeps a
                // pathological position's buffer bounded.
                if pending.moves.len() >= COMPACT_MOVES {
                    merge_moves(&mut pending.moves);
                }
            }
            _ => stats.skipped_moves += 1,
        }
        Ok(())
    }

    /// Emit the pending position (if it gathered any move) to the runs.
    fn flush(&mut self, runs: &mut RunWriter<'_>, stats: &mut ConversionStats) -> Result<(), ConvertError> {
        let Some(mut pending) = self.pending.take() else {
            return Ok(());
        };
        if pending.moves.is_empty() {
            stats.skipped_positions += 1;
            return Ok(());
        }
        merge_moves(&mut pending.moves);
        stats.positions += 1;
        runs.push(&pending.key, pending.pos.ply(), &pending.moves)
    }

    /// `<board> <side> <hand> [<ply>]` → a validated, packed position.
    fn position(&mut self, rest: &[u8]) -> Option<Pending> {
        let text = std::str::from_utf8(rest).ok()?;
        let mut fields = text.split_ascii_whitespace();
        let (board, side, hand) = (fields.next()?, fields.next()?, fields.next()?);
        let ply = match fields.next() {
            Some(ply) => parse_ply(ply)?,
            None => 0,
        };
        if fields.next().is_some() || !hand_counts_are_small(hand) {
            return None;
        }
        self.sfen.clear();
        use std::fmt::Write as _;
        write!(self.sfen, "{board} {side} {hand} {ply}").ok()?;
        let pos = parse_sfen(&self.sfen).ok()?;
        if !piece_counts_are_standard(&pos) {
            return None;
        }
        Some(Pending { key: sfen_pack(&pos), pos, moves: Vec::new() })
    }
}

/// Non-negative decimal ply, clamped to `u16`.
fn parse_ply(token: &str) -> Option<u16> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let digits = token.trim_start_matches('0');
    if digits.len() > 5 {
        return Some(u16::MAX);
    }
    Some(digits.parse::<u32>().unwrap_or(0).min(u32::from(u16::MAX)) as u16)
}

/// `parse_sfen` accumulates hand counts unchecked and then silently clamps
/// them per kind; reject any count above the 18-pawn maximum up front so no
/// input can overflow or be clamped into a different position.
fn hand_counts_are_small(hand: &str) -> bool {
    let mut count = 0u32;
    for b in hand.bytes() {
        count = if b.is_ascii_digit() { count * 10 + u32::from(b - b'0') } else { 0 };
        if count > 18 {
            return false;
        }
    }
    true
}

/// Exactly one king per side and no more than the standard set of every other
/// kind (board + hands) — the precondition for a 256-bit `sfen_pack`.
fn piece_counts_are_standard(pos: &Position) -> bool {
    let mut kings = [0u32; 2];
    let mut counts = [0u32; PIECE_LIMITS.len()];
    for index in 0..Square::COUNT as u8 {
        let Some(piece) = Square::from_index(index).and_then(|sq| pos.board().get(sq)) else {
            continue;
        };
        if piece.kind == PieceKind::King {
            kings[color_index(piece.color)] += 1;
        } else if let Some(slot) = PIECE_LIMITS.iter().position(|&(kind, _)| kind == piece.kind) {
            counts[slot] += 1;
        }
    }
    for color in [Color::Black, Color::White] {
        for (slot, &(kind, _)) in PIECE_LIMITS.iter().enumerate() {
            counts[slot] += u32::from(pos.hand(color).count(kind));
        }
    }
    kings == [1, 1] && counts.iter().zip(PIECE_LIMITS).all(|(&n, (_, limit))| n <= limit)
}

fn color_index(color: Color) -> usize {
    match color {
        Color::Black => 0,
        Color::White => 1,
    }
}

/// `<best> <ponder> <value> <depth> [<count> ...]`.
fn parse_move(line: &[u8], pos: &Position) -> Option<BookMove> {
    let text = std::str::from_utf8(line).ok()?;
    let mut fields = text.split_ascii_whitespace();
    let best = fields.next()?;
    let _ponder = fields.next()?;
    let value = parse_clamped(fields.next()?, -VALUE_LIMIT, VALUE_LIMIT)?;
    let depth = parse_clamped(fields.next()?, 0, i64::from(u16::MAX))?;
    let mv = parse_usi_move(best, pos).ok()?;
    Some(BookMove { move16: mv.move16(), value: value as i16, depth: depth as u16 })
}

/// A signed decimal clamped to `lo..=hi`; huge magnitudes saturate.
fn parse_clamped(token: &str, lo: i64, hi: i64) -> Option<i64> {
    let (negative, digits) = match token.as_bytes().first()? {
        b'-' => (true, &token[1..]),
        b'+' => (false, &token[1..]),
        _ => (false, token),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let magnitude = digits.parse::<i64>().unwrap_or(i64::MAX);
    let value = if negative { -magnitude } else { magnitude };
    Some(value.clamp(lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_values_and_depths() {
        assert_eq!(parse_clamped("-99999999999999999999999", -32000, 32000), Some(-32000));
        assert_eq!(parse_clamped("+40000", -32000, 32000), Some(32000));
        assert_eq!(parse_clamped("-3", 0, 65535), Some(0));
        assert_eq!(parse_clamped("12", 0, 65535), Some(12));
        for bad in ["", "-", "1.5", "x", "--1"] {
            assert_eq!(parse_clamped(bad, 0, 10), None, "{bad:?}");
        }
    }

    #[test]
    fn ply_is_clamped_and_zero_is_valid() {
        assert_eq!(parse_ply("0"), Some(0));
        assert_eq!(parse_ply("000123"), Some(123));
        assert_eq!(parse_ply("70000"), Some(u16::MAX));
        assert_eq!(parse_ply("123456789012345678901234"), Some(u16::MAX));
        assert_eq!(parse_ply("-1"), None);
    }

    #[test]
    fn rejects_non_standard_piece_counts() {
        let ok = parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        assert!(piece_counts_are_standard(&ok));
        let extra_pawn = parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b P 1").unwrap();
        assert!(!piece_counts_are_standard(&extra_pawn));
        let no_white_king = parse_sfen("lnsg1gsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        assert!(!piece_counts_are_standard(&no_white_king));
        let two_kings = parse_sfen("lnsgkgsnl/1r5b1/ppppppppp/9/4K4/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1").unwrap();
        assert!(!piece_counts_are_standard(&two_kings));
        assert!(!hand_counts_are_small("100P"));
        assert!(!hand_counts_are_small("19P"));
        assert!(!hand_counts_are_small("99999999999999999999P"));
        assert!(hand_counts_are_small("18p2b"));
    }
}
