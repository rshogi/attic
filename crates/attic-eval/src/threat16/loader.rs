//! Streaming binary loaders for `EvalDir/nn.bin` (`0x7AF32F21`) and `EvalDir/progress.bin`.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use attic_storage::{ArenaLayout, LargePageArena};

use crate::types::NnueError;

use super::model::{
    AlignedRow, FC_HASH, FT_HASH, FT_WIDTH, Head, L1_OUT, L2_IN, L2_OUT, Model, NO_WIDE,
    NUM_BUCKETS, PIECE_ROWS, PROGRESS_SIZE, PROGRESS_UNIT, THREAT_ROWS, VERSION, WideIds,
    next_model_id, prepare_sparse,
};

impl Model {
    pub fn load(nn_bin: &Path, progress_bin: &Path) -> Result<Self, NnueError> {
        let io_nn = |source| NnueError::Io {
            path: nn_bin.display().to_string(),
            source,
        };
        let file = File::open(nn_bin).map_err(io_nn)?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut model = Self::load_nn_from_reader(&mut reader, &nn_bin.display().to_string())?;
        model.load_progress_file(progress_bin)?;
        Ok(model)
    }

    pub fn load_from_slices(nn_bytes: &[u8], progress_bytes: &[u8]) -> Result<Self, NnueError> {
        let mut cursor = std::io::Cursor::new(nn_bytes);
        let mut model = Self::load_nn_from_reader(&mut cursor, "<memory:nn.bin>")?;
        model.load_progress_bytes(progress_bytes, "<memory:progress.bin>")?;
        Ok(model)
    }

    fn load_nn_from_reader<R: Read>(r: &mut R, path_str: &str) -> Result<Self, NnueError> {
        let fail = |reason: &str| NnueError::InvalidFormat {
            reason: format!("{reason}: {path_str}"),
        };

        if !cfg!(target_endian = "little") {
            return Err(fail("little-endian host required"));
        }

        let version = read_u32(r).map_err(|_| fail("not an evaluation file for this engine"))?;
        if version != VERSION {
            return Err(fail("not an evaluation file for this engine"));
        }
        let net_hash = read_u32(r).map_err(|_| fail("not an evaluation file for this engine"))?;
        let arch_len = read_u32(r).map_err(|_| fail("not an evaluation file for this engine"))?;
        if arch_len == 0 || arch_len > 4096 {
            return Err(fail("not an evaluation file for this engine"));
        }
        let mut arch = vec![0u8; arch_len as usize];
        r.read_exact(&mut arch)
            .map_err(|_| fail("not an evaluation file for this engine"))?;
        let num_buckets =
            read_u32(r).map_err(|_| fail("not an evaluation file for this engine"))?;
        let ft_hash = read_u32(r).map_err(|_| fail("not an evaluation file for this engine"))?;
        if net_hash != (FT_HASH ^ FC_HASH)
            || ft_hash != FT_HASH
            || num_buckets != NUM_BUCKETS as u32
        {
            return Err(fail("the evaluation file is for a different network"));
        }

        let mut bias = AlignedRow::ZERO;
        read_leb128_rows_stream(r, 1, |_, row| {
            bias = *row;
        })
        .map_err(|_| fail("broken evaluation file (bias)"))?;

        let mut layout = ArenaLayout::new();
        let narrow_sec = layout.reserve::<i8>(PIECE_ROWS * FT_WIDTH);
        let threats_sec = layout.reserve::<i8>(THREAT_ROWS * FT_WIDTH);
        let mut arena = LargePageArena::new(&layout);

        let mut wide: Vec<AlignedRow> = Vec::new();
        let mut wide_row_ids: Vec<u32> = Vec::new();
        {
            let narrow_mut = arena.slice_mut(narrow_sec);
            read_leb128_rows_stream(r, PIECE_ROWS, |i, row| {
                let dst = &mut narrow_mut[i * FT_WIDTH..(i + 1) * FT_WIDTH];
                if row.0.iter().all(|&x| (-128..=127).contains(&x)) {
                    for (d, &v) in dst.iter_mut().zip(row.0.iter()) {
                        *d = v as i8;
                    }
                } else {
                    dst.fill(0);
                    wide.push(*row);
                    wide_row_ids.push(i as u32);
                }
            })
            .map_err(|_| fail("broken evaluation file (piece rows)"))?;
        }

        let mut wide_slot = Vec::new();
        let mut wide_ids = WideIds::default();
        let wide_count = wide_row_ids.len() as u32;
        if !wide_row_ids.is_empty() {
            wide_slot.resize(PIECE_ROWS, NO_WIDE);
            for (k, &row_id) in wide_row_ids.iter().enumerate() {
                wide_slot[row_id as usize] = k as u32;
                if k < 16 {
                    wide_ids.0[k] = row_id;
                }
            }
        }

        {
            let threats_mut = arena.slice_mut(threats_sec);
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    threats_mut.as_mut_ptr().cast::<u8>(),
                    threats_mut.len(),
                )
            };
            r.read_exact(bytes)
                .map_err(|_| fail("broken evaluation file (threat rows)"))?;
        }

        let mut heads = Vec::with_capacity(NUM_BUCKETS);
        let mut tmp_w1 = vec![0i8; L1_OUT * FT_WIDTH];
        let mut tmp_w2 = vec![0i8; L2_OUT * L2_IN];
        for _ in 0..NUM_BUCKETS {
            let hash = read_u32(r).map_err(|_| fail("broken evaluation file (layers)"))?;
            if hash != FC_HASH {
                return Err(fail("broken evaluation file (layers)"));
            }
            let mut h = Head::boxed_zeroed();
            read_i32_slice(r, &mut h.b1).map_err(|_| fail("broken evaluation file (layers)"))?;
            read_matrix_repacked(r, L1_OUT, &mut tmp_w1, &mut h.w1)
                .map_err(|_| fail("broken evaluation file (layers)"))?;
            read_i32_slice(r, &mut h.b2).map_err(|_| fail("broken evaluation file (layers)"))?;
            read_matrix_repacked(r, L2_OUT, &mut tmp_w2, &mut h.w2)
                .map_err(|_| fail("broken evaluation file (layers)"))?;
            h.b3 = read_i32(r).map_err(|_| fail("broken evaluation file (layers)"))?;
            read_i8_slice(r, &mut h.w3).map_err(|_| fail("broken evaluation file (layers)"))?;
            prepare_sparse(&mut h, &bias);
            heads.push(h);
        }

        let mut trailing = [0u8; 1];
        if r.read(&mut trailing).unwrap_or(1) != 0 {
            return Err(fail("broken evaluation file (trailing data)"));
        }

        let narrow = arena.view(narrow_sec);
        let threats = arena.view(threats_sec);

        Ok(Self {
            id: next_model_id(),
            arena,
            narrow_sec,
            threats_sec,
            bias,
            narrow,
            wide,
            wide_slot,
            wide_ids,
            wide_count,
            threats,
            heads,
            progress: Vec::new(),
            progress_units: Vec::new(),
        })
    }

    fn load_progress_file(&mut self, path: &Path) -> Result<(), NnueError> {
        let bytes = std::fs::read(path).map_err(|source| NnueError::Io {
            path: path.display().to_string(),
            source,
        })?;
        self.load_progress_bytes(&bytes, &path.display().to_string())
    }

    fn load_progress_bytes(&mut self, bytes: &[u8], path_str: &str) -> Result<(), NnueError> {
        let expected_bytes = PROGRESS_SIZE * std::mem::size_of::<f64>();
        if !cfg!(target_endian = "little") || bytes.len() != expected_bytes {
            return Err(NnueError::InvalidFormat {
                reason: format!(
                    "cannot read the progress file ({PROGRESS_SIZE} little-endian doubles are required): {path_str}"
                ),
            });
        }
        let mut progress = Vec::with_capacity(PROGRESS_SIZE);
        for chunk in bytes.as_chunks::<8>().0 {
            let v = f64::from_le_bytes(*chunk) as f32;
            if !v.is_finite() {
                return Err(NnueError::InvalidFormat {
                    reason: format!("the progress file contains a non-finite value: {path_str}"),
                });
            }
            progress.push(v);
        }

        let unit_f64 = PROGRESS_UNIT as f64;
        let mut units = Vec::with_capacity(PROGRESS_SIZE);
        let mut all_exact = true;
        for &v in &progress {
            let scaled = f64::from(v) * unit_f64;
            if v.abs() > 1.0 || scaled != scaled.trunc() {
                all_exact = false;
                break;
            }
            units.push(scaled as i64);
        }
        self.progress = progress;
        self.progress_units = if all_exact { units } else { Vec::new() };
        Ok(())
    }
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_i32_slice<R: Read>(r: &mut R, out: &mut [i32]) -> std::io::Result<()> {
    for v in out.iter_mut() {
        *v = read_i32(r)?;
    }
    Ok(())
}

fn read_i8_slice<R: Read>(r: &mut R, out: &mut [i8]) -> std::io::Result<()> {
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), out.len()) };
    r.read_exact(bytes)
}

/// Reads an `out_dim x width` row-major `i8` matrix and repacks it to `[width/4][out_dim][4]`.
fn read_matrix_repacked<R: Read>(
    r: &mut R,
    out_dim: usize,
    tmp: &mut [i8],
    dst: &mut [i8],
) -> std::io::Result<()> {
    debug_assert_eq!(tmp.len(), dst.len());
    debug_assert_eq!(dst.len() % (out_dim * 4), 0);
    let width = dst.len() / out_dim;
    read_i8_slice(r, tmp)?;
    for j in 0..out_dim {
        let src_row = j * width;
        for i in (0..width).step_by(4) {
            let dst_off = i * out_dim + j * 4;
            dst[dst_off..dst_off + 4].copy_from_slice(&tmp[src_row + i..src_row + i + 4]);
        }
    }
    Ok(())
}

/// Streams `n` rows of `FT_WIDTH` signed 16-bit LEB128 values without materializing the table.
fn read_leb128_rows_stream<R: Read, F: FnMut(usize, &AlignedRow)>(
    r: &mut R,
    n: usize,
    mut sink: F,
) -> Result<(), ()> {
    const MAGIC: &[u8] = b"COMPRESSED_LEB128";
    let mut magic = [0u8; 17];
    r.read_exact(&mut magic).map_err(|_| ())?;
    if magic != MAGIC {
        return Err(());
    }
    let size = read_u32(r).map_err(|_| ())? as usize;
    let min_size = n.checked_mul(FT_WIDTH).ok_or(())?;
    let max_size = min_size.checked_mul(3).ok_or(())?;
    if size < min_size || size > max_size {
        return Err(());
    }

    const ROW_MAX: usize = FT_WIDTH * 3;
    let mut buf = vec![0u8; 1 << 20];
    let mut pos = 0usize;
    let mut end = 0usize;
    let mut left = size;
    let mut row = Box::new(AlignedRow::ZERO);

    for i in 0..n {
        if end - pos < ROW_MAX && left > 0 {
            buf.copy_within(pos..end, 0);
            end -= pos;
            pos = 0;
            let want = left.min(buf.len() - end);
            r.read_exact(&mut buf[end..end + want]).map_err(|_| ())?;
            end += want;
            left -= want;
        }
        for slot in row.0.iter_mut() {
            let mut v: i32 = 0;
            let mut shift: u32 = 0;
            let b = loop {
                if pos == end || shift >= 21 {
                    return Err(());
                }
                let byte = buf[pos];
                pos += 1;
                v |= i32::from(byte & 0x7f) << shift;
                shift += 7;
                if (byte & 0x80) == 0 {
                    break byte;
                }
            };
            if (b & 0x40) != 0 {
                v -= 1i32 << shift;
            }
            if v < i32::from(i16::MIN) || v > i32::from(i16::MAX) {
                return Err(());
            }
            *slot = v as i16;
        }
        sink(i, &row);
    }

    if pos == end && left == 0 {
        Ok(())
    } else {
        Err(())
    }
}
