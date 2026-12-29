//! Reproducible, non-trained YaneuraOu 10 networks. Also used for fixture capture.
use std::{fs, path::Path};

pub fn write(dir: &Path, name: &str) {
    let (rows, width, first, second, stacks, ft_hash, net_hash): (
        usize,
        usize,
        usize,
        usize,
        usize,
        u32,
        u32,
    ) = match name {
        "kp128" => (1710, 128, 32, 32, 1, 0x3f5716ff, 0x63337136),
        "kp256" => (1710, 256, 32, 32, 1, 0x3f5715ff, 0x63337156),
        "halfkp128" => (125388, 128, 32, 32, 1, 0x5d69d4b8, 0x63337136),
        "halfkp256" => (125388, 256, 32, 32, 1, 0x5d69d7b8, 0x63337156),
        "halfkp768" => (125388, 768, 16, 64, 1, 0x5d69d3b8, 0x6333719a),
        "halfkp1024" => (125388, 1024, 8, 32, 1, 0x5d69ddb8, 0x63336a54),
        "halfkp512" => (125388, 512, 8, 64, 1, 0x5d69d1b8, 0x633376a4),
        "halfkpe9" => (1128492, 256, 32, 32, 1, 0x5d69d7b8, 0x63337156),
        "sfnn1536" => (73305, 1536, 16, 32, 9, 0x5f134ab8, 0x6333718a),
        "sfnn1024" => (73305, 1024, 16, 64, 8, 0x5f134ab8, 0x6333718a),
        "sfnn2304" => (73305, 2304, 16, 64, 8, 0x5f134ab8, 0x6333718a),
        "ka2048" => (1791, 2048, 8, 64, 8, 0x5f134ab8, 0x6333718a),
        "ka4096" => (1791, 4096, 8, 64, 8, 0x5f134ab8, 0x6333718a),
        _ => panic!("unknown parity shape {name}"),
    };
    let sfnn = stacks > 1;
    let mut out = Vec::with_capacity((rows + 1) * width * if sfnn { 1 } else { 2 } + 512 * 1024);
    let arch = format!("Synthetic {name}{{LayerStack={stacks}}}");
    for word in [0x7af32f16, ft_hash ^ net_hash, arch.len() as u32] {
        out.extend(word.to_le_bytes());
    }
    out.extend(arch.as_bytes());
    out.extend(ft_hash.to_le_bytes());
    let mut seed = 1u32;
    let mut weight = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 28) as i8 - 8
    };
    if sfnn {
        // Signed LEB128, one byte per coefficient.
        for (count, bias) in [(width, 44), (rows * width, 0)] {
            out.extend(b"COMPRESSED_LEB128");
            out.extend((count as u32).to_le_bytes());
            out.extend((0..count).map(|_| (weight() + bias) as u8 & 127));
        }
    } else {
        for _ in 0..(rows + 1) * width {
            out.extend(i16::from(weight()).to_le_bytes());
        }
    }
    let input = if sfnn { width } else { width * 2 };
    for _ in 0..stacks {
        out.extend(net_hash.to_le_bytes());
        for (inputs, outputs, scale) in [
            (input, first, if sfnn { 3 } else { 1 }),
            (32, second, 8),
            (second, 1, 8),
        ] {
            for _ in 0..outputs {
                out.extend((if sfnn { 1800_i32 } else { 0 }).to_le_bytes());
            }
            out.extend((0..inputs * outputs).map(|_| (weight() * scale) as u8));
        }
    }
    fs::write(dir.join("nn.bin"), out).unwrap();
    if stacks == 8 {
        let progress: Vec<_> = (0..81 * 1548)
            .flat_map(|_| (f64::from(weight()) / 32.0).to_le_bytes())
            .collect();
        fs::write(dir.join("progress.bin"), progress).unwrap();
    }
}
