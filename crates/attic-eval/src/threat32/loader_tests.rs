//! Tests for [`super::read_sections_with`] on small synthetic containers (the section
//! sizes of the real bundle are hundreds of megabytes) and, optionally, the real `nn.bin`.

use super::*;

const SMALL: [Spec; 3] = [
    Spec {
        name: "manifest.json",
        min: 1,
        max: 1 << 20,
    },
    Spec {
        name: "a.bin",
        min: 5,
        max: 5,
    },
    Spec {
        name: "b.bin",
        min: 1,
        max: 100,
    },
];

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn manifest(files: &[(&str, &[u8])], format: &str) -> Vec<u8> {
    let body: Vec<String> = files
        .iter()
        .map(|(n, d)| {
            format!(
                r#""{n}":{{"size":{},"sha256":"{}"}}"#,
                d.len(),
                hex(&Sha256::digest(d))
            )
        })
        .collect();
    format!(
        r#"{{"format":"{format}","extra":[1,{{"x":null}}],"files":{{{}}}}}"#,
        body.join(",")
    )
    .into_bytes()
}

/// Packs `(name, bytes)` sections exactly as the Python packer does.
fn pack(sections: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let count = sections.len() as u64;
    let mut offset = (128 + count * 112).div_ceil(64) * 64;
    let mut dir = Vec::new();
    let mut data = vec![0u8; offset as usize - (128 + count as usize * 112)];
    for (name, bytes) in sections {
        let mut entry = [0u8; 112];
        entry[..name.len()].copy_from_slice(name.as_bytes());
        entry[64..72].copy_from_slice(&offset.to_le_bytes());
        entry[72..80].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
        entry[80..].copy_from_slice(&Sha256::digest(bytes));
        dir.extend_from_slice(&entry);
        data.extend_from_slice(bytes);
        let end = offset + bytes.len() as u64;
        let next = end.div_ceil(64) * 64;
        data.resize(data.len() + (next - end) as usize, 0);
        offset = next;
    }
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&128u32.to_le_bytes());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&112u32.to_le_bytes());
    out.extend_from_slice(&128u64.to_le_bytes());
    out.extend_from_slice(&(dir.len() as u64).to_le_bytes());
    out.extend_from_slice(&[0u8; 8]); // total_size, patched below
    out.extend_from_slice(&64u64.to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&dir));
    out.extend_from_slice(&[0u8; 32]);
    out.extend_from_slice(&dir);
    out.extend_from_slice(&data);
    // The file ends exactly at the end of the last section: drop its trailing padding.
    let last = &sections[sections.len() - 1].1;
    let pad = (64 - last.len() % 64) % 64;
    out.truncate(out.len() - pad);
    let total = out.len() as u64;
    out[48..56].copy_from_slice(&total.to_le_bytes());
    out
}

fn good_sections() -> Vec<(&'static str, Vec<u8>)> {
    let (a, b) = (b"hello".to_vec(), vec![7u8; 70]);
    let m = manifest(&[("a.bin", &a), ("b.bin", &b)], FORMAT_OK);
    vec![("manifest.json", m), ("a.bin", a), ("b.bin", b)]
}

const FORMAT_OK: &str = "nagisa-v5-yaneuraou-raw-1";

fn read(bytes: &[u8]) -> Result<HashMap<String, &[u8]>, String> {
    read_sections_with(bytes, &SMALL)
}

fn err(bytes: &[u8]) -> String {
    read(bytes).expect_err("expected the container to be rejected")
}

/// Re-hashes the directory after a test edits it, so that only the edit is wrong.
fn fix_dir_hash(bytes: &mut [u8]) {
    let size = le64(&bytes[40..]) as usize;
    let digest = Sha256::digest(&bytes[128..128 + size]);
    bytes[64..96].copy_from_slice(&digest);
}

#[test]
fn accepts_a_valid_container() {
    let sections = good_sections();
    let bytes = pack(&sections);
    let read = read(&bytes).unwrap();
    assert_eq!(read.len(), 3);
    for (name, data) in &sections {
        assert_eq!(read[*name], data.as_slice());
    }
}

#[test]
fn header_corruption() {
    let good = pack(&good_sections());
    let edit = |at: usize, v: u8| {
        let mut b = good.clone();
        b[at] ^= v;
        b
    };
    assert_eq!(err(&good[..100]), "truncated header");
    assert_eq!(err(&edit(0, 1)), "bad magic");
    assert_eq!(err(&edit(16, 1)), "unsupported version");
    assert_eq!(err(&edit(20, 1)), "bad header fields");
    assert_eq!(err(&edit(28, 1)), "bad header fields");
    assert_eq!(err(&edit(32, 1)), "bad header fields");
    assert_eq!(err(&edit(56, 1)), "bad header fields");
    assert_eq!(err(&edit(100, 1)), "non-zero reserved header bytes");
    assert_eq!(err(&edit(24, 1)), "bad section count / directory size");
    assert_eq!(err(&edit(40, 1)), "bad section count / directory size");
    assert_eq!(
        err(&edit(48, 1)),
        "total size mismatch (truncated or trailing data)"
    );
    assert_eq!(err(&edit(70, 1)), "directory sha256 mismatch");
}

#[test]
fn truncation_and_trailing_data() {
    let good = pack(&good_sections());
    assert!(err(&good[..good.len() - 1]).contains("total size mismatch"));
    let mut longer = good.clone();
    longer.push(0);
    assert!(err(&longer).contains("total size mismatch"));
    // Trailing bytes that the header also claims: total_size matches, last section does not end it.
    let mut claimed = good.clone();
    claimed.extend_from_slice(&[0u8; 8]);
    let total = claimed.len() as u64;
    claimed[48..56].copy_from_slice(&total.to_le_bytes());
    assert_eq!(err(&claimed), "trailing data after last section");
}

#[test]
fn section_corruption_is_caught_by_sha256() {
    let good = pack(&good_sections());
    let mut bytes = good.clone();
    let at = good.len() - 3; // inside b.bin
    bytes[at] ^= 1;
    assert_eq!(err(&bytes), "sha256 mismatch in section b.bin");
    let mut bytes = good.clone();
    let a = bytes.windows(5).position(|w| w == b"hello").unwrap();
    bytes[a] = b'j';
    assert_eq!(err(&bytes), "sha256 mismatch in section a.bin");
}

#[test]
fn non_zero_padding_is_rejected() {
    let good = pack(&good_sections());
    let a = good.windows(5).position(|w| w == b"hello").unwrap();
    let mut bytes = good;
    bytes[a + 5] = 1; // padding after a.bin
    assert_eq!(err(&bytes), "non-zero padding");
}

#[test]
fn directory_entry_validation() {
    let good = pack(&good_sections());
    let entry = |i: usize| 128 + i * 112;
    let rename = |i: usize, name: &[u8]| {
        let mut b = good.clone();
        b[entry(i)..entry(i) + 64].fill(0);
        b[entry(i)..entry(i) + name.len()].copy_from_slice(name);
        fix_dir_hash(&mut b);
        b
    };
    assert_eq!(err(&rename(1, b"../a.bin")), "unsafe section name");
    assert_eq!(err(&rename(1, b"x\\y")), "unsafe section name");
    assert_eq!(err(&rename(1, b"..")), "unsafe section name");
    assert_eq!(err(&rename(1, b"")), "unsafe section name");
    assert_eq!(err(&rename(1, b"b.bin")), "duplicate section name");
    assert_eq!(err(&rename(1, b"other.bin")), "missing section a.bin");
    let mut padded = rename(1, b"a.bin");
    padded[entry(1) + 40] = b'x'; // junk after the NUL terminator
    fix_dir_hash(&mut padded);
    assert_eq!(err(&padded), "malformed section name padding");
    let mut offset = good.clone();
    offset[entry(1) + 64] ^= 64;
    fix_dir_hash(&mut offset);
    assert_eq!(err(&offset), "non-canonical section offset");
    let mut huge = good.clone();
    huge[entry(2) + 72..entry(2) + 80].copy_from_slice(&u64::MAX.to_le_bytes());
    fix_dir_hash(&mut huge);
    assert_eq!(err(&huge), "section beyond end of file");
    let mut first = good.clone();
    first[entry(0)..entry(0) + 13].copy_from_slice(b"a.bin\0\0\0\0\0\0\0\0");
    first[entry(1)..entry(1) + 13].copy_from_slice(b"manifest.json");
    fix_dir_hash(&mut first);
    let loose = [Spec {
        name: "a.bin",
        min: 0,
        max: 1 << 20,
    }; 1];
    let loose = [
        loose[0],
        Spec {
            name: "manifest.json",
            min: 0,
            max: 1 << 20,
        },
        SMALL[2],
    ];
    assert_eq!(
        read_sections_with(&first, &loose).unwrap_err(),
        "first section must be manifest.json"
    );
}

#[test]
fn required_names_and_sizes() {
    let sections = good_sections();
    // Wrong size: a.bin must be exactly 5 bytes.
    let mut wrong = sections.clone();
    wrong[1].1 = b"hello!".to_vec();
    wrong[0].1 = manifest(&[("a.bin", &wrong[1].1), ("b.bin", &wrong[2].1)], FORMAT_OK);
    assert_eq!(err(&pack(&wrong)), "wrong size for section a.bin");
    // Unknown extra section.
    let mut extra = sections.clone();
    extra.push(("c.bin", vec![1]));
    assert_eq!(err(&pack(&extra)), "unexpected section count");
    // Right count, but a required name is replaced.
    let mut renamed = sections.clone();
    renamed[2].0 = "c.bin";
    assert_eq!(err(&pack(&renamed)), "missing section b.bin");
    // The real bundle's sizes are enforced by the default entry point.
    assert!(read_sections(&pack(&sections)).is_err());
}

#[test]
fn manifest_must_agree_with_the_directory() {
    let sections = good_sections();
    let (a, b) = (&sections[1].1, &sections[2].1);
    let with = |m: Vec<u8>| {
        let mut s = sections.clone();
        s[0].1 = m;
        err(&pack(&s))
    };
    let ok = [("a.bin", a.as_slice()), ("b.bin", b.as_slice())];
    assert_eq!(
        with(manifest(&ok, "other-format")),
        "manifest format mismatch"
    );
    let swapped = [("b.bin", b.as_slice()), ("a.bin", a.as_slice())];
    assert_eq!(
        with(manifest(&swapped, FORMAT_OK)),
        "manifest file list/order differs from directory"
    );
    // An untrusted name never reaches the message, whatever it holds.
    let hostile = [("evil\\nbadkey", a.as_slice()), ("b.bin", b.as_slice())];
    let message = with(manifest(&hostile, FORMAT_OK));
    assert!(
        !message.contains("evil") && !message.contains('\n'),
        "{message}"
    );
    assert_eq!(
        with(manifest(&ok[..1], FORMAT_OK)),
        "manifest file list does not match sections"
    );
    let tampered = String::from_utf8(manifest(&ok, FORMAT_OK)).unwrap();
    let wrong_size = tampered.replacen(r#""size":5"#, r#""size":6"#, 1);
    assert!(with(wrong_size.into_bytes()).contains("manifest size differs"));
    let sha = hex(&Sha256::digest(a));
    let wrong_sha = tampered.replacen(&sha, &sha.replace(&sha[..1], "f"), 1);
    assert!(with(wrong_sha.into_bytes()).contains("manifest sha256 differs"));
    let upper = tampered.replacen(&sha, &sha.to_uppercase(), 1);
    assert!(with(upper.into_bytes()).contains("manifest sha256 differs"));
    let dup = tampered.replacen(r#""a.bin""#, r#""b.bin""#, 1);
    assert!(with(dup.into_bytes()).contains("duplicate file names"));
    let two_formats = tampered.replacen('{', r#"{"format":"x","#, 1);
    assert!(with(two_formats.into_bytes()).contains("not valid"));
    // Duplicate size / sha256 fields, plain or spelled with escapes, in the first or second file.
    let sha_field = format!(r#""sha256":"{sha}""#);
    for (field, extra) in [
        (r#""size":5"#, r#""size":5"#),
        (r#""size":5"#, r#""si\u007ae":6"#),
        (r#""size":5"#, r#""\u0073ize":5"#),
        (sha_field.as_str(), sha_field.as_str()),
        (sha_field.as_str(), r#""sha\u0032\u0035\u0036":"00""#),
    ] {
        let doubled = tampered.replacen(field, &format!("{field},{extra}"), 1);
        assert_ne!(doubled, tampered);
        assert!(
            with(doubled.into_bytes()).contains("not valid"),
            "{field} / {extra}"
        );
    }
    let bsha = hex(&Sha256::digest(b));
    let doubled_b = tampered.replacen(r#""size":70"#, r#""size":70,"s\u0069ze":70"#, 1);
    assert!(with(doubled_b.into_bytes()).contains("not valid"), "{bsha}");
    // Duplicates nested deeper, or in other files' unrelated fields, are not metadata.
    let nested = tampered.replacen(r#""size":5"#, r#""size":5,"n":{"size":1,"size":2}"#, 1);
    assert!(
        read(&{
            let mut s = sections.clone();
            s[0].1 = nested.into_bytes();
            pack(&s)
        })
        .is_ok()
    );
    let float_size = tampered.replacen(r#""size":5"#, r#""size":5.0"#, 1);
    assert!(with(float_size.into_bytes()).contains("not valid"));
    assert!(with(b"not json".to_vec()).contains("not valid"));
    assert!(with(vec![b'{', 0xff, b'}']).contains("UTF-8"));
    assert!(with(br#"{"format":"nagisa-v5-yaneuraou-raw-1"}"#.to_vec()).contains("not valid"));
}

/// The plaintext bundle converted by `convert_nagisa_to_nn_bin.py`. About 370 MB, so it is
/// opt-in: `cargo test --release -- --ignored real_nn_bin`.
#[test]
#[ignore = "needs the 370 MB nn.bin"]
fn real_nn_bin() {
    let path = std::env::var_os("NAGISA_NN_BIN").expect("set NAGISA_NN_BIN to the model path");
    let bytes = std::fs::read(path).expect("cannot read NAGISA_NN_BIN");
    let sections = read_sections(&bytes).expect("real nn.bin must validate");
    assert_eq!(sections.len(), REQUIRED.len());
    for spec in &REQUIRED {
        assert!(
            sections[spec.name].len() as u64 >= spec.min,
            "{}",
            spec.name
        );
    }
    assert_eq!(sections["ft-bias-int16.bin"].len(), 2048);
    // Flipping one byte of the largest section must be caught by its SHA-256.
    let mut bad = bytes;
    let at = bad.len() / 2;
    bad[at] ^= 1;
    assert!(read_sections(&bad).unwrap_err().contains("sha256 mismatch"));
}
