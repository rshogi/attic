//! `manifest.json` validation for the NAGISA-NNBIN container (port of `nn_manifest.cpp`).
//!
//! The manifest must be valid UTF-8 JSON with `format == "nagisa-v5-yaneuraou-raw-1"` and a
//! `files` object that lists the directory's sections after `manifest.json`: the same
//! names in the same order, with equal sizes (integers up to 2^53) and lowercase-hex
//! SHA-256 values. Duplicate names under `files` and duplicate `format`/`files` keys are
//! rejected, as are duplicate `size` / `sha256` fields in one file's metadata (compared after
//! unescaping, so `"si\u007ae"` counts as `size`). `serde_json::Value` sorts object keys, so the order and the duplicates are read
//! from the text with [`files_keys`], which only runs once the text is known to be valid JSON.

use serde_json::Value;

const FORMAT: &str = "nagisa-v5-yaneuraou-raw-1";

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Top-level and `files` keys in text order, or `None` on a duplicate `format` / `files`
/// key or a duplicate `size` / `sha256` key inside one file's metadata. Requires `text` to be valid JSON (string ends and nesting are not re-checked).
fn files_keys(text: &str) -> Option<Vec<String>> {
    let b = text.as_bytes();
    let (mut stack, mut names) = (Vec::<u8>::new(), Vec::<String>::new());
    let (mut top, mut formats, mut files) = (String::new(), 0, 0);
    let (mut sizes, mut shas) = (0, 0);
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'{' | b'[' => {
                stack.push(b[i]);
                if stack.len() == 3 {
                    (sizes, shas) = (0, 0); // a new file's metadata object
                }
            }
            b'}' | b']' => {
                stack.pop();
            }
            b'"' => {
                let start = i;
                i += 1;
                while b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                let after = text[i + 1..].trim_start().as_bytes().first();
                if after == Some(&b':') && stack.last() == Some(&b'{') {
                    let key: String = serde_json::from_str(&text[start..=i]).ok()?;
                    match stack.len() {
                        1 => {
                            formats += usize::from(key == "format");
                            files += usize::from(key == "files");
                            top = key;
                        }
                        2 if top == "files" => names.push(key),
                        3 if top == "files" => {
                            sizes += usize::from(key == "size");
                            shas += usize::from(key == "sha256");
                            if sizes > 1 || shas > 1 {
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    (formats <= 1 && files <= 1).then_some(names)
}

/// Checks the manifest against the directory's non-manifest sections `(name, size, sha256)`.
pub(super) fn validate(data: &[u8], sections: &[(&str, u64, [u8; 32])]) -> Result<(), String> {
    let text = std::str::from_utf8(data).map_err(|_| "manifest.json is not valid UTF-8")?;
    let bad = || "manifest.json is not valid or lacks format/files".to_string();
    let root: Value = serde_json::from_str(text).map_err(|_| bad())?;
    let format = root.get("format").and_then(Value::as_str).ok_or_else(bad)?;
    let files = root
        .get("files")
        .and_then(Value::as_object)
        .ok_or_else(bad)?;
    let order = files_keys(text).ok_or_else(bad)?;
    if order.len() != files.len() {
        return Err("manifest has duplicate file names".into());
    }
    if format != FORMAT {
        return Err("manifest format mismatch".into());
    }
    if files.is_empty() || files.len() != sections.len() {
        return Err("manifest file list does not match sections".into());
    }
    for (listed, &(name, size, sha256)) in order.iter().zip(sections) {
        if listed != name {
            // The listed name is untrusted manifest text; keep it out of the message, which is
            // printed on a USI `info string` line.
            return Err("manifest file list/order differs from directory".into());
        }
        let meta = files[name].as_object().ok_or_else(bad)?;
        let listed_size = meta.get("size").and_then(Value::as_u64).ok_or_else(bad)?;
        let listed_sha = meta.get("sha256").and_then(Value::as_str).ok_or_else(bad)?;
        if listed_size > 1 << 53 {
            return Err(bad());
        }
        if listed_size != size {
            return Err(format!("manifest size differs from section: {name}"));
        }
        if listed_sha != hex(&sha256) {
            return Err(format!("manifest sha256 differs from section: {name}"));
        }
    }
    Ok(())
}
