mod certificate;
mod fixture;

use serde_json::{Value, json};

use self::fixture::{Package, encode};
use super::manifest::{hex, sha256};
use super::{ParsedPackage, descriptor, parse_package_bytes};
use crate::NnueError;
use crate::aonly::{BASE_INPUTS, BUCKETS, HIDDEN, PROGRESS_INPUTS, WIDTH};

/// The message of the rejection, which must be an `InvalidFormat`.
fn rejection(result: Result<ParsedPackage, NnueError>) -> String {
    match result {
        Err(NnueError::InvalidFormat { reason }) => reason,
        Err(other) => panic!("unexpected error {other}"),
        Ok(_) => panic!("package was accepted"),
    }
}

#[track_caller]
fn assert_rejected(result: Result<ParsedPackage, NnueError>, expected: &str) {
    let reason = rejection(result);
    assert!(reason.contains(expected), "{reason:?} lacks {expected:?}");
}

#[test]
fn evaluation_spec_hash_is_golden() {
    assert_eq!(
        hex(&descriptor::evaluation_spec_hash()),
        "b82e7ecc070e3810a6bbf7ca4fa1d840649802fbfcf5706e1478203bbbf995e2"
    );
}

#[test]
fn tensors_are_decoded_into_kernel_layouts() {
    let mut package = Package::new();
    // ft_base_weight[2][3], ft_bias[5], psqt_weight[7][1].
    package.set("ft_base_weight", 2 * WIDTH + 3, &[(-5_i8).cast_unsigned()]);
    package.set("ft_bias", 5 * 2, &(-300_i16).to_le_bytes());
    package.set(
        "psqt_weight",
        (7 * BUCKETS + 1) * 4,
        &(-9_i32).to_le_bytes(),
    );
    // Bucket 3, output 2, input 9: chunk 2, byte 1.
    package.set("fc0_weight", (3 * HIDDEN + 2) * WIDTH + 9, &[11]);
    package.set("fc0_bias", (3 * HIDDEN + 2) * 4, &12_i32.to_le_bytes());
    package.set("fc1_weight", (7 * HIDDEN + 31) * 64 + 63, &[13]);
    package.set("fc1_bias", (7 * HIDDEN + 31) * 4, &14_i32.to_le_bytes());
    package.set("fc2_weight", 6 * 128 + 127, &[15]);
    package.set("fc2_bias", 6 * 4, &16_i32.to_le_bytes());

    let parsed = package.parse().unwrap();
    assert_eq!(parsed.digest, sha256(&package.bytes()));
    assert_eq!(parsed.ft_base_weight.len(), BASE_INPUTS);
    assert_eq!(parsed.ft_base_weight[2].0[3], -5);
    assert_eq!(parsed.ft_bias.0[5], -300);
    assert_eq!(parsed.psqt_weight.len(), BASE_INPUTS);
    assert_eq!(parsed.psqt_weight[7][1], -9);
    assert_eq!(parsed.progress_weights.len(), PROGRESS_INPUTS);
    assert_eq!(parsed.progress_weights[..2], [-5, -4]);
    assert_eq!((parsed.fc0.len(), parsed.fc1.len()), (BUCKETS, BUCKETS));
    assert_eq!(parsed.fc0[3].len(), WIDTH * HIDDEN);
    assert_eq!(parsed.fc0[3][2 * HIDDEN * 4 + 2 * 4 + 1], 11);
    assert_eq!(parsed.fc0_bias[3][2], 12);
    assert_eq!(parsed.fc1[7].len(), 64 * HIDDEN);
    assert_eq!(parsed.fc1[7][15 * HIDDEN * 4 + 31 * 4 + 3], 13);
    assert_eq!(parsed.fc1_bias[7][31], 14);
    assert_eq!(parsed.fc2.len(), BUCKETS);
    assert_eq!(parsed.fc2[6][127], 15);
    assert_eq!(parsed.fc2_bias, [0, 0, 0, 0, 0, 0, 16, 0]);
}

#[test]
fn header_is_enforced() {
    let package = Package::new();
    let good = package.bytes();
    package.parse_bytes(&good).unwrap();
    assert_rejected(package.parse_bytes(&good[..27]), "shorter");
    assert_rejected(package.parse_bytes(&[]), "shorter");

    let patched = |at: usize, value: &[u8]| {
        let mut bytes = good.clone();
        bytes[at..at + value.len()].copy_from_slice(value);
        package.parse_bytes(&bytes)
    };
    assert_rejected(patched(0, b"X"), "magic");
    assert_rejected(patched(8, &[2]), "version");
    assert_rejected(patched(10, &[1]), "flags");
    assert_rejected(patched(12, &u64::MAX.to_le_bytes()), "too large");
    assert_rejected(patched(20, &u64::MAX.to_le_bytes()), "too large");
    assert_rejected(patched(20, &0_u64.to_le_bytes()), "trailing");

    let mut trailing = good.clone();
    trailing.push(0);
    assert_rejected(package.parse_bytes(&trailing), "trailing");
    assert_rejected(package.parse_bytes(&good[..good.len() - 1]), "truncated");
}

#[test]
fn manifest_must_be_canonical_json() {
    let package = Package::new();
    let manifest = serde_json::to_string(&package.manifest).unwrap();
    let parse = |text: String| package.parse_bytes(&encode(text.as_bytes(), &package.payload));
    let replaced = |from: &str, to: &str| {
        assert!(manifest.contains(from), "{from}");
        parse(manifest.replacen(from, to, 1))
    };
    // Swapped keys: this also notices `serde_json/preserve_order` being switched on.
    assert_rejected(
        replaced(
            r#""denominator":256,"numerator":255"#,
            r#""numerator":255,"denominator":256"#,
        ),
        "not canonical",
    );
    assert_rejected(replaced(":", ": "), "not canonical");
    assert_rejected(replaced("synthetic", r"s\u0079nthetic"), "not canonical");
    assert_rejected(
        replaced(
            r#""schema_version":1"#,
            r#""schema_version":1,"schema_version":1"#,
        ),
        "not canonical",
    );
    assert_rejected(parse(format!("{manifest}\n")), "not canonical");
    assert_rejected(parse(manifest[1..].to_owned()), "not valid JSON");
    assert_rejected(parse("[".repeat(10_000)), "not valid JSON");
}

#[test]
fn every_object_has_an_exact_key_set() {
    for pointer in [
        "",
        "/provenance",
        "/evaluation_descriptor",
        "/evaluation_descriptor/feature_schema",
        "/evaluation_descriptor/feature_schema/blocks/0",
        "/evaluation_descriptor/integer_evaluation",
        "/evaluation_descriptor/integer_evaluation/activation",
        "/evaluation_descriptor/integer_evaluation/activation/first_clamp",
        "/evaluation_descriptor/integer_evaluation/engine_scale",
        "/tensors/0",
        "/tensors/0/scale",
        "/auxiliary_artifacts/0",
    ] {
        for extra in [true, false] {
            let mut package = Package::new();
            let object = package.manifest.pointer_mut(pointer).unwrap();
            let object = object.as_object_mut().unwrap();
            if extra {
                object.insert("unknown".into(), json!(1));
            } else {
                let first = object.keys().next().unwrap().clone();
                object.remove(&first);
            }
            // Keep the two tensor tables equal, so that the entry itself is what is refused.
            // `seal` is not used: it would put a removed digest back.
            if pointer.starts_with("/tensors") {
                package.manifest["evaluation_descriptor"]["tensors"] =
                    package.manifest["tensors"].clone();
            }
            // Descriptor objects are compared whole; the others are checked key by key.
            let reason = rejection(package.parse_bytes(&package.bytes()));
            assert!(
                reason.contains("exactly the keys") || reason.contains("unexpected "),
                "{pointer} extra={extra}: {reason}"
            );
        }
    }
}

#[test]
fn manifest_values_are_strict() {
    for (pointer, value, expected) in [
        ("/schema_version", json!(1.0), "schema_version"),
        ("/schema_version", json!(2), "schema_version"),
        ("/required_features", json!(["x"]), "required_features"),
        ("/provenance/export_spec_hash", json!("AB"), "provenance"),
        (
            "/provenance/source_dataset_identity",
            json!(1),
            "provenance",
        ),
        ("/evaluation_descriptor/recipe_id", json!("x"), "recipe_id"),
        (
            "/evaluation_descriptor/recipe_version",
            json!(1.0),
            "recipe_version",
        ),
        (
            "/evaluation_descriptor/feature_schema/version",
            json!(1.0),
            "feature_schema",
        ),
        (
            "/evaluation_descriptor/integer_evaluation/output_multiplier",
            json!(9600.0),
            "integer_evaluation",
        ),
        ("/tensors/0/shape", json!([2344.0, 1024]), "shape"),
        ("/tensors/1/dtype", json!("i8"), "dtype"),
        ("/tensors/1/name", json!("x"), "name"),
        ("/tensors/2/scale/denominator", json!(9600.0), "scale"),
        ("/tensors/0/offset", json!(0.0), "offset"),
        ("/tensors/0/offset", json!(-1), "offset"),
        ("/tensors/0/padding", json!(0.0), "padding"),
        ("/auxiliary_artifacts/0/name", json!("x"), "artifact name"),
        ("/auxiliary_artifacts/0/media_type", json!(""), "media_type"),
        ("/auxiliary_artifacts", json!([]), "kp-progress.bin"),
    ] {
        let mut package = Package::new();
        *package.manifest.pointer_mut(pointer).unwrap() = value;
        assert_rejected(package.parse(), expected);
    }

    let mut package = Package::new();
    package.manifest["tensors"].as_array_mut().unwrap().pop();
    assert_rejected(package.parse(), "nine tensors");

    let mut package = Package::new();
    package.seal();
    package.manifest["tensors"][0]["offset"] = json!(1);
    assert_rejected(package.parse_bytes(&package.bytes()), "tables");
}

#[test]
fn digests_are_enforced() {
    let zero = "0".repeat(64);
    for (pointer, expected) in [
        ("/evaluation_spec_hash", "evaluation_spec_hash"),
        ("/payload_digest", "payload digest"),
        ("/tensors/8/digest", "fc2_bias: digest"),
        ("/auxiliary_artifacts/0/digest", "kp-progress.bin: digest"),
    ] {
        let mut package = Package::new();
        *package.manifest.pointer_mut(pointer).unwrap() = Value::String(zero.clone());
        if pointer.starts_with("/tensors") {
            package.manifest["evaluation_descriptor"]["tensors"] =
                package.manifest["tensors"].clone();
        }
        assert_rejected(package.parse_bytes(&package.bytes()), expected);
    }
}

#[test]
fn entry_ranges_are_enforced() {
    let at = |pointer: &str, value: u64, expected: &str| {
        let mut package = Package::new();
        *package.manifest.pointer_mut(pointer).unwrap() = json!(value);
        assert_rejected(package.parse(), expected);
    };
    at("/tensors/0/offset", u64::MAX, "outside the payload");
    at("/tensors/8/length", 1 << 40, "outside the payload");
    at("/tensors/1/offset", 0, "overlap");
    at("/tensors/8/length", 31, "shape and padding");
    at("/tensors/8/padding", u64::MAX, "shape and padding");

    // fc2_bias followed by four bytes of padding, then four unclaimed bytes.
    let padded = |first: u8, second: u8| {
        let mut package = Package::new();
        let start = package.artifact_offset();
        package
            .payload
            .splice(start..start, [first, 0, 0, 0, second, 0, 0, 0]);
        package.manifest["tensors"][8]["length"] = json!(36);
        package.manifest["tensors"][8]["padding"] = json!(4);
        package.manifest["auxiliary_artifacts"][0]["offset"] = json!(start + 8);
        package.parse()
    };
    padded(0, 0).unwrap();
    assert_rejected(padded(1, 0), "padding is not zero");
    assert_rejected(padded(0, 1), "outside the entries");

    let mut package = Package::new();
    package.payload.push(1);
    assert_rejected(package.parse(), "outside the entries");
}

#[test]
fn progress_artifact_is_enforced() {
    // Without the test's substitute digest, a well-formed artifact is still refused.
    let package = Package::new();
    assert_rejected(parse_package_bytes(&package.bytes()), "fixed progress");

    for (at, expected) in [
        (0, "magic"),
        (8, "header"),
        (12, "header"),
        (16, "header"),
        (20, "header"),
        (31, "header"),
    ] {
        let mut package = Package::new();
        let offset = package.artifact_offset();
        package.payload[offset + at] ^= 1;
        assert_rejected(package.parse(), expected);
    }

    let mut package = Package::new();
    package.payload.pop();
    let length = package.payload.len() - package.artifact_offset();
    package.manifest["auxiliary_artifacts"][0]["length"] = json!(length);
    package.seal();
    assert_rejected(
        super::parse_pinned(&package.bytes(), &hex(&[0; 32])),
        "wrong length",
    );
}

/// Against the real network, when `ATTIC_AONLY_MODEL` names it.
#[test]
fn real_model_parses() {
    let Some(path) = std::env::var_os("ATTIC_AONLY_MODEL") else {
        return;
    };
    let mut path = std::path::PathBuf::from(path);
    if path.is_dir() {
        path.push("nn.bin");
    }
    let bytes = std::fs::read(path).unwrap();
    let parsed = parse_package_bytes(&bytes).unwrap();
    assert_eq!(parsed.digest, sha256(&bytes));
    assert_eq!(parsed.ft_base_weight.len(), BASE_INPUTS);
    assert_eq!(parsed.progress_weights.len(), PROGRESS_INPUTS);
    assert!(parsed.fc0.iter().all(|fc0| fc0.len() == WIDTH * HIDDEN));
}
