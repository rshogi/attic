//! Run the USI regression in its own Cargo feature graph. KP256 cannot be
//! unified with other evaluation shapes or the default quick-draw rule.
use std::process::Command;

#[test]
fn yaneuraou_10_search_parity() {
    let status = Command::new(env!("CARGO"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([
            "test",
            "--locked",
            "--profile",
            "parity",
            "-p",
            "attic-protocol",
            "--test",
            "yaneuraou_parity",
            "--no-default-features",
            "--features",
            "nnue_kp_256x2_32_32,yo10,ref_check_time",
        ])
        .status()
        .expect("run KP256 search tests");
    assert!(status.success(), "YaneuraOu 10 search regression failed");
}
