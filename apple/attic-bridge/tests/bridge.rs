//! End-to-end tests of the C ABI against a live `UsiDriver`.

mod common;

use std::ffi::CStr;
use std::ptr;

use artemis_attic::{
    MAX_COMMAND_BYTES, artemis_attic_abi_version, artemis_attic_arch_id, artemis_attic_create, artemis_attic_destroy,
    artemis_attic_send,
};
use common::Engine;

#[test]
fn abi_version_is_two() {
    assert_eq!(artemis_attic_abi_version(), 2);
}

#[test]
fn arch_id_matches_the_selected_feature() {
    // SAFETY: a static NUL-terminated string.
    let arch = unsafe { CStr::from_ptr(artemis_attic_arch_id()) }.to_str().unwrap();
    let expected = [
        (cfg!(feature = "hce_mobility_107_57"), "hce_mobility_107_57"),
        (cfg!(feature = "nnue_halfkp_256x2_32_32"), "nnue_halfkp_256x2_32_32"),
        (cfg!(feature = "nnue_halfkp_128x2_32_32"), "nnue_halfkp_128x2_32_32"),
        (cfg!(feature = "sfnn_halfkahm2_1536_15_32_k3k3"), "sfnn_halfkahm2_1536_15_32_k3k3"),
        (cfg!(feature = "nnue_kp_256x2_32_32"), "nnue_kp_256x2_32_32"),
        (cfg!(feature = "nnue_halfkp_768x2_16_64"), "nnue_halfkp_768x2_16_64"),
        (cfg!(feature = "nnue_halfkp_1024x2_8_32"), "nnue_halfkp_1024x2_8_32"),
        (cfg!(feature = "nnue_halfkp_512x2_8_64"), "nnue_halfkp_512x2_8_64"),
        (cfg!(feature = "nnue_halfkpe9_256x2_32_32"), "nnue_halfkpe9_256x2_32_32"),
        (cfg!(feature = "sfnn_halfkahm2_threat_1024_15_64_8gp"), "sfnn_halfkahm2_threat_1024_15_64_8gp"),
        (cfg!(feature = "sfnn_halfkahm2txd_768_15_32_k3k3"), "sfnn_halfkahm2txd_768_15_32_k3k3"),
        (cfg!(feature = "sfnn_halfkahm2_1024_15_64_progress8kpabs"), "sfnn_halfkahm2_1024_15_64_progress8kpabs"),
        (cfg!(feature = "sfnn_halfkahm2_1024_15_64_progress8ek"), "sfnn_halfkahm2_1024_15_64_progress8ek"),
        (cfg!(feature = "sfnn_ka2_2048_8_64_progress8x"), "sfnn_ka2_2048_8_64_progress8x"),
        (cfg!(feature = "sfnn_ka2_4096_8_64_progress8x"), "sfnn_ka2_4096_8_64_progress8x"),
        (cfg!(feature = "sfnn_halfkahm2_2304_15_64_progress8ek"), "sfnn_halfkahm2_2304_15_64_progress8ek"),
        (cfg!(feature = "p2nnue_halfkahm_1024_15_32_opn_kh"), "p2nnue_halfkahm_1024_15_32_opn_kh"),
        (cfg!(feature = "sfnn_halfkahm2_threat_1024_32_32_progress8"), "sfnn_halfkahm2_threat_1024_32_32_progress8"),
        (cfg!(feature = "aonly_1024_i8_progress8"), "aonly_1024_i8_progress8"),
    ]
    .into_iter()
    .find_map(|(enabled, id)| enabled.then_some(id))
    .unwrap();
    assert_eq!(arch, expected);
}

#[test]
fn create_rejects_a_null_output_callback() {
    // SAFETY: NULL callbacks are part of the tested contract.
    let handle = unsafe { artemis_attic_create(1, None, None, ptr::null_mut()) };
    assert!(handle.is_null());
}

#[test]
fn null_handle_and_null_command_are_rejected_and_destroy_null_is_a_no_op() {
    let cmd = b"usi";
    // SAFETY: NULL pointers are part of the tested contract.
    unsafe {
        assert_eq!(artemis_attic_send(ptr::null(), cmd.as_ptr().cast(), cmd.len()), -1);
        artemis_attic_destroy(ptr::null_mut());
    }
    let engine = Engine::create(1);
    // SAFETY: live handle; NULL command is part of the tested contract.
    assert_eq!(unsafe { artemis_attic_send(engine.raw(), ptr::null(), 0) }, -1);
    engine.destroy();
}

#[test]
fn malformed_commands_are_rejected_without_reaching_the_engine() {
    let engine = Engine::create(1);
    assert_eq!(engine.send_bytes(&[b'u', 0xff, b's']), -2, "invalid UTF-8");
    assert_eq!(engine.send_bytes(&[0xe3, 0x81]), -2, "truncated UTF-8");
    assert_eq!(engine.send_bytes(b"usi\nquit"), -2, "embedded LF");
    assert_eq!(engine.send_bytes(b"usi\r"), -2, "embedded CR");
    assert_eq!(engine.send_bytes(b"us\0i"), -2, "embedded NUL");
    assert_eq!(engine.send_bytes(&vec![b'a'; MAX_COMMAND_BYTES + 1]), -3, "too long");
    // Exactly the limit is accepted (the engine itself answers "command too
    // long" for > 64 KiB including the newline, which is fine).
    assert_eq!(engine.send_bytes(&vec![b'a'; MAX_COMMAND_BYTES]), 0);
    // The engine is still alive and answering: none of the rejected commands
    // (notably the embedded `quit`) was delivered.
    engine.send("usi");
    engine.wait_exact("usiok");
    let observed = engine.destroy();
    assert_eq!(observed.exits, [0]);
    assert!(observed.lines.iter().all(|l| l != "info string unknown command: s"));
}

#[cfg(feature = "hce_mobility_107_57")]
#[test]
fn usi_reply_lists_options_and_isready_applies_initial_threads() {
    let engine = Engine::create(3);
    engine.send("usi");
    engine.wait_exact("usiok");
    let lines = engine.lines();
    assert!(lines.iter().any(|l| l.starts_with("id name ")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("option name USI_Hash type spin")), "{lines:?}");
    // No `setoption name Threads`: the pool size comes from `initial_threads`.
    engine.send("setoption name USI_Hash value 1");
    engine.send("isready");
    engine.wait_exact("readyok");
    // A `NumaPolicy` set echoes the live pool's allocation line.
    engine.clear_lines();
    engine.send("setoption name NumaPolicy value auto");
    let using = engine.wait_line(|l| l.starts_with("info string Using "));
    assert!(using.starts_with("info string Using 3 threads"), "{using}");
    assert_eq!(engine.destroy().exits, [0]);
}

#[cfg(feature = "hce_mobility_107_57")]
#[test]
fn full_usi_handshake_and_fixed_depth_search() {
    let engine = Engine::create(1);
    engine.handshake(1);
    engine.send("usinewgame");
    engine.send("position startpos moves 7g7f 3c3d");
    engine.send("go depth 3");
    let best = engine.wait_line(|l| l.starts_with("bestmove "));
    let lines = engine.lines();
    assert!(lines.iter().any(|l| l.starts_with("info ") && l.contains(" depth ") && l.contains(" pv ")), "{lines:?}");
    let mv = best.split_whitespace().nth(1).unwrap();
    assert!(mv.len() >= 4 && mv != "resign", "unexpected {best}");
    let observed = engine.destroy();
    assert_eq!(observed.exits, [0]);
    assert_eq!(observed.after_destroy, 0);
}

#[cfg(feature = "hce_mobility_107_57")]
#[test]
fn two_threads_search_and_infinite_search_is_stopped_by_destroy() {
    let engine = Engine::create(2);
    engine.handshake(2);
    engine.send("position startpos");
    engine.send("go infinite");
    engine.wait_line(|l| l.starts_with("info ") && l.contains(" depth "));
    // destroy sends `stop` + `quit` and must join the running search.
    let observed = engine.destroy();
    assert!(observed.lines.iter().any(|l| l.starts_with("bestmove ")));
    assert_eq!(observed.exits, [0]);
    assert_eq!(observed.after_destroy, 0);
}

#[cfg(not(feature = "hce_mobility_107_57"))]
#[test]
fn isready_without_a_network_reports_a_load_failure_and_no_readyok() {
    let engine = Engine::create(1);
    engine.send("setoption name EvalDir value /nonexistent/artemis-eval");
    engine.send("isready");
    engine.wait_line(|l| l.starts_with("info string eval load failed"));
    engine.send("go depth 1");
    engine.wait_exact("bestmove resign");
    let observed = engine.destroy();
    assert!(!observed.lines.iter().any(|l| l == "readyok"));
    assert_eq!(observed.exits, [0]);
}

#[test]
fn malformed_go_ends_the_driver_with_exit_code_one_without_killing_the_process() {
    let engine = Engine::create(1);
    engine.send("usi");
    engine.wait_exact("usiok");
    engine.send("go depth notanumber");
    assert_eq!(engine.wait_exit(), 1);
    let critical = engine.wait_line(|l| l.contains("CRITICAL ERROR"));
    assert!(critical.contains("go depth notanumber"), "{critical}");
    // The channel is closed once the driver has gone.
    let mut rejected = false;
    for _ in 0..100 {
        if engine.send_bytes(b"usi") == -1 {
            rejected = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(rejected, "send after driver exit must report -1");
    let observed = engine.destroy();
    assert_eq!(observed.exits, [1], "on_exit fires exactly once");
    assert_eq!(observed.after_destroy, 0);
}

#[cfg(feature = "hce_mobility_107_57")]
#[test]
fn critical_error_during_a_running_search_joins_it_and_exits_one() {
    let engine = Engine::create(2);
    engine.handshake(2);
    engine.send("position startpos");
    engine.send("go infinite");
    engine.wait_line(|l| l.starts_with("info ") && l.contains(" depth "));
    engine.send("go nodes x");
    assert_eq!(engine.wait_exit(), 1);
    // The embedded `handle_critical_error` stopped and joined the search, so
    // its `bestmove` was written before `on_exit`.
    let observed = engine.destroy();
    assert!(observed.lines.iter().any(|l| l.starts_with("bestmove ")), "{:?}", observed.lines);
    assert_eq!(observed.exits, [1]);
    assert_eq!(observed.after_destroy, 0);
}

#[test]
fn quit_ends_the_driver_and_on_exit_fires_once() {
    let engine = Engine::create(1);
    engine.send("quit");
    assert_eq!(engine.wait_exit(), 0);
    let observed = engine.destroy();
    assert_eq!(observed.exits, [0]);
}

#[test]
fn repeated_create_destroy_leaves_no_threads_or_late_callbacks() {
    let before = thread_count();
    for i in 0..8u32 {
        let engine = Engine::create(1 + i % 3);
        engine.send("usi");
        engine.wait_exact("usiok");
        if i % 2 == 0 {
            engine.send("isready");
        }
        let observed = engine.destroy();
        assert_eq!(observed.exits, [0], "iteration {i}");
        assert_eq!(observed.after_destroy, 0, "iteration {i}");
    }
    // Several engines alive at once (one per variant in the app, but the
    // bridge itself has no global state of its own).
    let engines: Vec<Engine> = (0..3).map(|_| Engine::create(1)).collect();
    for e in &engines {
        e.send("usi");
    }
    for e in &engines {
        e.wait_exact("usiok");
    }
    for e in engines {
        assert_eq!(e.destroy().exits, [0]);
    }
    if let (Some(before), Some(after)) = (before, thread_count()) {
        // Other tests run concurrently in this process, so allow their
        // engines some slack; a leak of 8+ iterations × threads would exceed it.
        assert!(after <= before + 8, "threads before {before}, after {after}");
    }
}

/// The calling process's thread count, where the platform exposes it cheaply.
fn thread_count() -> Option<usize> {
    let out = std::process::Command::new("ps").args(["-M", "-p", &std::process::id().to_string()]).output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    Some(text.lines().count().saturating_sub(1))
}
