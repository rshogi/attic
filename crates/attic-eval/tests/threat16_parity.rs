//! Bit-exact parity and incremental verification tests for the HalfKaHmMerged + Full Threat
//! DenseConcat 1024x16x64 (11-bucket) evaluator (`sfnn_halfkahm_merged_threat_1024_16_64_progress8ek3`).

#![cfg(feature = "threat16")]

mod threat16_common;

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use attic_eval::threat16::{evaluate_scalar, layer_stack_index};
use attic_eval::{
    Accumulator, FinnyCache, MoveDelta, NnueNetwork, evaluate, evaluate_with, load_network,
};
use attic_state::{format_sfen, parse_sfen};

use threat16_common::{TEST_SFENS, build_synthetic_network, generate_legal_moves};

#[test]
fn scalar_simd_and_incremental_parity() {
    let (nn_bytes, prog_bytes) = build_synthetic_network();
    let net = NnueNetwork::from_slices(&nn_bytes, &prog_bytes).expect("load synthetic threat16");

    let mut cache = FinnyCache::new();
    let mut buckets_seen = [false; 11];

    let mut prev_acc = Accumulator::new();
    for (idx, &sfen) in TEST_SFENS.iter().enumerate() {
        let pos = parse_sfen(sfen).expect("valid sfen");
        let bucket = layer_stack_index(&net, &pos).expect("both kings present");
        buckets_seen[bucket] = true;

        let sc = evaluate_scalar(&net, &pos);
        let simd_val = evaluate(&net, &pos);
        assert_eq!(
            sc, simd_val,
            "scalar vs SIMD mismatch at SFEN #{idx} (bucket={bucket}): {sfen}"
        );

        let mut acc = Accumulator::new();
        Accumulator::derive_into_cached(
            &prev_acc,
            &mut acc,
            &net,
            &pos,
            &MoveDelta::EMPTY,
            &mut cache,
        );
        let inc_val = evaluate_with(&net, &acc, &pos);
        assert_eq!(
            sc, inc_val,
            "incremental vs scalar mismatch at SFEN #{idx} (bucket={bucket}): {sfen}"
        );
        prev_acc = acc;
    }

    assert!(buckets_seen[8] && buckets_seen[9] && buckets_seen[10]);

    // Multi-ply legal move walk (1200+ evals triggering LocalSparse adaptive reordering,
    // Directory hits, single-king Finny recovery, and multi-ply deferred diffs).
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for &root_sfen in &[
        TEST_SFENS[0],
        TEST_SFENS[2],
        TEST_SFENS[3],
        TEST_SFENS[10],
        TEST_SFENS[15],
        TEST_SFENS[17],
    ] {
        let mut pos = parse_sfen(root_sfen).expect("valid root sfen");
        let mut stack = vec![Accumulator::new(); 32];
        stack[0].refresh(&net, &pos);

        let mut ply = 0usize;
        let mut undo_stack = Vec::new();
        for step in 0..220 {
            let moves = generate_legal_moves(&pos);
            if moves.is_empty() || ply >= 24 {
                let pop_n = ((next_u64() as usize) % (ply.max(1))) + 1;
                for _ in 0..pop_n.min(ply) {
                    let (mv, undo) = undo_stack.pop().unwrap();
                    pos.undo_move(mv, undo);
                    ply -= 1;
                }
                if generate_legal_moves(&pos).is_empty() {
                    break;
                }
                continue;
            }
            let mv = moves[(next_u64() as usize) % moves.len()];
            let undo = pos.do_move(mv);
            undo_stack.push((mv, undo));
            ply += 1;

            if step % 3 != 0 || ply == 1 {
                let src_ply = if step % 5 == 0 && ply >= 2 {
                    ply - 2
                } else {
                    ply - 1
                };
                let (head, tail) = stack.split_at_mut(ply);
                Accumulator::derive_into_cached(
                    &head[src_ply],
                    &mut tail[0],
                    &net,
                    &pos,
                    &MoveDelta::EMPTY,
                    &mut cache,
                );
                let inc = evaluate_with(&net, &tail[0], &pos);
                let oracle = evaluate_scalar(&net, &pos);
                assert_eq!(
                    inc,
                    oracle,
                    "walk mismatch root={root_sfen} step={step} ply={ply} sfen={}",
                    format_sfen(&pos)
                );
            }
        }
    }
}

/// Cross-checks every static evaluation against the compiled C++ reference binary when
/// `ATTIC_THREAT16_REF_BIN` and `ATTIC_THREAT16_EVAL_DIR` are set.
#[test]
fn reference_cpp_bit_exact_parity() {
    let Ok(ref_bin) = std::env::var("ATTIC_THREAT16_REF_BIN") else {
        eprintln!("ATTIC_THREAT16_REF_BIN not set; skipping C++ cross-check");
        return;
    };
    let Ok(eval_dir) = std::env::var("ATTIC_THREAT16_EVAL_DIR") else {
        eprintln!("ATTIC_THREAT16_EVAL_DIR not set; skipping C++ cross-check");
        return;
    };

    let nn_path = Path::new(&eval_dir).join("nn.bin");
    let net = load_network(&nn_path).expect("load eval dir nn.bin + progress.bin");

    let mut sfens: Vec<String> = TEST_SFENS.iter().map(|s| (*s).to_string()).collect();
    let mut rng: u64 = 0x1234_5678_9abc_def0;
    for &seed_sfen in &[TEST_SFENS[0], TEST_SFENS[2], TEST_SFENS[15]] {
        let mut pos = parse_sfen(seed_sfen).unwrap();
        for _ in 0..25 {
            let moves = generate_legal_moves(&pos);
            if moves.is_empty() {
                break;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mv = moves[(rng as usize) % moves.len()];
            pos.do_move(mv);
            sfens.push(format_sfen(&pos));
        }
    }

    let mut child = Command::new(&ref_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn reference C++ binary");

    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "usi").unwrap();
        writeln!(stdin, "setoption name EvalDir value {eval_dir}").unwrap();
        writeln!(stdin, "setoption name USI_OwnBook value false").unwrap();
        writeln!(stdin, "setoption name NgsEvalMode value verify").unwrap();
        writeln!(stdin, "isready").unwrap();
        for sfen in &sfens {
            writeln!(stdin, "position sfen {sfen}").unwrap();
            writeln!(stdin, "e").unwrap();
        }
        writeln!(stdin, "quit").unwrap();
    }

    let output = child.wait_with_output().expect("wait reference binary");
    assert!(
        output.status.success(),
        "C++ reference failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let cpp_evals: Vec<i32> = stdout
        .lines()
        .filter_map(|line| {
            line.strip_prefix("eval = ")
                .and_then(|rest| rest.trim().parse::<i32>().ok())
        })
        .collect();
    assert_eq!(cpp_evals.len(), sfens.len());

    let mut cache = FinnyCache::new();
    let mut prev = Accumulator::new();
    for (i, (sfen, &cpp_val)) in sfens.iter().zip(cpp_evals.iter()).enumerate() {
        let pos = parse_sfen(sfen).unwrap();
        let sc = evaluate_scalar(&net, &pos);
        let simd_val = evaluate(&net, &pos);
        let mut acc = Accumulator::new();
        Accumulator::derive_into_cached(&prev, &mut acc, &net, &pos, &MoveDelta::EMPTY, &mut cache);
        let inc_val = evaluate_with(&net, &acc, &pos);
        assert_eq!(
            (sc, simd_val, inc_val),
            (cpp_val, cpp_val, cpp_val),
            "C++ mismatch at #{i} ({sfen}): cpp={cpp_val}, scalar={sc}, simd={simd_val}, inc={inc_val}"
        );
        prev = acc;
    }
    eprintln!(
        "PASS: 100% bit-exact parity against C++ reference across {} positions!",
        sfens.len()
    );
}

#[test]
fn loader_rejects_malformed_inputs_and_handles_nondyadic_progress() {
    let (mut nn, mut prog) = build_synthetic_network();

    let mut bad_ver = nn.clone();
    bad_ver[0] ^= 0xff;
    assert!(NnueNetwork::from_slices(&bad_ver, &prog).is_err());

    let mut bad_hash = nn.clone();
    bad_hash[4] ^= 0x01;
    assert!(NnueNetwork::from_slices(&bad_hash, &prog).is_err());

    nn.push(0);
    assert!(NnueNetwork::from_slices(&nn, &prog).is_err());
    nn.pop();

    assert!(NnueNetwork::from_slices(&nn, &prog[..prog.len() - 8]).is_err());

    let mut bad_prog = prog.clone();
    bad_prog[0..8].copy_from_slice(&f64::NAN.to_le_bytes());
    assert!(NnueNetwork::from_slices(&nn, &bad_prog).is_err());

    for (i, chunk) in prog.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let v = (((i as f64 * 0.137_913) % 2.0) - 1.0) * 0.15;
        *chunk = v.to_le_bytes();
    }
    let net_nd = NnueNetwork::from_slices(&nn, &prog).expect("load non-dyadic progress");
    let mut cache = FinnyCache::new();
    let mut prev = Accumulator::new();
    for &sfen in TEST_SFENS {
        let pos = parse_sfen(sfen).unwrap();
        let sc = evaluate_scalar(&net_nd, &pos);
        let simd_val = evaluate(&net_nd, &pos);
        let mut acc = Accumulator::new();
        Accumulator::derive_into_cached(
            &prev,
            &mut acc,
            &net_nd,
            &pos,
            &MoveDelta::EMPTY,
            &mut cache,
        );
        assert_eq!(sc, simd_val);
        assert_eq!(sc, evaluate_with(&net_nd, &acc, &pos));
        prev = acc;
    }

    let pos = parse_sfen(TEST_SFENS[0]).unwrap();
    attic_eval::set_fv_scale(16);
    assert_eq!(evaluate(&net_nd, &pos), evaluate_scalar(&net_nd, &pos));
    attic_eval::set_fv_scale(28);
    assert_eq!(evaluate(&net_nd, &pos), evaluate_scalar(&net_nd, &pos));
}
