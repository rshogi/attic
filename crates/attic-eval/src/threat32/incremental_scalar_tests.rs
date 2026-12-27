//! The whole evaluation against the scalar kernels alone. Both the full evaluation and
//! the incremental accumulator run the build's SIMD kernels, so checking one against
//! the other cannot catch a kernel that is wrong in both. Here the sums are rebuilt
//! from the bias with the scalar update and the head is chained from the scalar
//! layers, and both must match what the build computes.

use attic_state::{Position, STARTPOS_SFEN, format_sfen, parse_sfen};

use super::super::incremental::{State, Status, sorted_rows};
use super::super::model::{Model, WIDTH};
use super::super::simd::{GROUPS, scalar};
use super::super::{Threat32Network, evaluate, layer_stack_index};
use super::{CROWDED, mix, prime, refreshed, synthetic};

/// The score of `state` (built for `pos`) from the scalar kernels, after checking its
/// sums against a scalar rebuild.
fn scalar_score(model: &Model, state: &State, pos: &Position, bucket: usize) -> i32 {
    let bias: &[i16; WIDTH] = model.bias.as_slice().try_into().unwrap();
    let all = sorted_rows(model, pos).expect("a valid position");
    for (p, (primary, attacks)) in all.iter().enumerate() {
        let rows = super::super::simd::Delta {
            add_primary: primary,
            add_aux: attacks,
            ..Default::default()
        };
        let mut want = [0i16; WIDTH];
        scalar::update(&mut want, bias, &model.primary, &model.auxiliary, &rows);
        assert!(state.accs[p] == want, "{}: sum {p}", format_sfen(pos));
    }
    let us = pos.side_to_move();
    let mut input = [0u8; WIDTH];
    let mut nnz = [const { std::mem::MaybeUninit::uninit() }; GROUPS];
    let (front, back) = input.split_at_mut(WIDTH / 2);
    let len = scalar::transform(
        &state.accs[us.index()],
        front.try_into().unwrap(),
        &mut nnz,
        0,
        0,
    );
    let len = scalar::transform(
        &state.accs[us.flip().index()],
        back.try_into().unwrap(),
        &mut nnz,
        len,
        (GROUPS / 2) as u16,
    );
    // SAFETY: `scalar::transform` initialized `nnz[..len]`.
    let nnz_slice = unsafe { std::slice::from_raw_parts(nnz.as_ptr().cast::<u16>(), len) };
    let net = model.networks[bucket].unpermuted();
    let first = scalar::dense(&input, nnz_slice, &net.b0, &net.w0);
    let mut act = [0u8; 128];
    let mut half = [0u8; 64];
    scalar::activate(&first, &mut half);
    act[..64].copy_from_slice(&half);
    let all: Vec<u16> = (0..16).collect();
    let second = scalar::dense(&half, &all, &net.b1, &net.w1);
    scalar::activate(&second, &mut half);
    act[64..].copy_from_slice(&half);
    let out = net
        .b2
        .wrapping_add(first[30])
        .wrapping_sub(first[31])
        .wrapping_add(scalar::dot128(&act, &net.w2));
    (out / 28).clamp(-31_753, 31_753)
}

/// Random walks from the two fixtures, every position checked against the scalar path.
/// Returns how many positions were checked.
fn walks(net: &mut Threat32Network, synthetic: bool) -> usize {
    let mut checked = 0;
    for (i, sfen) in [STARTPOS_SFEN, CROWDED].into_iter().enumerate() {
        for seed in 0..4u64 {
            let mut pos = parse_sfen(sfen).unwrap();
            for ply in 0..80u64 {
                if synthetic {
                    prime(net, &pos);
                }
                let acc = refreshed(net, &pos);
                if let (Status::Valid, Some(bucket)) =
                    (acc.state().status, layer_stack_index(net, &pos))
                {
                    let want = scalar_score(&net.model, acc.state(), &pos, bucket);
                    assert_eq!(evaluate(net, &pos), want, "{}", format_sfen(&pos));
                    checked += 1;
                }
                let mut moves = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let r = mix((i as u64) << 40 | seed << 20 | ply);
                let _ = pos.do_move(moves[r as usize % moves.len()]);
            }
        }
    }
    checked
}

#[test]
fn the_synthetic_model_matches_the_scalar_kernels() {
    assert!(walks(&mut synthetic(), true) > 400);
}

#[test]
fn the_real_model_matches_the_scalar_kernels() {
    let Some(path) = std::env::var_os("ATTIC_THREAT32_MODEL") else {
        eprintln!("ATTIC_THREAT32_MODEL is not set; skipped");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let nn = if path.is_dir() {
        path.join("nn.bin")
    } else {
        path
    };
    let mut net = super::super::load_network(&nn).expect("load the model");
    assert!(walks(&mut net, false) > 400);
}
