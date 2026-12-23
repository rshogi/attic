use attic_state::{Color, parse_sfen};

use super::super::Accumulator;
use super::Held;
use crate::features::MoveDelta;
use crate::finny::FinnyCache;
use crate::types::{HIDDEN_SIZE, NetDims, NetHeader, NnueNetwork, NnueNetworkBuilder};

const STARTPOS: &str = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

/// A full-size network with pseudo-random weights.
fn random_net() -> NnueNetwork {
    let header = NetHeader {
        version: 0,
        hash: 0,
        arch_id: "synthetic".to_string(),
    };
    let mut b = NnueNetworkBuilder::with_dims(header, [0u8; 32], &NetDims::SIRIUS_THREAT1024);
    for (i, w) in b.ft_biases_mut().iter_mut().enumerate() {
        *w = (i as i16 % 97) - 48;
    }
    for (i, w) in b.ft_weights_mut().iter_mut().enumerate() {
        *w = ((i as u32).wrapping_mul(2_654_435_761) >> 21) as i16 - 1024;
    }
    for (i, w) in b.threat_weights_mut().iter_mut().enumerate() {
        *w = ((i as u32).wrapping_mul(2_246_822_519) >> 24) as u8 as i8;
    }
    b.build()
}

/// The lazy paths the search takes for the threat shape: chains of
/// [`Accumulator::derive_incremental`] steps (HalfKA only, the threat list carried over),
/// king moves that refresh one half without its threat rows and carry the other, eager
/// derives taken from such slots, and [`Accumulator::sync_threats`] at random plies, each
/// synced slot held against a refresh, along random games.
#[test]
#[cfg_attr(miri, ignore)]
fn lazy_threat_derives_synced_equal_a_refresh() {
    let net = random_net();
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut cache = FinnyCache::new();
    let (mut lazy, mut one_half, mut synced) = (0, 0, 0);
    let (mut eager_from_earlier, mut eager_from_nothing, mut nothing_carried) = (0, 0, 0);
    for start in [
        STARTPOS,
        "l3k3l/9/p3p3p/9/9/9/P3P3P/9/L3K3L b R2B3G4S4N 1",
        "4k4/9/4r4/9/9/9/4B4/9/4K4 b RG2gs2n3p 1",
        "l7l/1r1sg2k1/2nppgsp1/p1p3p1p/1p2N4/2P1P1P2/PPSP1PB1P/3GG1SR1/LN2K3L b BNPp 1",
    ] {
        for _ in 0..6 {
            let mut pos = parse_sfen(start).unwrap();
            let mut acc = Accumulator::new();
            acc.refresh(&net, &pos);
            for _ in 0..80 {
                let mut moves = Vec::new();
                pos.generate_legal_all(&mut moves);
                if moves.is_empty() {
                    break;
                }
                let mv = moves[(next() % moves.len() as u64) as usize];
                let delta = MoveDelta::from_move(&pos, mv);
                let _ = pos.do_move(mv);
                let mut child = Accumulator::new();
                if next() % 3 == 0 {
                    eager_from_earlier += usize::from(acc.held.contains(&Held::Earlier));
                    eager_from_nothing += usize::from(acc.held.contains(&Held::Nothing));
                    Accumulator::derive_into_cached(
                        &acc, &mut child, &net, &pos, &delta, &mut cache,
                    );
                    assert_eq!(child.held, [Held::Current; Color::COUNT]);
                } else if delta.is_both_incremental() {
                    nothing_carried += usize::from(acc.held.contains(&Held::Nothing));
                    Accumulator::derive_incremental(&acc, &mut child, &net, &delta);
                    lazy += 1;
                } else {
                    for color in [Color::Black, Color::White] {
                        if delta.half(color).is_some() {
                            Accumulator::derive_incremental_perspective(
                                &acc, &mut child, &net, &delta, color,
                            );
                        } else {
                            child.refresh_perspective_cached(&net, &pos, color, &mut cache);
                        }
                    }
                    one_half += 1;
                }
                if next() % 2 == 0 {
                    child.sync_threats(&net, &pos);
                    // A second sync finds everything current.
                    child.sync_threats(&net, &pos);
                    synced += 1;
                    let mut want = Accumulator::new();
                    want.refresh(&net, &pos);
                    for color in [Color::Black, Color::White] {
                        assert_eq!(child.perspective(color), want.perspective(color));
                        assert_eq!(child.threat_list(color), want.threat_list(color));
                    }
                }
                acc = child;
            }
        }
    }
    eprintln!(
        "lazy {lazy}, one half {one_half}, eager from an earlier list {eager_from_earlier}, \
         from none {eager_from_nothing}, none carried {nothing_carried}, synced {synced}, \
         threat rows {}",
        net.threat_weights.len() / HIDDEN_SIZE
    );
    assert!(one_half > 10 && synced > 100);
    // The checking build calls no move incremental, so it takes none of these paths.
    if !cfg!(feature = "threat_force_refresh") {
        assert!(lazy > 100 && eager_from_earlier > 10);
        assert!(eager_from_nothing > 2 && nothing_carried > 5);
    }
}
