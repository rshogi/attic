//! A network of pseudo-random weights with v9's exact shapes, for the parity
//! tests and benchmarks that cannot ship the real (hundreds of megabytes) files.
//!
//! The weights are chosen so that every path of the evaluation is exercised: the
//! transformer biases straddle zero (so the transform has both clamped and live
//! lanes, and the sparse first layer both zero and non-zero inputs), the dense
//! layers use the full `i8` range, both KH parts are active, the threat tables
//! form two groups, and the progress coefficients put the initial position just
//! below the opening network's seam, with held pieces pushing the sum up, so a
//! game crosses from the opening network to the main one and through the buckets.

use attic_state::Position;

use super::features::{FE_OLD_END, HALFKA_ROWS};
use super::kh::{DIMS as KH_DIMS, Kh};
use super::net::{
    self, BUCKETS, FT, L1, L2_PAD, L3, OPN_L1, OPN_L2, OPN_L2IN_PAD, OPN_ROWS, OPN_W, OpnHead,
    Stack, Tables,
};
use super::progress::{EvalList, Progress, WEIGHTS};
use super::threat::{THREAT_DIM, THREAT_OUT};
use super::{P2Network, threat};
use crate::aligned::Aligned64;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo + 1) as u64) as i32
    }

    fn i8(&mut self) -> i8 {
        self.next() as i8
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// The threat group of each bucket: two groups, switching between buckets 2 and 3.
const BUCKET_GROUP: [u8; BUCKETS] = [0, 0, 0, 1, 1, 1, 1, 1];
const GROUPS: usize = 2;

fn stack(rng: &mut Rng) -> Stack {
    let mut b0 = [0i32; L1];
    b0.iter_mut().for_each(|b| *b = rng.range(-4000, 4000));
    let w0: Aligned64<i8> = (0..L1 * FT).map(|_| rng.range(-24, 24) as i8).collect();
    let mut b1 = [0i32; L3];
    b1.iter_mut().for_each(|b| *b = rng.range(-6000, 6000));
    let w1: Aligned64<i8> = (0..L3 * L2_PAD).map(|_| rng.i8()).collect();
    let mut w2 = [0i8; L3];
    w2.iter_mut().for_each(|w| *w = rng.range(-12, 12) as i8);
    Stack {
        w0_pairs: net::pairs(&w0, L1, FT),
        w1_pairs: net::pairs_l2(&w1, L3, L2_PAD),
        b0,
        w0,
        b1,
        w1,
        b2: rng.range(-200, 200),
        w2,
    }
}

fn opn_head(rng: &mut Rng) -> OpnHead {
    let mut b0 = [0i32; OPN_L1];
    b0.iter_mut().for_each(|b| *b = rng.range(-4000, 4000));
    let w0: Aligned64<i8> = (0..OPN_L1 * OPN_W)
        .map(|_| rng.range(-24, 24) as i8)
        .collect();
    let mut b1 = [0i32; OPN_L2];
    b1.iter_mut().for_each(|b| *b = rng.range(-6000, 6000));
    let w1: Aligned64<i8> = (0..OPN_L2 * OPN_L2IN_PAD).map(|_| rng.i8()).collect();
    let mut w2 = [0i8; OPN_L2];
    w2.iter_mut().for_each(|w| *w = rng.range(-12, 12) as i8);
    OpnHead {
        w0_pairs: net::pairs(&w0, OPN_L1, OPN_W),
        w1_pairs: net::pairs_l2(&w1, OPN_L2, OPN_L2IN_PAD),
        b0,
        w0,
        b1,
        w1,
        b2: rng.range(-200, 200),
        w2,
    }
}

/// Progress coefficients: small noise, held pieces worth more (captures move a
/// game on), shifted so that the initial position sits at -2.05, below the
/// opening seam (-1.946).
fn progress(rng: &mut Rng) -> Progress {
    let mut w: Vec<f32> = (0..WEIGHTS)
        .map(|i| {
            let bona = i % FE_OLD_END;
            0.05 * rng.unit() + if bona < 90 { 0.12 } else { 0.0 }
        })
        .collect();
    let start = Position::startpos();
    let s0 = Progress::from_weights(w.clone().into_boxed_slice())
        .full(&start, &EvalList::from_position(&start, None));
    // 38 pieces, each counted once from each king.
    let shift = (-2.05 - s0) / 76.0;
    w.iter_mut().for_each(|v| *v += shift);
    Progress::from_weights(w.into_boxed_slice())
}

/// A network of pseudo-random weights, seeded by `seed`, with every shape of the
/// real one.
#[doc(hidden)]
pub fn synthetic_network(seed: u64) -> P2Network {
    let mut rng = Rng(seed);
    let (layout, (ft_w, psqt_w, threat_w, opn_w)) = Tables::layout(GROUPS);
    let mut arena = attic_storage::LargePageArena::new(&layout);
    debug_assert_eq!(arena.slice_mut(ft_w).len(), HALFKA_ROWS * FT);
    arena
        .slice_mut(ft_w)
        .iter_mut()
        .for_each(|w| *w = rng.range(-64, 64) as i16);
    arena
        .slice_mut(psqt_w)
        .iter_mut()
        .for_each(|w| *w = rng.range(-400, 400));
    debug_assert_eq!(
        arena.slice_mut(threat_w).len(),
        GROUPS * THREAT_DIM * THREAT_OUT
    );
    arena
        .slice_mut(threat_w)
        .iter_mut()
        .for_each(|w| *w = rng.range(-6, 6) as i8);
    debug_assert_eq!(arena.slice_mut(opn_w).len(), OPN_ROWS * OPN_W);
    arena
        .slice_mut(opn_w)
        .iter_mut()
        .for_each(|w| *w = rng.range(-64, 64) as i16);
    let ft_b: Aligned64<i16> = (0..FT).map(|_| rng.range(-500, 1300) as i16).collect();
    let opn_b: Aligned64<i16> = (0..OPN_W).map(|_| rng.range(-500, 1300) as i16).collect();
    let mut psqt_b = [0i32; BUCKETS];
    psqt_b.iter_mut().for_each(|b| *b = rng.range(-3000, 3000));
    let stacks = (0..BUCKETS).map(|_| stack(&mut rng)).collect();
    let opn_heads = (0..BUCKETS).map(|_| opn_head(&mut rng)).collect();
    let mut kh = Box::new([[0i16; THREAT_OUT]; KH_DIMS]);
    kh.iter_mut()
        .flatten()
        .for_each(|w| *w = rng.range(-40, 40) as i16);
    let progress = progress(&mut rng);
    threat::init();
    P2Network {
        tables: Tables::from_arena(arena, ft_w, psqt_w, threat_w, opn_w),
        ft_b,
        psqt_b,
        bucket_group: BUCKET_GROUP,
        stacks,
        opn_b,
        opn_heads,
        kh: Kh::from_weights(kh),
        progress,
        arch: "synthetic".to_string(),
    }
}
