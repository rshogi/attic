//! The accumulators a node carries, and how a child's are made from its parent's.
//!
//! A node holds three: the main network's transformer sums (and PSQT), the threat
//! sums, and the opening network's transformer sums. Each is only worth making
//! where the evaluation will read it: the opening network alone decides a position
//! whose progress puts it below `OPN_ProgHi` (λ = 256), the main network alone one
//! above it (λ = 0). So a child computes the parts its own λ needs and marks the
//! rest stale; a descendant that needs a stale part rebuilds it from the worker's
//! Finny table (a cached accumulator per king frame, brought up to date by the
//! squares and hand counts that differ). Every sum is an `i16` (`i32` for PSQT)
//! wrapping sum over the active rows, so how it was reached does not change its
//! value.
//!
//! The threat sums are made from the position's edge list: a child diffs its list
//! against its parent's and applies the rows that changed, unless the threat table
//! (the layer stack's group) or the perspective's mirror differs, when it rebuilds
//! from the list.
//!
//! [`Accumulator::derive_into_cached`] does all of this at the move. The search
//! defers it to the node's evaluation instead (see `super::lazy`), which gives the
//! same values; this eager form is its reference.

use attic_state::{Color, Move, Piece, PieceKind, Position, Square};

use super::P2Network;
use super::features::{
    HAND_KINDS, PIECE_INPUTS, board_packed, for_each_packed, hand_bona, king, king_frame,
};
use super::net::{BUCKETS, FT, OPN_KB, OPN_W};
use super::threat::{self, EdgeList, THREAT_OUT};

/// `HalfKA_hmK16`: the opening network's 16 king buckets. Own king on ranks 7 to 9
/// (from its owner's side) keeps its folded file and rank; anything else is 15.
pub(super) const KB16: [u8; 45] = {
    let mut v = [0u8; 45];
    let mut kb = 0;
    while kb < 45 {
        v[kb] = if kb % 9 >= 6 {
            ((kb / 9) * 3 + (kb % 9 - 6)) as u8
        } else {
            15
        };
        kb += 1;
    }
    v
};

const _: () = assert!(OPN_KB == 16);

/// One perspective's frame: its king bucket and whether it is mirrored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Frame {
    pub(super) kb: u8,
    pub(super) mirror: bool,
}

impl Frame {
    pub(super) fn of(pos: &Position, persp: Color) -> Frame {
        let (kb, mirror) = king_frame(king(pos, persp), persp);
        Frame {
            kb: kb as u8,
            mirror,
        }
    }

    #[inline]
    pub(super) fn main_base(self) -> usize {
        self.kb as usize * PIECE_INPUTS
    }

    #[inline]
    pub(super) fn opn_base(self) -> usize {
        KB16[self.kb as usize] as usize * PIECE_INPUTS
    }
}

#[repr(C, align(64))]
pub struct Accumulator {
    pub(super) ft: [[i16; FT]; 2],
    pub(super) opn: [[i16; OPN_W]; 2],
    pub(super) threat: [[i16; THREAT_OUT]; 2],
    /// `threat` with the position's KH rows added, when `kh_ok` (only the lazy
    /// path sets it; every other writer of `threat` clears it, and the evaluation
    /// then adds the rows itself).
    pub(super) kh_thr: [[i16; THREAT_OUT]; 2],
    pub(super) kh_ok: bool,
    pub(super) psqt: [[i32; BUCKETS]; 2],
    pub(super) edges: EdgeList,
    pub(super) frames: [Frame; 2],
    pub(super) main_ok: bool,
    pub(super) opn_ok: bool,
    pub(super) threat_ok: bool,
    pub(super) threat_group: u8,
    pub(super) prog: f32,
    /// The piece slots the progress sum walks; see [`super::progress::EvalList`].
    pub(super) el: super::progress::EvalList,
    pub(super) bucket: u8,
    pub(super) lam: u16,
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// What a move changes: at most two pieces leave and two arrive.
#[derive(Clone, Copy, Debug)]
pub(super) enum Item {
    Board(Piece, Square),
    Hand(PieceKind, Color, u8),
}

#[derive(Clone, Copy, Debug)]
pub struct MoveDelta {
    pub(super) removed: [Option<Item>; 2],
    pub(super) added: [Option<Item>; 2],
    /// The colour whose king moved, if one did.
    pub(super) king_moved: Option<Color>,
}

/// One perspective's add/sub list, for the code that asks for one. This shape
/// keeps its deltas as items rather than as feature indices, so it reports none.
#[derive(Clone, Copy, Debug, Default)]
pub struct PerspectiveDelta;

impl PerspectiveDelta {
    pub fn removed(&self) -> &[u32] {
        &[]
    }

    pub fn added(&self) -> &[u32] {
        &[]
    }
}

impl MoveDelta {
    /// Empty sentinel delta (used to preallocate the search accumulator delta stack).
    pub const EMPTY: MoveDelta = MoveDelta {
        removed: [None, None],
        added: [None, None],
        king_moved: None,
    };

    /// `p2nnue` keeps its own lazy scheme (see [`Accumulator::push_lazy`]), not the
    /// single-HalfKA queue this answers for.
    #[inline]
    pub fn is_both_incremental(&self) -> bool {
        false
    }

    /// The change `mv` makes to `pos`, read before the move is made.
    pub fn from_move(pos: &Position, mv: Move) -> MoveDelta {
        let mover = pos.side_to_move();
        let to = mv.to_sq();
        if mv.is_drop() {
            let kind = mv.dropped_piece_kind();
            let n = pos.hand(mover).count(kind);
            return MoveDelta {
                removed: [Some(Item::Hand(kind, mover, n)), None],
                added: [Some(Item::Board(Piece::new(kind, mover), to)), None],
                king_moved: None,
            };
        }
        let from = mv.from_sq();
        let before = pos.board().get(from).expect("a move starts on its piece");
        let after = mv.moved_piece_after();
        let king_moved = (before.kind == PieceKind::King).then_some(mover);
        match pos.board().get(to) {
            None => MoveDelta {
                removed: [Some(Item::Board(before, from)), None],
                added: [Some(Item::Board(after, to)), None],
                king_moved,
            },
            Some(cap) => {
                let n = pos.hand(mover).count(cap.kind) + 1;
                MoveDelta {
                    removed: [Some(Item::Board(before, from)), Some(Item::Board(cap, to))],
                    added: [
                        Some(Item::Board(after, to)),
                        Some(Item::Hand(cap.kind, mover, n)),
                    ],
                    king_moved,
                }
            },
        }
    }

    /// The colour whose king the move moved, if one did.
    pub fn king_moved(&self) -> Option<Color> {
        self.king_moved
    }

    pub fn half(&self, _perspective: Color) -> Option<&PerspectiveDelta> {
        None
    }
}

#[inline]
pub(super) fn packed(item: Item, persp: Color, mirror: bool) -> usize {
    match item {
        Item::Board(p, sq) => board_packed(p, sq.index() as usize, persp, mirror),
        Item::Hand(kind, owner, k) => hand_bona(kind, owner, k, persp) as usize,
    }
}

#[inline(always)]
fn add_rows_i16(acc: &mut [i16], add: &[&[i16]], sub: &[&[i16]]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2_rows` asserts `n` and row lengths.
    unsafe {
        let p = acc.as_mut_ptr();
        avx2_rows(p, p, acc.len(), add, sub);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `wasm_rows` asserts `n` and row lengths.
    unsafe {
        let p = acc.as_mut_ptr();
        wasm_rows(p, p, acc.len(), add, sub);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for k in (0..acc.len()).step_by(ROW_BLOCK) {
        let mut v = [0i16; ROW_BLOCK];
        v.copy_from_slice(&acc[k..k + ROW_BLOCK]);
        rows_block(&mut v, k, add, sub);
        acc[k..k + ROW_BLOCK].copy_from_slice(&v);
    }
}

/// Columns the portable kernels keep in registers at a time.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
const ROW_BLOCK: usize = 64;

/// `v += Σ add[k..] - Σ sub[k..]` over one block of columns, which the compiler
/// keeps in vector registers across the rows.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
#[inline(always)]
fn rows_block(v: &mut [i16; ROW_BLOCK], k: usize, add: &[&[i16]], sub: &[&[i16]]) {
    for r in sub {
        let r: &[i16; ROW_BLOCK] = r[k..k + ROW_BLOCK].try_into().expect("a whole block");
        for (a, &w) in v.iter_mut().zip(r) {
            *a = a.wrapping_sub(w);
        }
    }
    for r in add {
        let r: &[i16; ROW_BLOCK] = r[k..k + ROW_BLOCK].try_into().expect("a whole block");
        for (a, &w) in v.iter_mut().zip(r) {
            *a = a.wrapping_add(w);
        }
    }
}

/// `dst = src + Σ add - Σ sub`, in one pass.
#[inline(always)]
pub(super) fn rows_into(dst: &mut [i16], src: &[i16], add: &[&[i16]], sub: &[&[i16]]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `avx2_rows` asserts `n` and row lengths.
    unsafe {
        avx2_rows(src.as_ptr(), dst.as_mut_ptr(), dst.len(), add, sub);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `wasm_rows` asserts `n` and row lengths.
    unsafe {
        wasm_rows(src.as_ptr(), dst.as_mut_ptr(), dst.len(), add, sub);
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for k in (0..dst.len()).step_by(ROW_BLOCK) {
        let mut v = [0i16; ROW_BLOCK];
        v.copy_from_slice(&src[k..k + ROW_BLOCK]);
        rows_block(&mut v, k, add, sub);
        dst[k..k + ROW_BLOCK].copy_from_slice(&v);
    }
}

/// `dst = src + Σ add - Σ sub`, 64 columns (8 `v128`s) at a time with
/// monomorphized fast paths for the common 1-ply / 2-ply counts.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn wasm_rows(sp: *const i16, ap: *mut i16, n: usize, add: &[&[i16]], sub: &[&[i16]]) {
    use std::arch::wasm32::*;
    assert!(n.is_multiple_of(32));
    assert!(sub.iter().all(|r| r.len() >= n) && add.iter().all(|r| r.len() >= n));

    macro_rules! load8 {
        ($p:expr, $k:expr) => {{
            let p = $p.add($k);
            (
                v128_load(p as *const v128),
                v128_load(p.add(8) as *const v128),
                v128_load(p.add(16) as *const v128),
                v128_load(p.add(24) as *const v128),
                v128_load(p.add(32) as *const v128),
                v128_load(p.add(40) as *const v128),
                v128_load(p.add(48) as *const v128),
                v128_load(p.add(56) as *const v128),
            )
        }};
    }
    macro_rules! store8 {
        ($p:expr, $k:expr, $v:expr) => {{
            let p = $p.add($k);
            v128_store(p as *mut v128, $v.0);
            v128_store(p.add(8) as *mut v128, $v.1);
            v128_store(p.add(16) as *mut v128, $v.2);
            v128_store(p.add(24) as *mut v128, $v.3);
            v128_store(p.add(32) as *mut v128, $v.4);
            v128_store(p.add(40) as *mut v128, $v.5);
            v128_store(p.add(48) as *mut v128, $v.6);
            v128_store(p.add(56) as *mut v128, $v.7);
        }};
    }
    macro_rules! add8 {
        ($v:expr, $p:expr, $k:expr) => {{
            let p = $p.add($k);
            $v.0 = i16x8_add($v.0, v128_load(p as *const v128));
            $v.1 = i16x8_add($v.1, v128_load(p.add(8) as *const v128));
            $v.2 = i16x8_add($v.2, v128_load(p.add(16) as *const v128));
            $v.3 = i16x8_add($v.3, v128_load(p.add(24) as *const v128));
            $v.4 = i16x8_add($v.4, v128_load(p.add(32) as *const v128));
            $v.5 = i16x8_add($v.5, v128_load(p.add(40) as *const v128));
            $v.6 = i16x8_add($v.6, v128_load(p.add(48) as *const v128));
            $v.7 = i16x8_add($v.7, v128_load(p.add(56) as *const v128));
        }};
    }
    macro_rules! sub8 {
        ($v:expr, $p:expr, $k:expr) => {{
            let p = $p.add($k);
            $v.0 = i16x8_sub($v.0, v128_load(p as *const v128));
            $v.1 = i16x8_sub($v.1, v128_load(p.add(8) as *const v128));
            $v.2 = i16x8_sub($v.2, v128_load(p.add(16) as *const v128));
            $v.3 = i16x8_sub($v.3, v128_load(p.add(24) as *const v128));
            $v.4 = i16x8_sub($v.4, v128_load(p.add(32) as *const v128));
            $v.5 = i16x8_sub($v.5, v128_load(p.add(40) as *const v128));
            $v.6 = i16x8_sub($v.6, v128_load(p.add(48) as *const v128));
            $v.7 = i16x8_sub($v.7, v128_load(p.add(56) as *const v128));
        }};
    }

    let mut k = 0;
    match (add, sub) {
        ([a0], [s0]) => {
            let (pa0, ps0) = (a0.as_ptr(), s0.as_ptr());
            while k + 64 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    add8!(v, pa0, k);
                    store8!(ap, k, v);
                }
                k += 64;
            }
        },
        ([a0, a1], [s0, s1]) => {
            let (pa0, pa1, ps0, ps1) = (a0.as_ptr(), a1.as_ptr(), s0.as_ptr(), s1.as_ptr());
            while k + 64 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    sub8!(v, ps1, k);
                    add8!(v, pa0, k);
                    add8!(v, pa1, k);
                    store8!(ap, k, v);
                }
                k += 64;
            }
        },
        _ => {
            while k + 64 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    for r in sub {
                        sub8!(v, r.as_ptr(), k);
                    }
                    for r in add {
                        add8!(v, r.as_ptr(), k);
                    }
                    store8!(ap, k, v);
                }
                k += 64;
            }
        },
    }
    if k < n {
        unsafe {
            let mut v0 = v128_load(sp.add(k) as *const v128);
            let mut v1 = v128_load(sp.add(k + 8) as *const v128);
            let mut v2 = v128_load(sp.add(k + 16) as *const v128);
            let mut v3 = v128_load(sp.add(k + 24) as *const v128);
            for r in sub {
                let p = r.as_ptr().add(k);
                v0 = i16x8_sub(v0, v128_load(p as *const v128));
                v1 = i16x8_sub(v1, v128_load(p.add(8) as *const v128));
                v2 = i16x8_sub(v2, v128_load(p.add(16) as *const v128));
                v3 = i16x8_sub(v3, v128_load(p.add(24) as *const v128));
            }
            for r in add {
                let p = r.as_ptr().add(k);
                v0 = i16x8_add(v0, v128_load(p as *const v128));
                v1 = i16x8_add(v1, v128_load(p.add(8) as *const v128));
                v2 = i16x8_add(v2, v128_load(p.add(16) as *const v128));
                v3 = i16x8_add(v3, v128_load(p.add(24) as *const v128));
            }
            v128_store(ap.add(k) as *mut v128, v0);
            v128_store(ap.add(k + 8) as *mut v128, v1);
            v128_store(ap.add(k + 16) as *mut v128, v2);
            v128_store(ap.add(k + 24) as *mut v128, v3);
        }
    }
}

/// `dst = src + Σ add - Σ sub`, 128 columns (8 `ymm`s) at a time with
/// monomorphized fast paths for the common lazy-catch-up row counts.
/// `src` and `dst` may be the same buffer.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn avx2_rows(sp: *const i16, ap: *mut i16, n: usize, add: &[&[i16]], sub: &[&[i16]]) {
    use std::arch::x86_64::*;
    assert!(n.is_multiple_of(64));
    assert!(sub.iter().all(|r| r.len() >= n) && add.iter().all(|r| r.len() >= n));

    macro_rules! load8 {
        ($p:expr, $k:expr) => {{
            let p = $p.add($k);
            (
                _mm256_loadu_si256(p as *const __m256i),
                _mm256_loadu_si256(p.add(16) as *const __m256i),
                _mm256_loadu_si256(p.add(32) as *const __m256i),
                _mm256_loadu_si256(p.add(48) as *const __m256i),
                _mm256_loadu_si256(p.add(64) as *const __m256i),
                _mm256_loadu_si256(p.add(80) as *const __m256i),
                _mm256_loadu_si256(p.add(96) as *const __m256i),
                _mm256_loadu_si256(p.add(112) as *const __m256i),
            )
        }};
    }
    macro_rules! store8 {
        ($p:expr, $k:expr, $v:expr) => {{
            let p = $p.add($k);
            _mm256_storeu_si256(p as *mut __m256i, $v.0);
            _mm256_storeu_si256(p.add(16) as *mut __m256i, $v.1);
            _mm256_storeu_si256(p.add(32) as *mut __m256i, $v.2);
            _mm256_storeu_si256(p.add(48) as *mut __m256i, $v.3);
            _mm256_storeu_si256(p.add(64) as *mut __m256i, $v.4);
            _mm256_storeu_si256(p.add(80) as *mut __m256i, $v.5);
            _mm256_storeu_si256(p.add(96) as *mut __m256i, $v.6);
            _mm256_storeu_si256(p.add(112) as *mut __m256i, $v.7);
        }};
    }
    macro_rules! add8 {
        ($v:expr, $p:expr, $k:expr) => {{
            let p = $p.add($k);
            $v.0 = _mm256_add_epi16($v.0, _mm256_loadu_si256(p as *const __m256i));
            $v.1 = _mm256_add_epi16($v.1, _mm256_loadu_si256(p.add(16) as *const __m256i));
            $v.2 = _mm256_add_epi16($v.2, _mm256_loadu_si256(p.add(32) as *const __m256i));
            $v.3 = _mm256_add_epi16($v.3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            $v.4 = _mm256_add_epi16($v.4, _mm256_loadu_si256(p.add(64) as *const __m256i));
            $v.5 = _mm256_add_epi16($v.5, _mm256_loadu_si256(p.add(80) as *const __m256i));
            $v.6 = _mm256_add_epi16($v.6, _mm256_loadu_si256(p.add(96) as *const __m256i));
            $v.7 = _mm256_add_epi16($v.7, _mm256_loadu_si256(p.add(112) as *const __m256i));
        }};
    }
    macro_rules! sub8 {
        ($v:expr, $p:expr, $k:expr) => {{
            let p = $p.add($k);
            $v.0 = _mm256_sub_epi16($v.0, _mm256_loadu_si256(p as *const __m256i));
            $v.1 = _mm256_sub_epi16($v.1, _mm256_loadu_si256(p.add(16) as *const __m256i));
            $v.2 = _mm256_sub_epi16($v.2, _mm256_loadu_si256(p.add(32) as *const __m256i));
            $v.3 = _mm256_sub_epi16($v.3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            $v.4 = _mm256_sub_epi16($v.4, _mm256_loadu_si256(p.add(64) as *const __m256i));
            $v.5 = _mm256_sub_epi16($v.5, _mm256_loadu_si256(p.add(80) as *const __m256i));
            $v.6 = _mm256_sub_epi16($v.6, _mm256_loadu_si256(p.add(96) as *const __m256i));
            $v.7 = _mm256_sub_epi16($v.7, _mm256_loadu_si256(p.add(112) as *const __m256i));
        }};
    }

    let mut k = 0;
    match (add, sub) {
        ([a0], [s0]) => {
            let (pa0, ps0) = (a0.as_ptr(), s0.as_ptr());
            while k + 128 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    add8!(v, pa0, k);
                    store8!(ap, k, v);
                }
                k += 128;
            }
        },
        ([a0, a1], [s0, s1]) => {
            let (pa0, pa1, ps0, ps1) = (a0.as_ptr(), a1.as_ptr(), s0.as_ptr(), s1.as_ptr());
            while k + 128 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    sub8!(v, ps1, k);
                    add8!(v, pa0, k);
                    add8!(v, pa1, k);
                    store8!(ap, k, v);
                }
                k += 128;
            }
        },
        ([a0, a1, a2], [s0, s1, s2]) => {
            let (pa0, pa1, pa2) = (a0.as_ptr(), a1.as_ptr(), a2.as_ptr());
            let (ps0, ps1, ps2) = (s0.as_ptr(), s1.as_ptr(), s2.as_ptr());
            while k + 128 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    sub8!(v, ps1, k);
                    sub8!(v, ps2, k);
                    add8!(v, pa0, k);
                    add8!(v, pa1, k);
                    add8!(v, pa2, k);
                    store8!(ap, k, v);
                }
                k += 128;
            }
        },
        ([a0, a1, a2, a3], [s0, s1, s2, s3]) => {
            let (pa0, pa1, pa2, pa3) = (a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), a3.as_ptr());
            let (ps0, ps1, ps2, ps3) = (s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), s3.as_ptr());
            while k + 128 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    sub8!(v, ps0, k);
                    sub8!(v, ps1, k);
                    sub8!(v, ps2, k);
                    sub8!(v, ps3, k);
                    add8!(v, pa0, k);
                    add8!(v, pa1, k);
                    add8!(v, pa2, k);
                    add8!(v, pa3, k);
                    store8!(ap, k, v);
                }
                k += 128;
            }
        },
        _ => {
            while k + 128 <= n {
                unsafe {
                    let mut v = load8!(sp, k);
                    for r in sub {
                        sub8!(v, r.as_ptr(), k);
                    }
                    for r in add {
                        add8!(v, r.as_ptr(), k);
                    }
                    store8!(ap, k, v);
                }
                k += 128;
            }
        },
    }
    if k < n {
        // SAFETY: `k + 64 <= n`, and `sp`, `ap` and every row have at least `n` elements.
        unsafe {
            let mut v0 = _mm256_loadu_si256(sp.add(k) as *const __m256i);
            let mut v1 = _mm256_loadu_si256(sp.add(k + 16) as *const __m256i);
            let mut v2 = _mm256_loadu_si256(sp.add(k + 32) as *const __m256i);
            let mut v3 = _mm256_loadu_si256(sp.add(k + 48) as *const __m256i);
            for r in sub {
                let p = r.as_ptr().add(k);
                v0 = _mm256_sub_epi16(v0, _mm256_loadu_si256(p as *const __m256i));
                v1 = _mm256_sub_epi16(v1, _mm256_loadu_si256(p.add(16) as *const __m256i));
                v2 = _mm256_sub_epi16(v2, _mm256_loadu_si256(p.add(32) as *const __m256i));
                v3 = _mm256_sub_epi16(v3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            }
            for r in add {
                let p = r.as_ptr().add(k);
                v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(p as *const __m256i));
                v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(p.add(16) as *const __m256i));
                v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(p.add(32) as *const __m256i));
                v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(p.add(48) as *const __m256i));
            }
            _mm256_storeu_si256(ap.add(k) as *mut __m256i, v0);
            _mm256_storeu_si256(ap.add(k + 16) as *mut __m256i, v1);
            _mm256_storeu_si256(ap.add(k + 32) as *mut __m256i, v2);
            _mm256_storeu_si256(ap.add(k + 48) as *mut __m256i, v3);
        }
    }
}

/// Fused register-resident threat diff/rebuild + KH row accumulation for one
/// perspective: loads `base` (or zero) into SIMD registers once, applies all
/// threat edge updates in registers, stores `dst_threat`, adds all `kh_feats`
/// rows in the same registers, and stores `dst_kh`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_threat_and_kh(
    base: Option<&[i16; THREAT_OUT]>,
    dst_threat: &mut [i16; THREAT_OUT],
    dst_kh: &mut [i16; THREAT_OUT],
    old_edges: Option<&[threat::Edge]>,
    new_edges: &[threat::Edge],
    net: &P2Network,
    group: u8,
    persp: Color,
    mirror: bool,
    tables: &threat::Tables,
    kh_feats: &[u16],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; all threat/KH rows have 64 elements.
    unsafe {
        avx2_threat_and_kh(
            base, dst_threat, dst_kh, old_edges, new_edges, net, group, persp, mirror, tables,
            kh_feats,
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; all threat/KH rows have 64 elements.
    unsafe {
        wasm_threat_and_kh(
            base, dst_threat, dst_kh, old_edges, new_edges, net, group, persp, mirror, tables,
            kh_feats,
        );
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        if let (Some(b), Some(old)) = (base, old_edges) {
            *dst_threat = *b;
            threat::diff(old, new_edges, |e, sign| {
                add_threat_row(
                    dst_threat,
                    net.threat_row(group, threat::row_with(tables, e, persp, mirror)),
                    sign,
                );
            });
        } else {
            *dst_threat = [0; THREAT_OUT];
            for &e in new_edges {
                add_threat_row(
                    dst_threat,
                    net.threat_row(group, threat::row_with(tables, e, persp, mirror)),
                    1,
                );
            }
        }
        *dst_kh = *dst_threat;
        for &f in kh_feats {
            super::add_kh_row(dst_kh, net.kh.row(f));
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn avx2_threat_and_kh(
    base: Option<&[i16; THREAT_OUT]>,
    dst_threat: &mut [i16; THREAT_OUT],
    dst_kh: &mut [i16; THREAT_OUT],
    old_edges: Option<&[threat::Edge]>,
    new_edges: &[threat::Edge],
    net: &P2Network,
    group: u8,
    persp: Color,
    mirror: bool,
    tables: &threat::Tables,
    kh_feats: &[u16],
) {
    use std::arch::x86_64::*;
    unsafe {
        let (mut v0, mut v1, mut v2, mut v3) = match base {
            Some(b) => {
                let bp = b.as_ptr();
                (
                    _mm256_loadu_si256(bp as *const __m256i),
                    _mm256_loadu_si256(bp.add(16) as *const __m256i),
                    _mm256_loadu_si256(bp.add(32) as *const __m256i),
                    _mm256_loadu_si256(bp.add(48) as *const __m256i),
                )
            },
            None => {
                let z = _mm256_setzero_si256();
                (z, z, z, z)
            },
        };
        if let Some(old) = old_edges {
            threat::diff(old, new_edges, |e, sign| {
                let wp = net
                    .threat_row(group, threat::row_with(tables, e, persp, mirror))
                    .as_ptr();
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                let r0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0));
                let r1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w0));
                let r2 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1));
                let r3 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w1));
                if sign > 0 {
                    v0 = _mm256_add_epi16(v0, r0);
                    v1 = _mm256_add_epi16(v1, r1);
                    v2 = _mm256_add_epi16(v2, r2);
                    v3 = _mm256_add_epi16(v3, r3);
                } else {
                    v0 = _mm256_sub_epi16(v0, r0);
                    v1 = _mm256_sub_epi16(v1, r1);
                    v2 = _mm256_sub_epi16(v2, r2);
                    v3 = _mm256_sub_epi16(v3, r3);
                }
            });
        } else {
            for &e in new_edges {
                let wp = net
                    .threat_row(group, threat::row_with(tables, e, persp, mirror))
                    .as_ptr();
                let w0 = _mm256_loadu_si256(wp as *const __m256i);
                let w1 = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                v0 = _mm256_add_epi16(v0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w0)));
                v1 = _mm256_add_epi16(v1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w0)));
                v2 = _mm256_add_epi16(v2, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w1)));
                v3 = _mm256_add_epi16(v3, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w1)));
            }
        }
        let tp = dst_threat.as_mut_ptr();
        _mm256_storeu_si256(tp as *mut __m256i, v0);
        _mm256_storeu_si256(tp.add(16) as *mut __m256i, v1);
        _mm256_storeu_si256(tp.add(32) as *mut __m256i, v2);
        _mm256_storeu_si256(tp.add(48) as *mut __m256i, v3);

        for &f in kh_feats {
            let rp = net.kh.row(f).as_ptr();
            v0 = _mm256_add_epi16(v0, _mm256_loadu_si256(rp as *const __m256i));
            v1 = _mm256_add_epi16(v1, _mm256_loadu_si256(rp.add(16) as *const __m256i));
            v2 = _mm256_add_epi16(v2, _mm256_loadu_si256(rp.add(32) as *const __m256i));
            v3 = _mm256_add_epi16(v3, _mm256_loadu_si256(rp.add(48) as *const __m256i));
        }
        let kp = dst_kh.as_mut_ptr();
        _mm256_storeu_si256(kp as *mut __m256i, v0);
        _mm256_storeu_si256(kp.add(16) as *mut __m256i, v1);
        _mm256_storeu_si256(kp.add(32) as *mut __m256i, v2);
        _mm256_storeu_si256(kp.add(48) as *mut __m256i, v3);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[allow(clippy::too_many_arguments)]
unsafe fn wasm_threat_and_kh(
    base: Option<&[i16; THREAT_OUT]>,
    dst_threat: &mut [i16; THREAT_OUT],
    dst_kh: &mut [i16; THREAT_OUT],
    old_edges: Option<&[threat::Edge]>,
    new_edges: &[threat::Edge],
    net: &P2Network,
    group: u8,
    persp: Color,
    mirror: bool,
    tables: &threat::Tables,
    kh_feats: &[u16],
) {
    use std::arch::wasm32::*;
    unsafe {
        let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7) = match base {
            Some(b) => {
                let bp = b.as_ptr();
                (
                    v128_load(bp as *const v128),
                    v128_load(bp.add(8) as *const v128),
                    v128_load(bp.add(16) as *const v128),
                    v128_load(bp.add(24) as *const v128),
                    v128_load(bp.add(32) as *const v128),
                    v128_load(bp.add(40) as *const v128),
                    v128_load(bp.add(48) as *const v128),
                    v128_load(bp.add(56) as *const v128),
                )
            },
            None => {
                let z = i16x8_splat(0);
                (z, z, z, z, z, z, z, z)
            },
        };
        if let Some(old) = old_edges {
            threat::diff(old, new_edges, |e, sign| {
                let wp = net
                    .threat_row(group, threat::row_with(tables, e, persp, mirror))
                    .as_ptr();
                let w0 = v128_load(wp as *const v128);
                let w1 = v128_load(wp.add(16) as *const v128);
                let w2 = v128_load(wp.add(32) as *const v128);
                let w3 = v128_load(wp.add(48) as *const v128);
                if sign > 0 {
                    v0 = i16x8_add(v0, i16x8_extend_low_i8x16(w0));
                    v1 = i16x8_add(v1, i16x8_extend_high_i8x16(w0));
                    v2 = i16x8_add(v2, i16x8_extend_low_i8x16(w1));
                    v3 = i16x8_add(v3, i16x8_extend_high_i8x16(w1));
                    v4 = i16x8_add(v4, i16x8_extend_low_i8x16(w2));
                    v5 = i16x8_add(v5, i16x8_extend_high_i8x16(w2));
                    v6 = i16x8_add(v6, i16x8_extend_low_i8x16(w3));
                    v7 = i16x8_add(v7, i16x8_extend_high_i8x16(w3));
                } else {
                    v0 = i16x8_sub(v0, i16x8_extend_low_i8x16(w0));
                    v1 = i16x8_sub(v1, i16x8_extend_high_i8x16(w0));
                    v2 = i16x8_sub(v2, i16x8_extend_low_i8x16(w1));
                    v3 = i16x8_sub(v3, i16x8_extend_high_i8x16(w1));
                    v4 = i16x8_sub(v4, i16x8_extend_low_i8x16(w2));
                    v5 = i16x8_sub(v5, i16x8_extend_high_i8x16(w2));
                    v6 = i16x8_sub(v6, i16x8_extend_low_i8x16(w3));
                    v7 = i16x8_sub(v7, i16x8_extend_high_i8x16(w3));
                }
            });
        } else {
            for &e in new_edges {
                let wp = net
                    .threat_row(group, threat::row_with(tables, e, persp, mirror))
                    .as_ptr();
                let w0 = v128_load(wp as *const v128);
                let w1 = v128_load(wp.add(16) as *const v128);
                let w2 = v128_load(wp.add(32) as *const v128);
                let w3 = v128_load(wp.add(48) as *const v128);
                v0 = i16x8_add(v0, i16x8_extend_low_i8x16(w0));
                v1 = i16x8_add(v1, i16x8_extend_high_i8x16(w0));
                v2 = i16x8_add(v2, i16x8_extend_low_i8x16(w1));
                v3 = i16x8_add(v3, i16x8_extend_high_i8x16(w1));
                v4 = i16x8_add(v4, i16x8_extend_low_i8x16(w2));
                v5 = i16x8_add(v5, i16x8_extend_high_i8x16(w2));
                v6 = i16x8_add(v6, i16x8_extend_low_i8x16(w3));
                v7 = i16x8_add(v7, i16x8_extend_high_i8x16(w3));
            }
        }
        let tp = dst_threat.as_mut_ptr();
        v128_store(tp as *mut v128, v0);
        v128_store(tp.add(8) as *mut v128, v1);
        v128_store(tp.add(16) as *mut v128, v2);
        v128_store(tp.add(24) as *mut v128, v3);
        v128_store(tp.add(32) as *mut v128, v4);
        v128_store(tp.add(40) as *mut v128, v5);
        v128_store(tp.add(48) as *mut v128, v6);
        v128_store(tp.add(56) as *mut v128, v7);

        for &f in kh_feats {
            let rp = net.kh.row(f).as_ptr();
            v0 = i16x8_add(v0, v128_load(rp as *const v128));
            v1 = i16x8_add(v1, v128_load(rp.add(8) as *const v128));
            v2 = i16x8_add(v2, v128_load(rp.add(16) as *const v128));
            v3 = i16x8_add(v3, v128_load(rp.add(24) as *const v128));
            v4 = i16x8_add(v4, v128_load(rp.add(32) as *const v128));
            v5 = i16x8_add(v5, v128_load(rp.add(40) as *const v128));
            v6 = i16x8_add(v6, v128_load(rp.add(48) as *const v128));
            v7 = i16x8_add(v7, v128_load(rp.add(56) as *const v128));
        }
        let kp = dst_kh.as_mut_ptr();
        v128_store(kp as *mut v128, v0);
        v128_store(kp.add(8) as *mut v128, v1);
        v128_store(kp.add(16) as *mut v128, v2);
        v128_store(kp.add(24) as *mut v128, v3);
        v128_store(kp.add(32) as *mut v128, v4);
        v128_store(kp.add(40) as *mut v128, v5);
        v128_store(kp.add(48) as *mut v128, v6);
        v128_store(kp.add(56) as *mut v128, v7);
    }
}

#[inline(always)]
pub(super) fn add_threat_row(acc: &mut [i16; THREAT_OUT], w: &[i8], sign: i16) {
    assert!(w.len() >= THREAT_OUT);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: x86_64 + AVX2 is enabled at compile time; `w` has at least `THREAT_OUT` (64) elements.
    unsafe {
        use std::arch::x86_64::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        for h in 0..2 {
            let w8 = _mm256_loadu_si256(wp.add(h * 32) as *const __m256i);
            let lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));
            let hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w8));
            let a0 = _mm256_loadu_si256(ap.add(h * 32) as *const __m256i);
            let a1 = _mm256_loadu_si256(ap.add(h * 32 + 16) as *const __m256i);
            let (r0, r1) = if sign > 0 {
                (_mm256_add_epi16(a0, lo), _mm256_add_epi16(a1, hi))
            } else {
                (_mm256_sub_epi16(a0, lo), _mm256_sub_epi16(a1, hi))
            };
            _mm256_storeu_si256(ap.add(h * 32) as *mut __m256i, r0);
            _mm256_storeu_si256(ap.add(h * 32 + 16) as *mut __m256i, r1);
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: wasm32 + SIMD128 is enabled at compile time; `w` has at least `THREAT_OUT` (64) elements.
    unsafe {
        use std::arch::wasm32::*;
        let ap = acc.as_mut_ptr();
        let wp = w.as_ptr();
        for h in 0..4 {
            let w8 = v128_load(wp.add(h * 16) as *const v128);
            let lo = i16x8_extend_low_i8x16(w8);
            let hi = i16x8_extend_high_i8x16(w8);
            let a0 = v128_load(ap.add(h * 16) as *const v128);
            let a1 = v128_load(ap.add(h * 16 + 8) as *const v128);
            let (r0, r1) = if sign > 0 {
                (i16x8_add(a0, lo), i16x8_add(a1, hi))
            } else {
                (i16x8_sub(a0, lo), i16x8_sub(a1, hi))
            };
            v128_store(ap.add(h * 16) as *mut v128, r0);
            v128_store(ap.add(h * 16 + 8) as *mut v128, r1);
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for (a, &x) in acc.iter_mut().zip(w.iter()) {
        *a = a.wrapping_add(i16::from(x) * sign);
    }
}

/// A Finny-table entry: an accumulator for one perspective and king frame, and the
/// pieces it was last brought up to date with.
pub(super) struct CacheEntry<const W: usize> {
    pub(super) acc: [i16; W],
    pub(super) psqt: [i32; BUCKETS],
    board: [u8; 81],
    hands: [[u8; 7]; 2],
    valid: bool,
}

impl<const W: usize> CacheEntry<W> {
    fn new() -> Self {
        CacheEntry {
            acc: [0; W],
            psqt: [0; BUCKETS],
            board: [0; 81],
            hands: [[0; 7]; 2],
            valid: false,
        }
    }
}

/// `0` for an empty square, else a code for the piece.
#[inline(always)]
fn piece_code(p: Option<Piece>) -> u8 {
    match p {
        None => 0,
        Some(p) => 1 + p.kind as u8 + 8 * p.color as u8 + 16 * p.promoted as u8,
    }
}

#[inline(always)]
fn piece_of(code: u8) -> Piece {
    let c = code - 1;
    let kind = match c % 8 {
        0 => PieceKind::Pawn,
        1 => PieceKind::Lance,
        2 => PieceKind::Knight,
        3 => PieceKind::Silver,
        4 => PieceKind::Gold,
        5 => PieceKind::Bishop,
        6 => PieceKind::Rook,
        _ => PieceKind::King,
    };
    Piece {
        kind,
        color: if (c / 8).is_multiple_of(2) {
            Color::Black
        } else {
            Color::White
        },
        promoted: c >= 16,
    }
}

/// The worker's Finny tables: for each perspective, king bucket and mirror, one
/// for the main transformer and one for the opening one.
pub struct FinnyCache {
    pub(super) main: Box<[CacheEntry<FT>]>,
    pub(super) opn: Box<[CacheEntry<OPN_W>]>,
}

impl Default for FinnyCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FinnyCache {
    pub fn new() -> Self {
        FinnyCache {
            main: (0..2 * 45 * 2).map(|_| CacheEntry::new()).collect(),
            opn: (0..2 * OPN_KB * 2).map(|_| CacheEntry::new()).collect(),
        }
    }
}

#[inline]
pub(super) fn slot(persp: Color, f: Frame) -> usize {
    (persp.index() * 45 + f.kb as usize) * 2 + f.mirror as usize
}

#[inline]
pub(super) fn opn_slot(persp: Color, f: Frame) -> usize {
    (persp.index() * OPN_KB + KB16[f.kb as usize] as usize) * 2 + f.mirror as usize
}

/// Bring `e` up to `pos`, applying only the rows that changed. `row` maps a
/// feature to its row.
#[allow(clippy::too_many_arguments)]
pub(super) fn refresh_entry<'n, const W: usize>(
    e: &mut CacheEntry<W>,
    pos: &Position,
    persp: Color,
    f: Frame,
    bias: &[i16],
    psqt_bias: Option<&[i32; BUCKETS]>,
    row: impl Fn(usize) -> &'n [i16],
    psqt_row: impl Fn(usize) -> &'n [i32],
) {
    if !e.valid {
        e.acc.copy_from_slice(bias);
        e.psqt = psqt_bias.copied().unwrap_or([0; BUCKETS]);
        e.board = [0; 81];
        e.hands = [[0; 7]; 2];
        e.valid = true;
    }
    let mut add: [&[i16]; 48] = [&[]; 48];
    let mut sub: [&[i16]; 48] = [&[]; 48];
    let (mut na, mut ns) = (0, 0);
    let flush = |e: &mut CacheEntry<W>,
                 add: &mut [&'n [i16]; 48],
                 sub: &mut [&'n [i16]; 48],
                 na: &mut usize,
                 ns: &mut usize| {
        add_rows_i16(&mut e.acc, &add[..*na], &sub[..*ns]);
        *na = 0;
        *ns = 0;
    };
    let mut psqt_d = [0i32; BUCKETS];
    let with_psqt = psqt_bias.is_some();
    let board = pos.board();
    for i in 0..81u8 {
        let sq = Square::from_index(i).expect("below 81");
        let now = piece_code(board.get(sq));
        let was = e.board[i as usize];
        if now == was {
            continue;
        }
        if was != 0 {
            let r = f.kb as usize * PIECE_INPUTS
                + board_packed(piece_of(was), i as usize, persp, f.mirror);
            sub[ns] = row(r);
            ns += 1;
            if with_psqt {
                for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                    *d = d.wrapping_sub(w);
                }
            }
        }
        if now != 0 {
            let r = f.kb as usize * PIECE_INPUTS
                + board_packed(piece_of(now), i as usize, persp, f.mirror);
            add[na] = row(r);
            na += 1;
            if with_psqt {
                for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                    *d = d.wrapping_add(w);
                }
            }
        }
        e.board[i as usize] = now;
        if na >= 40 || ns >= 40 {
            flush(e, &mut add, &mut sub, &mut na, &mut ns);
        }
    }
    for owner in [Color::Black, Color::White] {
        for (ki, &kind) in HAND_KINDS.iter().enumerate() {
            let now = pos.hand(owner).count(kind);
            let was = e.hands[owner.index()][ki];
            if now == was {
                continue;
            }
            let (lo, hi, adding) = if now > was {
                (was, now, true)
            } else {
                (now, was, false)
            };
            for k in lo + 1..=hi {
                let r = f.kb as usize * PIECE_INPUTS + hand_bona(kind, owner, k, persp) as usize;
                if adding {
                    add[na] = row(r);
                    na += 1;
                } else {
                    sub[ns] = row(r);
                    ns += 1;
                }
                if with_psqt {
                    for (d, &w) in psqt_d.iter_mut().zip(psqt_row(r)) {
                        *d = if adding {
                            d.wrapping_add(w)
                        } else {
                            d.wrapping_sub(w)
                        };
                    }
                }
                if na >= 40 || ns >= 40 {
                    flush(e, &mut add, &mut sub, &mut na, &mut ns);
                }
            }
            e.hands[owner.index()][ki] = now;
        }
    }
    flush(e, &mut add, &mut sub, &mut na, &mut ns);
    for (p, d) in e.psqt.iter_mut().zip(psqt_d) {
        *p = p.wrapping_add(d);
    }
}

impl Accumulator {
    pub fn new() -> Self {
        Accumulator {
            ft: [[0; FT]; 2],
            opn: [[0; OPN_W]; 2],
            threat: [[0; THREAT_OUT]; 2],
            kh_thr: [[0; THREAT_OUT]; 2],
            kh_ok: false,
            psqt: [[0; BUCKETS]; 2],
            edges: EdgeList::new(),
            frames: [Frame {
                kb: 0,
                mirror: false,
            }; 2],
            main_ok: false,
            opn_ok: false,
            threat_ok: false,
            threat_group: 0,
            prog: 0.0,
            el: super::progress::EvalList::default(),
            bucket: 0,
            lam: 0,
        }
    }

    /// The position facts every part depends on: progress, bucket, λ and frames.
    /// The position facts every part depends on, from scratch: the piece slots
    /// (the game's, when `pos` is the root the USI layer registered, else the
    /// set-up order), the whole progress sum over them, and what follows from it.
    fn set_position(&mut self, net: &P2Network, pos: &Position) {
        self.el = super::root_list(pos)
            .unwrap_or_else(|| super::progress::EvalList::from_position(pos, None));
        self.prog = net.progress.full(pos, &self.el);
        self.set_prog(self.prog, pos);
    }

    /// Set the progress sum, and the bucket, λ and frames that follow from it.
    pub(super) fn set_prog(&mut self, prog: f32, pos: &Position) {
        self.prog = prog;
        self.bucket = super::progress::bucket(self.prog) as u8;
        self.lam = super::opn_lambda(self.bucket as usize, self.prog) as u16;
        self.frames = [Frame::of(pos, Color::Black), Frame::of(pos, Color::White)];
    }

    /// Rebuild every part from scratch.
    pub fn refresh(&mut self, net: &P2Network, pos: &Position) {
        self.set_position(net, pos);
        self.refresh_main(net, pos);
        self.refresh_threat(net, pos);
        self.refresh_opn(net, pos);
    }

    /// Rebuild what `pos`'s evaluation reads, from scratch.
    pub(super) fn refresh_needed(&mut self, net: &P2Network, pos: &Position) {
        self.set_position(net, pos);
        self.main_ok = false;
        self.threat_ok = false;
        self.kh_ok = false;
        self.opn_ok = false;
        if self.lam < 256 {
            self.refresh_main(net, pos);
            self.refresh_threat(net, pos);
        }
        if self.lam > 0 {
            self.refresh_opn(net, pos);
        }
    }

    fn refresh_main(&mut self, net: &P2Network, pos: &Position) {
        for persp in [Color::Black, Color::White] {
            let f = self.frames[persp.index()];
            let p = persp.index();
            self.ft[p].copy_from_slice(&net.ft_b);
            self.psqt[p] = net.psqt_b;
            let mut rows: [usize; 40] = [0; 40];
            let mut n = 0;
            for_each_packed(pos, persp, f.mirror, |pk| {
                rows[n] = f.main_base() + pk;
                n += 1;
            });
            let mut add: [&[i16]; 40] = [&[]; 40];
            for (slot, &r) in add.iter_mut().zip(&rows[..n]) {
                *slot = net.ft_row(r);
            }
            add_rows_i16(&mut self.ft[p], &add[..n], &[]);
            for &r in &rows[..n] {
                for (d, &w) in self.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                    *d = d.wrapping_add(w);
                }
            }
        }
        self.main_ok = true;
    }

    fn refresh_threat(&mut self, net: &P2Network, pos: &Position) {
        self.edges.build(pos);
        self.threat_group = net.bucket_group[self.bucket as usize];
        for persp in [Color::Black, Color::White] {
            let mirror = self.frames[persp.index()].mirror;
            let acc = &mut self.threat[persp.index()];
            *acc = [0; THREAT_OUT];
            for &e in self.edges.as_slice() {
                add_threat_row(
                    acc,
                    net.threat_row(self.threat_group, threat::row(e, persp, mirror)),
                    1,
                );
            }
        }
        self.threat_ok = true;
        self.kh_ok = false;
    }

    fn refresh_opn(&mut self, net: &P2Network, pos: &Position) {
        for persp in [Color::Black, Color::White] {
            let f = self.frames[persp.index()];
            let p = persp.index();
            self.opn[p].copy_from_slice(&net.opn_b);
            let mut rows: [usize; 40] = [0; 40];
            let mut n = 0;
            for_each_packed(pos, persp, f.mirror, |pk| {
                rows[n] = f.opn_base() + pk;
                n += 1;
            });
            let mut add: [&[i16]; 40] = [&[]; 40];
            for (slot, &r) in add.iter_mut().zip(&rows[..n]) {
                *slot = net.opn_row(r);
            }
            add_rows_i16(&mut self.opn[p], &add[..n], &[]);
        }
        self.opn_ok = true;
    }

    /// The accumulator for the position after `mv`, leaving `pos` as it was.
    pub fn update_after_move(&self, net: &P2Network, pos: &mut Position, mv: Move) -> Accumulator {
        let delta = MoveDelta::from_move(pos, mv);
        let undo = pos.do_move(mv);
        let mut child = Accumulator::new();
        let mut cache = FinnyCache::new();
        Accumulator::derive_into_cached(self, &mut child, net, pos, &delta, &mut cache);
        pos.undo_move(mv, undo);
        child
    }

    /// Compatibility stub for the lazy HalfKA accumulator queue in `attic-search`.
    /// Because [`MoveDelta::is_both_incremental`] is always `false` for `p2nnue`,
    /// this method is never called at runtime.
    #[inline]
    pub fn derive_incremental(
        _src: &Accumulator,
        _dst: &mut Accumulator,
        _net: &P2Network,
        _delta: &MoveDelta,
    ) {
        unreachable!("p2nnue derives accumulators via derive_into_cached");
    }

    /// Make `dst` the accumulator of `post_pos`, the position after the move
    /// `delta` describes, from `src`, its parent's.
    pub fn derive_into_cached(
        src: &Accumulator,
        dst: &mut Accumulator,
        net: &P2Network,
        post_pos: &Position,
        delta: &MoveDelta,
        cache: &mut FinnyCache,
    ) {
        // Progress as the reference's search carries it: the parent's sum, moved
        // by the pieces the move changed, unless a king moved.
        dst.el = src.el;
        dst.el.apply(delta);
        let prog = if delta.king_moved.is_some() {
            net.progress.full(post_pos, &dst.el)
        } else {
            net.progress.step(post_pos, src.prog, delta)
        };
        dst.set_prog(prog, post_pos);
        dst.kh_ok = false;
        let need_main = dst.lam < 256;
        let need_opn = dst.lam > 0;

        dst.main_ok = false;
        if need_main {
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let f = dst.frames[p];
                if src.main_ok && delta.king_moved != Some(persp) {
                    dst.psqt[p] = src.psqt[p];
                    let mut add: [&[i16]; 2] = [&[]; 2];
                    let mut sub: [&[i16]; 2] = [&[]; 2];
                    let (mut na, mut ns) = (0, 0);
                    for it in delta.removed.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        sub[ns] = net.ft_row(r);
                        ns += 1;
                        for (d, &w) in dst.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_sub(w);
                        }
                    }
                    for it in delta.added.iter().flatten() {
                        let r = f.main_base() + packed(*it, persp, f.mirror);
                        add[na] = net.ft_row(r);
                        na += 1;
                        for (d, &w) in dst.psqt[p].iter_mut().zip(net.psqt_row(r)) {
                            *d = d.wrapping_add(w);
                        }
                    }
                    rows_into(&mut dst.ft[p], &src.ft[p], &add[..na], &sub[..ns]);
                } else {
                    let e = &mut cache.main[slot(persp, f)];
                    refresh_entry(
                        e,
                        post_pos,
                        persp,
                        f,
                        &net.ft_b,
                        Some(&net.psqt_b),
                        |r| net.ft_row(r),
                        |r| net.psqt_row(r),
                    );
                    dst.ft[p] = e.acc;
                    dst.psqt[p] = e.psqt;
                }
            }
            dst.main_ok = true;

            // Threat.
            dst.edges.build(post_pos);
            let group = net.bucket_group[dst.bucket as usize];
            dst.threat_group = group;
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let mirror = dst.frames[p].mirror;
                if src.threat_ok && src.threat_group == group && src.frames[p].mirror == mirror {
                    dst.threat[p] = src.threat[p];
                    let acc = &mut dst.threat[p];
                    threat::diff(src.edges.as_slice(), dst.edges.as_slice(), |e, sign| {
                        add_threat_row(
                            acc,
                            net.threat_row(group, threat::row(e, persp, mirror)),
                            sign,
                        )
                    });
                } else {
                    let acc = &mut dst.threat[p];
                    *acc = [0; THREAT_OUT];
                    for &e in dst.edges.as_slice() {
                        add_threat_row(
                            acc,
                            net.threat_row(group, threat::row(e, persp, mirror)),
                            1,
                        );
                    }
                }
            }
            dst.threat_ok = true;
        } else {
            dst.threat_ok = false;
        }

        dst.opn_ok = false;
        if need_opn {
            for persp in [Color::Black, Color::White] {
                let p = persp.index();
                let f = dst.frames[p];
                let sf = src.frames[p];
                let same_rows =
                    sf.mirror == f.mirror && KB16[sf.kb as usize] == KB16[f.kb as usize];
                if src.opn_ok && same_rows {
                    let mut add: [&[i16]; 2] = [&[]; 2];
                    let mut sub: [&[i16]; 2] = [&[]; 2];
                    let (mut na, mut ns) = (0, 0);
                    for it in delta.removed.iter().flatten() {
                        sub[ns] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        ns += 1;
                    }
                    for it in delta.added.iter().flatten() {
                        add[na] = net.opn_row(f.opn_base() + packed(*it, persp, f.mirror));
                        na += 1;
                    }
                    rows_into(&mut dst.opn[p], &src.opn[p], &add[..na], &sub[..ns]);
                } else {
                    let e = &mut cache.opn[opn_slot(persp, f)];
                    let base = f.opn_base();
                    let kbm = f.main_base();
                    refresh_entry(
                        e,
                        post_pos,
                        persp,
                        f,
                        &net.opn_b,
                        None,
                        |r| net.opn_row(r - kbm + base),
                        |_| &[],
                    );
                    dst.opn[p] = e.acc;
                }
            }
            dst.opn_ok = true;
        }
    }
}

#[allow(dead_code)]
fn _assert_sizes() {
    let _ = std::mem::size_of::<Accumulator>();
}
