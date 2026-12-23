use super::super::P2Network;
use super::super::threat::{self, THREAT_OUT};
use attic_state::Color;

/// `dst = src + Σ add - Σ sub`, 64 columns (8 `v128`s) at a time with
/// monomorphized fast paths for the common 1-ply / 2-ply counts.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
pub(super) unsafe fn wasm_rows(
    sp: *const i16,
    ap: *mut i16,
    n: usize,
    add: &[&[i16]],
    sub: &[&[i16]],
) {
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
        }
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
        }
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
        }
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

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn wasm_threat_and_kh(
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
            }
            None => {
                let z = i16x8_splat(0);
                (z, z, z, z, z, z, z, z)
            }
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
