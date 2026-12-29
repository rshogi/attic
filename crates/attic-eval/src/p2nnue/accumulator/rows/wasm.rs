//! The WASM SIMD128 row kernel of [`super`].

/// `dst = src + Σ add - Σ sub`, 64 columns (8 `v128`s) at a time with
/// monomorphized fast paths for the common 1-ply / 2-ply counts.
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
