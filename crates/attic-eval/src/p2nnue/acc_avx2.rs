use super::super::P2Network;
use super::super::threat::{self, THREAT_OUT};
use attic_state::Color;

/// `dst = src + Σ add - Σ sub`, 128 columns (8 `ymm`s) at a time with
/// monomorphized fast paths for the common lazy-catch-up row counts.
/// `src` and `dst` may be the same buffer.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2_rows(
    sp: *const i16,
    ap: *mut i16,
    n: usize,
    add: &[&[i16]],
    sub: &[&[i16]],
) {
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
        }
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
        }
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
        }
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
        }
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
        }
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn avx2_threat_and_kh(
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
            }
            None => {
                let z = _mm256_setzero_si256();
                (z, z, z, z)
            }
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
