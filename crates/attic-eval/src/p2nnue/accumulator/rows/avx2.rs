//! The AVX2 row kernels of [`super`].

/// `dst = src + Σ add - Σ sub`, 128 columns (8 `ymm`s) at a time with
/// monomorphized fast paths for the common lazy-catch-up row counts.
/// `src` and `dst` may be the same buffer.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2_rows(
    sp: *const i16,
    ap: *mut i16,
    n: usize,
    add: &[&[i16]],
    sub: &[&[i16]],
) {
    // SAFETY: as the caller promises.
    unsafe { avx2_rows2::<false>(sp, ap, ap, n, add, sub) }
}

/// [`avx2_rows`], storing the result to `bp` as well when `TWO`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2_rows2<const TWO: bool>(
    sp: *const i16,
    ap: *mut i16,
    bp: *mut i16,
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

    // Every 128-column step stores to `ap`, and to `bp` as well when `TWO`.
    macro_rules! put8 {
        ($k:expr, $v:expr) => {{
            store8!(ap, $k, $v);
            if TWO {
                store8!(bp, $k, $v);
            }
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
                    put8!(k, v);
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
                    put8!(k, v);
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
                    put8!(k, v);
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
                    put8!(k, v);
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
                    put8!(k, v);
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
            if TWO {
                _mm256_storeu_si256(bp.add(k) as *mut __m256i, v0);
                _mm256_storeu_si256(bp.add(k + 16) as *mut __m256i, v1);
                _mm256_storeu_si256(bp.add(k + 32) as *mut __m256i, v2);
                _mm256_storeu_si256(bp.add(k + 48) as *mut __m256i, v3);
            }
        }
    }
}
