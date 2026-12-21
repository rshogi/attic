//! The portable kernels: plain loops the compiler vectorises where it can.

use super::{FT_CLAMP, FT_KS, FT_MS, FT_TRS, THREAT_OUT};

#[inline(always)]
fn product(lo: i16, hi: i16) -> i16 {
    let lo = i32::from(lo.clamp(0, FT_CLAMP));
    let hi = i32::from(hi.clamp(0, FT_CLAMP));
    ((lo * hi) >> FT_TRS) as i16
}

/// Two plain loops (the threat columns, then the rest) that vectorise.
pub(super) fn transform_nnz(
    a: &[i16],
    thr: Option<&[i16; THREAT_OUT]>,
    out: &mut [i16],
    nnz: &mut [u16],
    mut len: usize,
    base: u16,
) -> usize {
    let half = a.len() / 2;
    let (lo, hi) = a.split_at(half);
    let t_half = THREAT_OUT / 2;
    let start = match thr {
        Some(t) => {
            for j in 0..t_half {
                let l = lo[j].wrapping_add(t[j].wrapping_shl(FT_KS));
                let h = hi[j].wrapping_add(t[t_half + j].wrapping_shl(FT_KS));
                out[j] = product(l, h);
            }
            t_half
        }
        None => 0,
    };
    for ((o, &l), &h) in out[start..]
        .iter_mut()
        .zip(&lo[start..])
        .zip(&hi[start..half])
    {
        *o = product(l, h);
    }
    for (p, pair) in out.as_chunks::<2>().0.iter().enumerate() {
        nnz[len] = base + p as u16;
        len += usize::from((pair[0] | pair[1]) != 0);
    }
    len
}

pub(super) fn first_layer<const N: usize>(
    x: &[i16],
    nnz: &[u16],
    w: &[i16],
    bias: &[i32; N],
    out: &mut [i32; N],
) {
    let mut acc = bias.map(|b| b.wrapping_shl(FT_MS));
    for &p in nnz {
        let p = usize::from(p);
        let (x0, x1) = (i32::from(x[2 * p]), i32::from(x[2 * p + 1]));
        let wp = &w[p * N * 2..(p + 1) * N * 2];
        for (a, wo) in acc.iter_mut().zip(wp.as_chunks::<2>().0) {
            *a = a.wrapping_add(x0 * i32::from(wo[0]) + x1 * i32::from(wo[1]));
        }
    }
    *out = acc.map(|a| a >> FT_MS);
}
