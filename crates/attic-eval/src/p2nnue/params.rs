//! The run-time knobs p2shogi v9 exposes as USI options, with its defaults.
//!
//! Each is a process-wide atomic, as the reference's are globals: the USI layer
//! writes them, the evaluator reads them. The defaults are what v9 runs with: the
//! `release_defaults` table at the end of the reference's `add_options` (applied
//! through `set_release_default`, which sets both the advertised default and the
//! live value) where it names the knob, and the variable's initialiser otherwise.

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use super::net::BUCKETS;

macro_rules! knob {
    ($name:ident, $default:expr) => {
        pub static $name: AtomicI32 = AtomicI32::new($default);
    };
}

// FV_SCALE itself is `crate::scale`'s global (default 28 under this shape).
knob!(FV_SCALE_OPENING, 26);
knob!(FV_SCALE_ENDGAME, 28);
knob!(FV_SCALE_PROG_LO, -110);
knob!(FV_SCALE_PROG_HI, 0);
knob!(FV_SCALE_PROG_END, 130);
knob!(FV_SCALE_ENDGAME_EVAL, 32000);
knob!(FV_SCALE_DISPLAY, 28);
pub static FV_SCALE_PER_NODE: AtomicBool = AtomicBool::new(true);
/// The per-bucket scales `FV_SCALE_PER_NODE` divides by (`0` = the interpolation).
pub const FV_SCALE_B_DEFAULT: [i32; BUCKETS] = [26, 26, 27, 28, 28, 28, 28, 28];
pub static FV_SCALE_B: [AtomicI32; BUCKETS] = {
    let v = FV_SCALE_B_DEFAULT;
    let mut a = [const { AtomicI32::new(0) }; BUCKETS];
    let mut i = 0;
    while i < BUCKETS {
        a[i] = AtomicI32::new(v[i]);
        i += 1;
    }
    a
};
/// `P2_BUCKET_OFFSET_B*`, centipawns added (times the scale) to a position of each
/// bucket: the table a search whose root is White's move uses.
pub const BUCKET_OFFSET_B_DEFAULT: [i32; BUCKETS] = [-39, -14, -27, 19, 4, -12, 10, 29];
pub static BUCKET_OFFSET_B: [AtomicI32; BUCKETS] = {
    let v = BUCKET_OFFSET_B_DEFAULT;
    let mut a = [const { AtomicI32::new(0) }; BUCKETS];
    let mut i = 0;
    while i < BUCKETS {
        a[i] = AtomicI32::new(v[i]);
        i += 1;
    }
    a
};
/// The sentinel for an unset entry of [`BUCKET_OFFSET_SENTE_B`].
pub const BUCKET_OFF_UNSET: i32 = -999;
/// `P2_BUCKET_OFFSET_SENTE_B*`: the table a search whose root is Black's move uses;
/// an unset entry falls back to [`BUCKET_OFFSET_B`].
pub const BUCKET_OFFSET_SENTE_B_DEFAULT: [i32; BUCKETS] = [-18, -3, -32, -5, 16, -15, -4, 15];
pub static BUCKET_OFFSET_SENTE_B: [AtomicI32; BUCKETS] = {
    let v = BUCKET_OFFSET_SENTE_B_DEFAULT;
    let mut a = [const { AtomicI32::new(0) }; BUCKETS];
    let mut i = 0;
    while i < BUCKETS {
        a[i] = AtomicI32::new(v[i]);
        i += 1;
    }
    a
};
/// `P2_SENTE_TABLE_SWITCH_CP`: a White root also uses the Black table when the
/// previous search of the same game ended at least this many (displayed)
/// centipawns up. `0` disables it.
pub static SENTE_TABLE_SWITCH_CP: AtomicI32 = AtomicI32::new(500);
std::thread_local! {
    /// Which offset table is live on this thread: the Black one (`true`) or the
    /// White one. Per thread, so that searches of different roots running at once
    /// in one process (gensfen, rescore) each keep their own.
    pub(super) static OFFSET_USE_SENTE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// [`ROOT_EFF_FV`] as this thread's search fixed it, which its evaluations read.
    pub(super) static ROOT_EFF_FV_LOCAL: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

knob!(OPN_LAMBDA_MAX, 256);
knob!(OPN_PROG_HI, -1946);
knob!(OPN_PROG_WIDTH, 0);
knob!(OPN_SCALE0, 1196);
knob!(OPN_SCALE1, 1204);
knob!(OPN_OFFSET, 0);

/// The scale the search divides by for the whole of one `go`, fixed at its root;
/// `0` outside a search, when each evaluation uses its own position's. The last
/// search's, for the USI layer to display scores at; evaluations read their
/// own thread's copy.
pub static ROOT_EFF_FV: AtomicI32 = AtomicI32::new(0);

#[inline(always)]
pub(super) fn get(k: &AtomicI32) -> i32 {
    k.load(Ordering::Relaxed)
}

/// Set a knob by its USI name. `false` when the name is not one of them.
pub fn set_option(name: &str, value: i64) -> bool {
    let v = value as i32;
    let store = |k: &AtomicI32| k.store(v, Ordering::Relaxed);
    match name {
        "FV_SCALE_OPENING" => store(&FV_SCALE_OPENING),
        "FV_SCALE_ENDGAME" => store(&FV_SCALE_ENDGAME),
        "FV_SCALE_PROG_LO" => store(&FV_SCALE_PROG_LO),
        "FV_SCALE_PROG_HI" => store(&FV_SCALE_PROG_HI),
        "FV_SCALE_PROG_END" => store(&FV_SCALE_PROG_END),
        "FV_SCALE_ENDGAME_EVAL" => store(&FV_SCALE_ENDGAME_EVAL),
        "FV_SCALE_DISPLAY" => store(&FV_SCALE_DISPLAY),
        "FV_SCALE_PER_NODE" => FV_SCALE_PER_NODE.store(value != 0, Ordering::Relaxed),
        "OPN_LambdaMax" => store(&OPN_LAMBDA_MAX),
        "OPN_ProgHi" => store(&OPN_PROG_HI),
        "OPN_ProgWidth" => store(&OPN_PROG_WIDTH),
        "OPN_Scale0" => store(&OPN_SCALE0),
        "OPN_Scale1" => store(&OPN_SCALE1),
        "OPN_Offset" => store(&OPN_OFFSET),
        _ => {
            if let Some(b) = name
                .strip_prefix("FV_SCALE_B")
                .and_then(|s| s.parse::<usize>().ok())
                && b < BUCKETS
            {
                store(&FV_SCALE_B[b]);
            } else if let Some(b) = name
                .strip_prefix("P2_BUCKET_OFFSET_B")
                .and_then(|s| s.parse::<usize>().ok())
                && b < BUCKETS
            {
                store(&BUCKET_OFFSET_B[b]);
            } else if let Some(b) = name
                .strip_prefix("P2_BUCKET_OFFSET_SENTE_B")
                .and_then(|s| s.parse::<usize>().ok())
                && b < BUCKETS
            {
                store(&BUCKET_OFFSET_SENTE_B[b]);
            } else if name == "P2_SENTE_TABLE_SWITCH_CP" {
                store(&SENTE_TABLE_SWITCH_CP);
            } else {
                return false;
            }
        }
    }
    true
}

/// The offset to add (in centipawns) for `bucket` under the live table.
#[inline]
pub(super) fn bucket_offset(bucket: usize) -> i32 {
    if OFFSET_USE_SENTE.with(std::cell::Cell::get) {
        let s = get(&BUCKET_OFFSET_SENTE_B[bucket]);
        if s != BUCKET_OFF_UNSET {
            return s;
        }
    }
    get(&BUCKET_OFFSET_B[bucket])
}

/// Every knob as `(name, default, min, max)`, in the order the reference
/// registers them; a check option has `min = max = -1`.
pub fn declarations() -> Vec<(String, i64, i64, i64)> {
    let mut v: Vec<(String, i64, i64, i64)> = vec![
        ("FV_SCALE_OPENING".into(), 26, 0, 1024),
        ("FV_SCALE_PROG_LO".into(), -110, -400, 400),
        ("FV_SCALE_PROG_HI".into(), 0, -400, 400),
        ("FV_SCALE_ENDGAME".into(), 28, 0, 1024),
        ("FV_SCALE_PER_NODE".into(), 1, -1, -1),
    ];
    for (b, &d) in FV_SCALE_B_DEFAULT.iter().enumerate() {
        v.push((format!("FV_SCALE_B{b}"), i64::from(d), 0, 1024));
    }
    for (b, &d) in BUCKET_OFFSET_B_DEFAULT.iter().enumerate() {
        v.push((format!("P2_BUCKET_OFFSET_B{b}"), i64::from(d), -200, 200));
    }
    v.push(("P2_SENTE_TABLE_SWITCH_CP".into(), 500, 0, 100000));
    for (b, &d) in BUCKET_OFFSET_SENTE_B_DEFAULT.iter().enumerate() {
        v.push((
            format!("P2_BUCKET_OFFSET_SENTE_B{b}"),
            i64::from(d),
            i64::from(BUCKET_OFF_UNSET),
            200,
        ));
    }
    v.extend([
        ("FV_SCALE_PROG_END".into(), 130, -400, 400),
        ("FV_SCALE_ENDGAME_EVAL".into(), 32000, -32000, 32000),
        ("FV_SCALE_DISPLAY".into(), 28, 0, 1024),
        ("OPN_LambdaMax".into(), 256, 0, 256),
        ("OPN_ProgHi".into(), -1946, -4000, -1099),
        ("OPN_ProgWidth".into(), 0, 0, 2000),
        ("OPN_Scale0".into(), 1196, 1, 8192),
        ("OPN_Scale1".into(), 1204, 1, 8192),
        ("OPN_Offset".into(), 0, -200, 200),
    ]);
    v
}
