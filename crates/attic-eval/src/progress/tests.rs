use super::*;
use attic_state::parse_sfen;

#[test]
fn thresholds_are_ascending_and_centred() {
    let t = thresholds_q16();
    for w in t.windows(2) {
        assert!(w[0] < w[1], "thresholds must be strictly ascending");
    }
    // p = 128/256 = 0.5 -> log(1) = 0, the 128th threshold (index 127).
    assert_eq!(t[127], 0);
}

#[test]
fn bucket_is_zero_without_a_table() {
    let pos = Position::startpos();
    assert_eq!(bucket_index(&pos), 0);
}

/// The sum as the slot arrays define it: one `BonaPiece` code per non-king
/// piece and held piece in each frame, `BONA_PIECE_ZERO` in the rest.
fn reference_sum_q16(params: &ProgressParameters, pos: &Position) -> i64 {
    let sq_bk = king_square(pos, Color::Black).index() as usize;
    let sq_wk = from_persp(king_square(pos, Color::White), Color::White).index() as usize;
    let mut black = [BONA_PIECE_ZERO; PROGRESS_PIECE_SLOTS];
    let mut white = [BONA_PIECE_ZERO; PROGRESS_PIECE_SLOTS];
    bona_pieces(pos, Color::Black, &mut black);
    bona_pieces(pos, Color::White, &mut white);
    let mut sum_q16: i64 = 0;
    for i in 0..PROGRESS_PIECE_SLOTS {
        sum_q16 += params.weight(sq_bk, black[i]);
        sum_q16 += params.weight(sq_wk, white[i]);
    }
    sum_q16
}

#[test]
fn the_single_pass_sum_matches_the_slot_arrays() {
    // Coefficients that differ everywhere, including column 0 (the padding
    // code), so a miscounted empty slot or a swapped frame cannot cancel.
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let weights_q16: Vec<i32> = (0..ProgressParameters::WEIGHT_COUNT)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i32) >> 4
        })
        .collect();
    let params = ProgressParameters {
        weights_q16: weights_q16.into_boxed_slice(),
    };

    for sfen in [
        // Start position, then both sides to move.
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1",
        "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w - 2",
        // Pieces in hand on both sides.
        "l1sgk2nl/6sb1/n1p1pp2p/p1bp2p2/7p1/Pr1P1PP1P/2P1P1N2/1SG2G1R1/LN2K1SGL b 2Pp 35",
        "ln1gk1snl/2s3g2/1rp1pp1pp/pp4p2/3p3P1/PP3P3/NGP1G1P1P/1BKS3R1/L1S4NL b Pbp 35",
        // Promoted pieces and a crowded hand.
        "4k4/9/9/9/9/9/+P+L+N+S+B+R3/9/4K4 b 2G2S2N2L9PBR2gsnl8p 1",
        "9/4k4/9/3+r+b4/9/9/9/4K4/9 w RB4G4S4N4L18P 90",
        // Almost bare: nearly all of the 38 slots are padding.
        "4k4/9/9/9/9/9/9/9/4K4 b - 1",
    ] {
        let pos = attic_state::parse_sfen(sfen).expect("test sfen parses");
        assert_eq!(
            params.sum_q16(
                &pos,
                king_square(&pos, Color::Black).index() as usize,
                from_persp(king_square(&pos, Color::White), Color::White).index() as usize,
            ),
            reference_sum_q16(&params, &pos),
            "single-pass sum disagrees with the slot arrays for {sfen}",
        );
    }
}

/// The seven-threshold bucket against the full progress value, at every threshold, one
/// either side of it, and far outside the range.
#[test]
fn bucket8_of_sum_matches_the_progress_value() {
    let by_progress = |sum: i64| {
        bucket_by_progress(
            thresholds_q16().partition_point(|&t| t <= sum),
            PROGRESS_ONLY_BUCKETS,
        )
    };
    let mut sums = vec![i64::MIN / 2, i64::MAX / 2, 0];
    for &t in thresholds_q16() {
        sums.extend([t - 1, t, t + 1]);
    }
    for sum in sums {
        assert_eq!(bucket8_of_sum(sum), by_progress(sum), "sum {sum}");
    }
}

/// The bucket the search reads equals the one the progress value gives, with a table
/// whose sums land across all eight buckets.
#[test]
fn bucket_index_matches_the_progress_value() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let weights_q16: Vec<i32> = (0..ProgressParameters::WEIGHT_COUNT)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i32) >> 13
        })
        .collect();
    let params = ProgressParameters {
        weights_q16: weights_q16.into_boxed_slice(),
    };
    let mut seen = [false; PROGRESS_ONLY_BUCKETS];
    let mut pos = Position::startpos();
    let mut rng = 0x2545_f491_4f6c_dd1d_u64;
    for _ in 0..400 {
        let want = bucket_progress8kpabs(params.value_0_to_255(&pos));
        assert_eq!(params.progress_bucket8(&pos), want);
        seen[want] = true;
        let mut legal = Vec::new();
        pos.generate_legal_all(&mut legal);
        if legal.is_empty() {
            pos = Position::startpos();
            continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        pos.do_move(legal[(rng % legal.len() as u64) as usize]);
    }
    assert!(seen.iter().filter(|&&s| s).count() >= 3, "{seen:?}");
}

/// Black's king on the fifth rank and White's on the ninth: past the middle
/// in opposite directions, which [`is_mutual_entering_king`] counts.
const MUTUAL_ENTERING_KING: &str = "9/9/9/9/4K4/9/9/9/4k4 b - 1";

/// A table that gives every piece slot the same weight, so the progress sum
/// is `76 * weight` for any position and the result does not depend on where
/// the pieces are. The weights decide the progress: `i32::MIN` clears no
/// threshold (progress 0), zero clears the 128 up to and including the one
/// at log-odds 0 (progress 128), and `i32::MAX` clears all 255 (progress 255).
fn flat_table(weight: i32) -> ProgressParameters {
    ProgressParameters {
        weights_q16: vec![weight; ProgressParameters::WEIGHT_COUNT].into_boxed_slice(),
    }
}

#[test]
fn mutual_entering_king_is_told_from_startpos() {
    assert!(is_mutual_entering_king(
        &parse_sfen(MUTUAL_ENTERING_KING).unwrap()
    ));
    assert!(!is_mutual_entering_king(&Position::startpos()));
}

/// `progress8kpabs` is `progress * 8 / 256` and nothing else: eight buckets
/// of 32, none of them the ninth.
#[test]
fn kpabs_cuts_progress_into_eight_and_never_returns_the_ninth() {
    for progress in 0..PROGRESS_VALUE_COUNT as usize {
        let bucket = bucket_progress8kpabs(progress);
        assert_eq!(bucket, progress / 32, "progress {progress}");
        assert!(bucket <= 7, "progress {progress} gave bucket {bucket}");
    }
}

/// The same cut under `progress8ek` for everything that is not a mutual
/// entering king, so the two modes agree wherever the ninth stack is not in
/// play and a 2304 position outside it reads what it always did.
#[test]
fn ek_agrees_with_kpabs_when_the_kings_have_not_entered() {
    for progress in 0..PROGRESS_VALUE_COUNT as usize {
        assert_eq!(
            bucket_progress8ek(false, || progress),
            bucket_progress8kpabs(progress),
            "progress {progress}"
        );
    }
}

/// The case the two modes exist to differ on: a mutual entering king is the
/// ninth stack under `ek` whatever its progress, and under `kpabs` it is
/// bucketed by progress like any other position and stays in `0..=7`.
#[test]
fn mutual_entering_king_is_bucket_8_under_ek_and_not_under_kpabs() {
    let pos = parse_sfen(MUTUAL_ENTERING_KING).unwrap();
    assert!(is_mutual_entering_king(&pos));
    for progress in 0..PROGRESS_VALUE_COUNT as usize {
        assert_eq!(
            bucket_progress8ek(is_mutual_entering_king(&pos), || progress),
            PROGRESS_BUCKETS - 1,
            "ek, progress {progress}"
        );
        let kpabs = bucket_progress8kpabs(progress);
        assert!(
            (0..=7).contains(&kpabs),
            "kpabs, progress {progress} gave {kpabs}"
        );
    }
}

/// A mutual entering king never needs its progress under `ek`, and the sum is
/// the expensive half of a bucket lookup.
#[test]
fn ek_does_not_compute_progress_for_a_mutual_entering_king() {
    let bucket = bucket_progress8ek(true, || panic!("progress was computed"));
    assert_eq!(bucket, PROGRESS_BUCKETS - 1);
}

/// `bucket_index` end to end on a position the two modes disagree about,
/// through a table whose progress is known. This is the one test here that
/// follows the build: the expected bucket is the mode's, and picking the
/// wrong arm of the `cfg!` shows up as the other number.
#[test]
fn bucket_index_follows_the_mode_of_the_build() {
    let pos = parse_sfen(MUTUAL_ENTERING_KING).unwrap();
    let ek = cfg!(all(
        feature = "sfnn_progress_ek",
        any(feature = "embedded", not(feature = "yo10"))
    ));

    // Progress 128: bucket 4 by progress, 8 when the kings have entered.
    let mid = flat_table(0).bucket_index(&pos);
    assert_eq!(mid, if ek { 8 } else { 4 });

    // The extremes of progress, where `kpabs` has to stay inside 0..=7.
    let lowest = flat_table(i32::MIN).bucket_index(&pos);
    assert_eq!(lowest, if ek { 8 } else { 0 });
    let highest = flat_table(i32::MAX).bucket_index(&pos);
    assert_eq!(highest, if ek { 8 } else { 7 });

    // An ordinary position is bucketed by progress in either mode.
    let startpos = Position::startpos();
    assert_eq!(flat_table(0).bucket_index(&startpos), 4);
    assert_eq!(flat_table(i32::MIN).bucket_index(&startpos), 0);
    assert_eq!(flat_table(i32::MAX).bucket_index(&startpos), 7);
}

/// Prints what a real `progress.bin` makes of a few positions.
///
/// Skipped unless `ATTIC_PROGRESS_BIN` names a file. Diagnostic only — it
/// asserts the shape of the answer, not the answer itself, because the
/// reference has no command to print its own bucket.
#[test]
fn reports_buckets_for_real_coefficients() {
    let Ok(path) = std::env::var("ATTIC_PROGRESS_BIN") else {
        return;
    };
    let params = ProgressParameters::load(Path::new(&path)).expect("progress.bin should load");

    let pos = Position::startpos();
    let value = params.value_0_to_255(&pos);
    let bucket = params.bucket_index(&pos);
    eprintln!(
        "startpos: progress={value} bucket={bucket} entering_king={}",
        is_mutual_entering_king(&pos)
    );
    assert!(value <= 255);
    assert!(bucket < PROGRESS_BUCKETS);
}
