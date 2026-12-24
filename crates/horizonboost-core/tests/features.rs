use horizonboost_core::{Binner, Channel, Stat, Windows};

fn channel(stat: Stat, window: usize) -> Channel {
    Channel {
        feature: 0,
        stat,
        window,
    }
}

#[test]
fn rolling_stats_match_hand_computed_values() {
    let x = Windows::new(vec![1., 2., 4., f32::NAN, 8.], 1, 1, 5, 5).unwrap();
    let last = |s, w| channel(s, w).compute(&x)[2];
    assert_eq!(last(Stat::Raw, 1), 4.0);
    assert!((last(Stat::Mean, 3) - 7.0 / 3.0).abs() < 1e-6);
    // Population variance of 1, 2, 4 is 14/9.
    assert!((last(Stat::Std, 3) - (14.0f32 / 9.0).sqrt()).abs() < 1e-6);
    assert_eq!(last(Stat::Min, 2), 2.0);
    assert_eq!(last(Stat::Max, 3), 4.0);
    assert_eq!(last(Stat::Diff, 3), 3.0);
    // NaNs inside the rolling window are skipped.
    assert_eq!(channel(Stat::Mean, 3).compute(&x)[4], 6.0);
    // Not enough history yet.
    assert!(channel(Stat::Mean, 3).compute(&x)[1].is_nan());
}

#[test]
fn rolling_stats_never_cross_into_the_neighbouring_sample() {
    let x = Windows::new(vec![1., 2., 3., 10., 20., 30.], 1, 2, 3, 3).unwrap();
    let m = channel(Stat::Mean, 2).compute(&x);
    assert!(m[3].is_nan(), "row 3 is the first step of sample 1");
    assert_eq!(m[4], 15.0);
}

#[test]
fn overlapping_windows_share_rolling_values() {
    let x = Windows::new(vec![1., 3., 5., 7.], 1, 2, 3, 1).unwrap();
    assert_eq!(channel(Stat::Mean, 2).compute(&x)[1..], [2.0, 4.0, 6.0]);
}

#[test]
fn bins_separate_distinct_values_and_reserve_zero_for_missing() {
    let b = Binner::fit(vec![3., 1., 2., 2., f32::NAN], 16);
    assert_eq!(b.bin(f32::NAN), 0);
    assert_eq!([b.bin(1.), b.bin(2.), b.bin(3.)], [1, 2, 3]);
    assert_eq!([b.bin(-99.), b.bin(99.)], [1, 3]);
}

#[test]
fn quantile_bins_are_balanced_and_respect_the_limit() {
    let b = Binner::fit((0..1000).map(|v| v as f32).collect(), 10);
    let mut counts = [0; 11];
    (0..1000).for_each(|v| counts[b.bin(v as f32) as usize] += 1);
    assert_eq!(
        counts,
        [0, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    );
}

#[test]
fn windows_reject_bad_shapes_and_infinities() {
    assert!(Windows::new(vec![0.; 5], 1, 2, 3, 3).is_err());
    assert!(Windows::new(vec![0.; 6], 1, 2, 3, 0).is_err());
    assert!(
        Windows::new(vec![0.; 9], 1, 2, 3, 6).is_err(),
        "stride beyond length leaves gaps"
    );
    assert!(Windows::new(vec![0., f32::INFINITY, 0.], 1, 1, 3, 3).is_err());
}
