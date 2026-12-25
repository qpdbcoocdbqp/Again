//! The results of an explosion (`Sim::stats`, the formulas of the former web version's `Sim.stats()`) and the charge reach
//! drawn while aiming.
use boom_core::sim::{reach, Summary};

#[test]
fn summary_weights_by_mass() {
    // two equal bodies 1 m and 3 m out, one dust speck far away
    let s = Summary::of(&[(1.0, 2, 1.0), (1.0, 1, 3.0), (0.001, 1, 10.0)]);
    assert_eq!((s.bodies, s.pieces), (3, 4));
    assert!((s.effective_pieces - 2.0).abs() < 0.01, "dust does not count: {}", s.effective_pieces);
    let rms = ((1.0 + 9.0 + 0.1) / 2.001f32).sqrt();
    assert!((s.spread_rms_m - rms).abs() < 1e-4);
    assert_eq!(s.max_distance_m, 10.0);
    assert_eq!(s.score, (100.0 * rms * (1.0 + s.effective_pieces).log2() + 0.5).floor() as i64);
    let none = Summary::of(&[]);
    assert_eq!((none.score, none.effective_pieces, none.spread_rms_m), (0, 0.0, 0.0));
}

#[test]
fn reach_matches_the_web_version() {
    // the former web version's aim.js reachOf: sqrt(max(K y boost / 2 / (4 kg/m² * 3 m/s) - R0², 0.0004)), K 20, R0 0.1, cone x3
    assert!((reach(0.5, false) - (20.0f32 * 0.5 * 0.5 / 12.0 - 0.01).sqrt()).abs() < 1e-6);
    assert!((reach(1.0, true) - (20.0f32 * 3.0 * 0.5 / 12.0 - 0.01).sqrt()).abs() < 1e-6);
    assert_eq!(reach(0.0, false), 0.02);
    assert!(reach(2.0, false) > reach(1.0, false));
}
