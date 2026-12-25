//! Tests of the sound: detection of impacts in a recording, the synthesised sounds, and the WAV dump.
use super::*;

/// Bodies dropped from `heights` onto the floor at y = 0 (bouncing at 30 %), integrated like Rapier
/// (semi-implicit Euler), recorded for `steps` steps.
fn drop_frames(heights: &[f32], steps: usize) -> Vec<Vec<[f32; 7]>> {
    let mut y: Vec<f32> = heights.to_vec();
    let mut v = vec![0.0f32; heights.len()];
    let mut frames = vec![];
    for _ in 0..steps {
        frames.push(y.iter().enumerate().map(|(j, &y)| [j as f32, y, 0.0, 0.0, 0.0, 0.0, 1.0]).collect());
        for j in 0..y.len() {
            v[j] -= GRAVITY * DT;
            y[j] += v[j] * DT;
            if y[j] < 0.0 {
                y[j] = 0.0;
                v[j] = -v[j] * 0.3;
                if v[j] < 0.05 {
                    v[j] = 0.0;
                }
            }
        }
    }
    frames
}

fn infos(n: usize) -> Vec<BodyInfo> {
    (0..n).map(|j| BodyInfo { mass: 0.2 + j as f32 * 0.1, mat: Material::ALL[j % Material::ALL.len()] }).collect()
}

#[test]
fn resting_and_falling_bodies_are_silent() {
    // high enough not to land within the recording
    let frames = drop_frames(&[0.0, 50.0, 80.0], 200);
    let hits = Detector::default().scan(&frames, &infos(3));
    assert!(hits.is_empty(), "{hits:?}");
}

#[test]
fn a_landing_is_one_hit() {
    let frames = drop_frames(&[1.0], 240);
    let hits = Detector::default().scan(&frames, &infos(1));
    assert!(!hits.is_empty());
    // falling 1 m takes 0.45 s: the first hit is there, with the energy of ~4.4 m/s stopped
    let first = hits[0];
    assert!((first.step as f32 * DT - 0.45).abs() < 0.03, "{first:?}");
    assert!(first.energy > 0.5 * 0.2 * 3.0 * 3.0, "{first:?}");
    // the bounces are quieter, and at least REFRACTORY steps apart
    for w in hits.windows(2) {
        assert!(w[1].energy < w[0].energy && w[1].step >= w[0].step + REFRACTORY, "{hits:?}");
    }
}

#[test]
fn detection_is_deterministic_and_incremental() {
    let heights: Vec<f32> = (0..30).map(|j| 0.2 + (j as f32 * 0.37) % 1.5).collect();
    let frames = drop_frames(&heights, 400);
    let bodies = infos(heights.len());
    let full = Detector::default().scan(&frames, &bodies);
    assert_eq!(full, Detector::default().scan(&frames, &bodies));
    // as the live run sees it: a few steps per rendered frame
    let mut d = Detector::default();
    let mut parts = vec![];
    let mut n = 1;
    while n <= frames.len() {
        parts.extend(d.scan(&frames[..n], &bodies));
        n += 1 + n % 7;
    }
    parts.extend(d.scan(&frames, &bodies));
    assert_eq!(full, parts);
    assert!(full.windows(2).all(|w| w[0].step <= w[1].step));
}

#[test]
fn a_step_starts_at_most_max_per_step_voices_the_loudest() {
    // 40 bodies of growing mass land in the same step
    let frames = drop_frames(&[1.0; 40], 120);
    let bodies = infos(40);
    let hits = Detector::default().scan(&frames, &bodies);
    let mut per_step: HashMap<usize, Vec<usize>> = HashMap::new();
    for h in &hits {
        per_step.entry(h.step).or_default().push(h.body);
    }
    assert!(!per_step.is_empty());
    for bodies_hit in per_step.values() {
        assert!(bodies_hit.len() <= MAX_PER_STEP);
    }
    let first = per_step.keys().min().unwrap();
    assert_eq!(per_step[first], (40 - MAX_PER_STEP..40).rev().collect::<Vec<_>>()); // the heaviest
    // and a rendered frame starts at most MAX_PER_FRAME of them, or fewer when voices are still playing
    let many: Vec<Impact> = (0..50).map(|j| Impact { step: j / 3, body: j, energy: j as f32, mass: 1.0, mat: Material::Metal }).collect();
    let picked = pick_voices(many.clone(), 100);
    assert_eq!(picked.len(), MAX_PER_FRAME);
    assert_eq!(picked[0].body, 49);
    assert_eq!(pick_voices(many.clone(), 2).len(), 2);
    assert!(pick_voices(many, 0).is_empty());
}

#[test]
fn pitch_jitter_is_seeded_and_small() {
    for (b, s) in [(0, 0), (3, 17), (250, 1400)] {
        let a = impact_speed(b, s, 1.0);
        assert_eq!(a, impact_speed(b, s, 1.0));
        assert!((0.94..=1.06).contains(&a), "{a}");
        assert!(impact_variant(b, s) < VARIANTS);
    }
    assert_ne!(impact_speed(1, 10, 1.0), impact_speed(2, 10, 1.0));
    assert!(impact_speed(1, 10, 10.0) < impact_speed(1, 10, 0.1)); // heavier is lower
}

#[test]
fn playback_windows_partition_the_recording() {
    let frames = 300;
    let dt = DT as f64;
    // a replay from the start at an uneven frame rate reaches every step exactly once, the explosion first
    let mut t = 0.0;
    let mut seen = vec![];
    for i in 0.. {
        let t1 = (t + 0.007 + (i % 5) as f64 * 0.004).min((frames - 1) as f64 * dt);
        seen.extend(crossed(t, t1, frames));
        if t1 >= (frames - 1) as f64 * dt {
            break;
        }
        t = t1;
    }
    assert_eq!(seen, (0..frames).collect::<Vec<_>>());
    // paused (or seeked: the window starts where the seek left it) crosses nothing
    assert!(crossed(1.0, 1.0, frames).is_empty());
    assert!(crossed(1.2, 0.3, frames).is_empty());
    assert_eq!(crossed(0.0, 0.5 * dt, frames), 0..1);
}

fn check_buffer(name: &str, s: &[f32]) {
    assert!(s.len() > 100, "{name}: {} samples", s.len());
    assert!(s.iter().all(|x| x.is_finite()), "{name}: NaN or inf");
    let peak = s.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    assert!(peak > 0.5 && peak <= 0.96, "{name}: peak {peak}");
    assert_eq!(*s.last().unwrap(), 0.0, "{name}: does not end at silence");
    let tail = &s[s.len() - s.len() / 50..];
    assert!(tail.iter().all(|x| x.abs() < 0.05), "{name}: loud tail");
    let rms = |p: &[f32]| (p.iter().map(|x| x * x).sum::<f32>() / p.len() as f32).sqrt();
    let tenth = s.len() / 10;
    assert!(rms(&s[s.len() - tenth..]) < 0.25 * rms(&s[..tenth]), "{name}: no decay");
}

fn blasts() -> Vec<(String, Blast)> {
    vec![
        ("explosion_small".into(), Blast { yld: 0.1, shaped: 0.0 }),
        ("explosion_default".into(), Blast { yld: 0.5, shaped: 0.0 }),
        ("explosion_big".into(), Blast { yld: 4.0, shaped: 0.0 }),
        ("explosion_max".into(), Blast { yld: 16.0, shaped: 0.0 }),
        ("explosion_shaped".into(), Blast { yld: 0.5, shaped: 1.0 }),
        ("explosion_shaped_big".into(), Blast { yld: 4.0, shaped: 1.0 }),
    ]
}

fn all_sounds() -> Vec<(String, Vec<f32>)> {
    let mut out: Vec<(String, Vec<f32>)> = blasts().into_iter().map(|(n, b)| (n, explosion(b))).collect();
    for m in Material::ALL {
        for v in 0..VARIANTS {
            out.push((format!("impact_{}_{v}", m.name()), impact(m, v)));
        }
    }
    out.push(("ui_click".into(), ui_click()));
    out.push(("ui_place".into(), ui_place()));
    out.push(("ui_remove".into(), ui_remove()));
    out
}

/// Also writes every sound as a WAV into BOOM_SOUND_DUMP=<dir>, when set, to listen to them.
#[test]
fn synthesised_sounds_are_clean_and_end_in_silence() {
    let dump = std::env::var_os("BOOM_SOUND_DUMP").map(std::path::PathBuf::from);
    if let Some(d) = &dump {
        std::fs::create_dir_all(d).unwrap();
    }
    for (name, s) in all_sounds() {
        check_buffer(&name, &s);
        if let Some(d) = &dump {
            std::fs::write(d.join(format!("{name}.wav")), wav(&s)).unwrap();
        }
    }
}

/// Share of the energy of `s` that a filter keeps.
fn share(s: &[f32], keep: impl Fn(&mut Svf, &mut Svf, f32) -> f32) -> f32 {
    let (mut a, mut b) = (Svf::new(), Svf::new());
    let kept: f32 = s.iter().map(|&x| keep(&mut a, &mut b, x).powi(2)).sum();
    kept / s.iter().map(|x| x * x).sum::<f32>()
}

fn high(a: &mut Svf, b: &mut Svf, x: f32) -> f32 {
    b.run(a.run(x, 2000.0, 0.7).2, 2000.0, 0.7).2
}

fn low_mid(a: &mut Svf, b: &mut Svf, x: f32) -> f32 {
    b.run(a.run(x, 80.0, 0.7).2, 500.0, 0.7).0
}

fn rms(p: &[f32]) -> f32 {
    (p.iter().map(|x| x * x).sum::<f32>() / p.len() as f32).sqrt()
}

#[test]
fn explosions_are_a_crisp_crack_over_a_held_heavy_body() {
    for b in blasts().into_iter().map(|(_, b)| b) {
        let s = explosion(b);
        let m = peak(&s);
        // the crack is the loudest moment, and it comes at once
        let p = s.iter().position(|x| x.abs() == m).unwrap();
        assert!(p < samples(0.001), "{b:?}: peak at {:.2} ms", p as f32 / RATE as f32 * 1000.0);
        // the crack survives: much of the first 50 ms is above 2 kHz
        let hi = share(&s[..samples(0.05)], high);
        // weight: a good part of the first 300 ms is 80 - 500 Hz, the boom and its harmonics
        let lm = share(&s[..samples(0.3)], low_mid);
        // held, not a click: 50 - 250 ms in, within 10 dB of the loudest 5 ms
        let loudest = s[..samples(0.3)].chunks(samples(0.005)).map(rms).fold(0.0f32, f32::max);
        let held = rms(&s[samples(0.05)..samples(0.25)]) / loudest;
        // dense: the first 300 ms is loud for its peak
        let dense = rms(&s[..samples(0.3)]) / m;
        eprintln!("{b:?}: above 2 kHz {hi:.2}, 80 - 500 Hz {lm:.2}, held {:.1} dB, density {:.1} dB",
            20.0 * held.log10(), 20.0 * dense.log10());
        assert!(hi > 0.3, "{b:?}: above 2 kHz {hi:.2}");
        assert!((0.25..0.7).contains(&lm), "{b:?}: 80 - 500 Hz {lm:.2}");
        assert!(held > 0.316, "{b:?}: held {held:.2}");
        assert!(dense > 0.16, "{b:?}: density {dense:.2}");
    }
}

#[test]
fn glass_and_metal_hits_are_bright_and_short() {
    for m in [Material::Glass, Material::Metal] {
        for v in 0..VARIANTS {
            let s = impact(m, v);
            let h = share(&s[..samples(0.05)], high);
            assert!(h > 0.4, "{m:?} {v}: above 2 kHz {h:.2}");
            // -40 dB within 0.6 s, as recorded hits are
            let rms = |p: &[f32]| (p.iter().map(|x| x * x).sum::<f32>() / p.len() as f32).sqrt();
            let (start, late) = (rms(&s[..samples(0.01)]), rms(&s[samples(0.6)..samples(0.62)]));
            assert!(late < start * 0.01, "{m:?} {v}: {late} vs {start}");
        }
    }
}

#[test]
fn bigger_blasts_are_louder_longer_and_lower() {
    let (small, big) = (Blast { yld: 0.25, shaped: 0.0 }, Blast { yld: 4.0, shaped: 0.0 });
    assert!(big.gain() > small.gain());
    assert!(explosion(big).len() > explosion(small).len());
    // more of a big blast's energy is low: count zero crossings in its first 0.3 s
    let crossings = |s: &[f32]| s[..samples(0.3)].windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    assert!(crossings(&explosion(big)) < crossings(&explosion(small)));
    // shaped: sharper, so more high-frequency crossings than a blast of the same yield
    assert!(crossings(&explosion(Blast { yld: 0.25, shaped: 1.0 })) > crossings(&explosion(small)));
    assert_eq!(Blast::from_key(Blast { yld: 0.5, shaped: 0.5 }.key()), Blast { yld: 0.5, shaped: 0.5 });
}

/// monitor_c01 blown up with a default charge, run to the end: its recording and bodies.
fn real_recording(data: &std::path::Path) -> (Vec<Vec<[f32; 7]>>, Vec<BodyInfo>) {
    let scene: boom_core::sim::Scene = serde_json::from_value(serde_json::json!({"seed": 7,
        "objects": [{"id": "obj1", "asset": "monitor_c01", "pose": {"pos": [0.0, 0.0, 0.0]}}]})).unwrap();
    let assets = HashMap::from([("monitor_c01".to_string(), boom_core::asset::Asset::load(&data.join("monitor_c01")).unwrap())]);
    let mut sim = Sim::new(&scene, &assets);
    let c = sim.charge_at("obj1", "c0", "blast", 0.5);
    sim.detonate(&[c]);
    while sim.phase == boom_core::sim::Phase::Live {
        sim.tick();
    }
    let bodies = body_infos(&sim);
    (sim.frames, bodies)
}

#[test]
fn a_real_recording_sounds_the_same_every_time() {
    let Some(data) = boom_core::testdata::data_dir(&["monitor_c01"]) else { return };
    let (frames, bodies) = real_recording(&data);
    let hits = Detector::default().scan(&frames, &bodies);
    // Again: the same recording, so the same sounds; and the live run (a few steps a frame) finds the same
    let (frames2, bodies2) = real_recording(&data);
    assert_eq!(bodies, bodies2);
    assert_eq!(hits, Detector::default().scan(&frames2, &bodies2));
    let mut d = Detector::default();
    let live: Vec<Impact> = (1..=frames.len()).step_by(3).chain([frames.len()]).flat_map(|n| d.scan(&frames[..n], &bodies)).collect();
    assert_eq!(hits, live);
    assert!(!hits.is_empty());
    let mut per_step: HashMap<usize, usize> = HashMap::new();
    for h in &hits {
        *per_step.entry(h.step).or_default() += 1;
    }
    assert!(per_step.values().all(|&n| n <= MAX_PER_STEP));
    let loud = hits.iter().filter(|h| impact_gain(h.energy) > 0.3).count();
    let mats: HashMap<&str, usize> = hits.iter().fold(HashMap::new(), |mut m, h| { *m.entry(h.mat.name()).or_default() += 1; m });
    println!("{} bodies, {} steps: {} hits ({loud} loud) in {} steps, by material {mats:?}", bodies.len(), frames.len(), hits.len(), per_step.len());
}

#[test]
fn wav_header_is_valid() {
    let w = wav(&[0.0, 1.0, -1.0]);
    assert_eq!(&w[..4], b"RIFF");
    assert_eq!(w.len(), 44 + 6);
    assert_eq!(i16::from_le_bytes([w[46], w[47]]), 32767);
}
