//! Env-gated self-tests for the look of the game (give a scene; both run without vsync and exit when done).
//!
//! BOOM_BENCH=1: frame times of 3 s aiming (the camera turning), the explosion as it is computed (one blast charge
//! on every object, yield BOOM_BENCH_YIELD, default 1.0) and its replay at 1x; logs fps and slow frames of each.
//! BOOM_FX_SHOTS=<dir>: screenshots before, during and after a detonation (live and at fixed replay times), then
//! the same replay times after Again, to compare (the effects are a function of replay time only).
use crate::{Action, Game, Mode, Orbit, Replay};
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use boom_core::sim::DT;
use std::path::PathBuf;
use std::time::Instant;

/// Charges for the self-tests: one on the first chunk of each object (the first `n`), kinds from `kinds` in turn.
fn charge_all(game: &mut Game, n: usize, kinds: &[&str], yld: f32) {
    game.charges.clear();
    let ids: Vec<String> = game.scene.objects.iter().take(n).map(|o| o.id.clone()).collect();
    for (k, id) in ids.iter().enumerate() {
        let c = game.sim.charge_at(id, "c0", kinds[k % kinds.len()], yld);
        game.charges.push(c);
    }
}

#[derive(Default)]
pub struct Bench {
    frame: u32,
    phase: u32,
    times: Vec<f64>,
    live_from: Option<Instant>,
}

fn report(name: &str, times: &[f64], extra: &str) {
    if times.is_empty() {
        return;
    }
    let mut s: Vec<f64> = times.to_vec();
    s.sort_by(f64::total_cmp);
    let total: f64 = s.iter().sum();
    let pct = |p: f64| s[((s.len() - 1) as f64 * p) as usize] * 1e3;
    info!("bench {name}: {} frames, {:.0} fps avg, frame ms p50 {:.2} p95 {:.2} p99 {:.2} max {:.2}{extra}", s.len(), s.len() as f64 / total,
        pct(0.5), pct(0.95), pct(0.99), s[s.len() - 1] * 1e3);
}

pub fn bench(time: Res<Time<Real>>, mut game: ResMut<Game>, mut orbit: ResMut<Orbit>, mut b: Local<Bench>, mut exit: MessageWriter<AppExit>) {
    b.frame += 1;
    let dt = time.delta_secs_f64();
    orbit.yaw += 0.35 * dt as f32; // keep the view changing, as a player's would
    if b.frame < 90 {
        return; // window, shaders and the first settle
    }
    match b.phase {
        0 => {
            b.times.push(dt);
            if b.times.iter().sum::<f64>() >= 3.0 {
                report("aim", &b.times, "");
                b.times.clear();
                let yld = std::env::var("BOOM_BENCH_YIELD").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
                charge_all(&mut game, crate::MAX_CHARGES, &["blast"], yld);
                game.act(Action::Detonate);
                b.live_from = Some(Instant::now());
                b.phase = 1;
            }
        }
        1 => {
            b.times.push(dt);
            if game.mode == Mode::Done {
                let wall = b.live_from.map(|t| t.elapsed().as_secs_f64()).unwrap_or(1.0);
                let sim = game.sim.frames.len() as f64 * DT as f64;
                report("live", &b.times, &format!(", {sim:.2} s simulated in {wall:.2} s, {:.2} ms/step, {} bodies", game.step_ms, game.sim.alive_bodies()));
                b.times.clear();
                game.act(Action::Replay);
                b.phase = 2;
            }
        }
        2 => {
            b.times.push(dt);
            if game.replay.as_ref().is_some_and(|r| !r.playing) {
                report("replay", &b.times, &format!(", {} bodies", game.sim.alive_bodies()));
                exit.write(AppExit::Success);
                b.phase = 3;
            }
        }
        _ => {}
    }
}

/// Replay times (s) the effect screenshots are taken at.
const SHOT_TIMES: [f64; 9] = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2];
const AGAIN_TIMES: [f64; 2] = [0.05, 0.2]; // compared after Again

#[derive(Default)]
pub struct FxShots {
    frame: u32,
    stage: u32,
    at: u32,
    k: usize,
    live: usize,
}

pub fn fx_shots(mut commands: Commands, mut game: ResMut<Game>, mut s: Local<FxShots>, mut exit: MessageWriter<AppExit>) {
    let Some(dir) = std::env::var_os("BOOM_FX_SHOTS").map(PathBuf::from) else { return };
    if s.frame == 0 {
        std::fs::create_dir_all(&dir).expect("BOOM_FX_SHOTS: cannot create the screenshot folder");
    }
    s.frame += 1;
    let since = s.frame - s.at;
    let mut shot = |name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(format!("{name}.png"))));
    };
    let next = |s: &mut FxShots| { s.stage += 1; s.at = s.frame; };
    match s.stage {
        0 if since >= 60 => {
            let kinds = std::env::var("BOOM_FX_KINDS").unwrap_or_else(|_| "blast,shaped".into());
            let kinds: Vec<&str> = kinds.split(',').collect();
            let n = std::env::var("BOOM_FX_CHARGES").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
            let yld = std::env::var("BOOM_FX_YIELD").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            charge_all(&mut game, n, &kinds, yld);
            next(&mut s);
        }
        1 if since >= 60 => { shot("aim"); next(&mut s); }
        2 if since >= 5 => { game.act(Action::Detonate); next(&mut s); }
        3 => {
            // live: the first frames the run reaches 3, 12 and 40 recorded steps
            let n = game.sim.frames.len();
            let marks = [3, 12, 40];
            if s.live < marks.len() && n >= marks[s.live] {
                shot(&format!("live_{:03}", marks[s.live]));
                s.live += 1;
            }
            if game.mode == Mode::Done {
                shot("done");
                info!("fx shots: {} frames recorded, {} bodies", n, game.sim.alive_bodies());
                next(&mut s);
            }
        }
        4 | 6 if since >= 3 => {
            // seek, wait two frames, shoot
            let (times, tag): (&[f64], &str) = if s.stage == 4 { (&SHOT_TIMES, "replay") } else { (&AGAIN_TIMES, "again") };
            if s.k < times.len() {
                if since == 3 {
                    game.replay = Some(Replay { t: times[s.k], playing: false });
                } else if since >= 6 {
                    shot(&format!("{tag}_{:04}", (times[s.k] * 1000.0).round() as u32));
                    s.k += 1;
                    s.at = s.frame - 2;
                }
            } else {
                s.k = 0;
                if s.stage == 4 { game.act(Action::Again); }
                next(&mut s);
            }
        }
        5 if game.mode == Mode::Done => next(&mut s),
        7 if since >= 10 => { exit.write(AppExit::Success); next(&mut s); }
        _ => {}
    }
}
