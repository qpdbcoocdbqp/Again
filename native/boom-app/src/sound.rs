//! Sound: a procedural explosion, debris impacts and UI clicks. No audio files: every sound is synthesised into a
//! mono f32 buffer (impacts and clicks at start-up, the explosion at each detonation, since it depends on the charges)
//! and played through `Synth`, a custom `Decodable` asset. Bevy's own `AudioSource` would need a decoder feature
//! (`wav`), which this build does not enable.
//!
//! Impacts come from the recording (`sim.frames`): a body whose velocity jumps between two steps by more than gravity
//! explains, while its speed does not grow, has hit something. The detection is a pure function of the frames, so
//! Again and the replay hear the hits the live run heard (only the per-frame voice cap depends on the frame rate).
//!
//! Sync: while the explosion runs, the hits found in the steps simulated this frame sound (LOOK steps late); in the
//! replay, those of the recorded steps whose time the playback crosses this frame. A seek or a pause crosses nothing:
//! it plays nothing (voices pause with the replay, a seek or a restart cuts them).
//!
//! Keys: O sound on / off, - and = volume down / up. Env: BOOM_AUDIO=0 (or off) no sound at all (headless runs, CI),
//! BOOM_VOLUME=0..1 the start volume (default 0.8). The tests write every sound as a WAV into BOOM_SOUND_DUMP=<dir>.
use crate::{libui, Game, Mode};
use bevy::audio::{
    AddAudioSource, AudioPlayer, AudioSink, AudioSinkPlayback, ChannelCount, Decodable, GlobalVolume, PlaybackSettings,
    Sample, SampleRate, Source, Volume,
};
use bevy::prelude::*;
use boom_core::sim::{Charge, Sim, DT};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

pub const RATE: u32 = 44_100;
const GRAVITY: f32 = 9.81; // Rapier's default, which the sim uses
const DV_MIN: f32 = 0.45; // m/s: a velocity jump beyond gravity smaller than this is a contact, not a hit
const E_MIN: f32 = 0.004; // J: quieter hits are not heard
const E_LOUD: f32 = 25.0; // J: a hit this hard plays at full loudness
const REFRACTORY: usize = 12; // steps: one hit per body per 100 ms (a contact spreads over a few steps)
const LOOK: usize = 2; // steps after the start of a hit that count towards its strength
pub const MAX_PER_STEP: usize = 2; // impacts one step may start (the loudest win)
pub const MAX_PER_FRAME: usize = 4; // impact voices one rendered frame may start
const MAX_ACTIVE: usize = 12; // impact voices playing at once
pub const VARIANTS: usize = 4; // recordings per material, picked per hit
const VOLUME_STEP: f32 = 0.1;
const SHOW_FOR: f64 = 1.5; // s the volume label stays up after a change

/// What a piece sounds like, from `physics.parts[part].kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Material {
    Metal,
    Glass,
    Plastic,
    Rubber,
    Wood,
    Soft, // fabric, leather, paperboard
}

impl Material {
    pub const ALL: [Material; 6] = [Material::Metal, Material::Glass, Material::Plastic, Material::Rubber, Material::Wood, Material::Soft];

    pub fn from_kind(kind: &str) -> Material {
        match kind {
            "metal" | "steel" | "aluminium" | "aluminum" | "iron" => Material::Metal,
            "glass" | "ceramic" => Material::Glass,
            "rubber" => Material::Rubber,
            "wood" => Material::Wood,
            "fabric" | "leather" | "paperboard" | "paper" | "cloth" | "foam" => Material::Soft,
            _ => Material::Plastic,
        }
    }

    #[cfg(test)]
    pub fn name(self) -> &'static str {
        match self {
            Material::Metal => "metal",
            Material::Glass => "glass",
            Material::Plastic => "plastic",
            Material::Rubber => "rubber",
            Material::Wood => "wood",
            Material::Soft => "soft",
        }
    }
}

/// A body of the recording, as far as its sound goes: position j in `sim.order` is `bodies[j]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyInfo {
    pub mass: f32,
    pub mat: Material,
}

/// Mass and material (that of its heaviest piece) of every body in `sim.order`.
fn body_infos(sim: &Sim) -> Vec<BodyInfo> {
    sim.order.iter().map(|&bi| {
        let mut mass = 0.0;
        let mut heaviest: (f32, &str) = (f32::MIN, "plastic");
        for pc in sim.bodies[bi].pieces.iter().filter_map(|h| sim.pieces.get(h)) {
            mass += pc.mass;
            if pc.mass > heaviest.0 {
                heaviest = (pc.mass, &pc.kind);
            }
        }
        BodyInfo { mass: f32::max(mass, 1e-3), mat: Material::from_kind(heaviest.1) }
    }).collect()
}

/// A hit: body `body` (position in `sim.order`) at recorded step `step`, with the kinetic energy of the velocity jump.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Impact {
    pub step: usize,
    pub body: usize,
    pub energy: f32,
    pub mass: f32,
    pub mat: Material,
}

/// Finds the impacts in a recording, step by step as it grows; scanning in pieces gives what one scan gives.
#[derive(Debug, Clone, Default)]
pub struct Detector {
    next: usize,                // the first step not scanned yet
    last: Vec<Option<usize>>,   // step of each body's last hit
}

fn vel(a: &[f32; 7], b: &[f32; 7]) -> [f32; 3] {
    let k = 1.0 / DT;
    [(b[0] - a[0]) * k, (b[1] - a[1]) * k, (b[2] - a[2]) * k]
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Velocity change beyond gravity from `v` (the velocity before) to the velocity `steps` steps later.
fn jump(v: [f32; 3], later: [f32; 3], steps: usize) -> f32 {
    norm([later[0] - v[0], later[1] - v[1] + GRAVITY * DT * steps as f32, later[2] - v[2]])
}

impl Detector {
    /// The impacts of the steps recorded since the last call (at most MAX_PER_STEP a step, the loudest), in step order.
    /// A step is scanned once LOOK more steps are recorded: a hit's velocity change can spread over a few steps.
    pub fn scan(&mut self, frames: &[Vec<[f32; 7]>], bodies: &[BodyInfo]) -> Vec<Impact> {
        if self.last.len() < bodies.len() {
            self.last.resize(bodies.len(), None);
        }
        let mut out = vec![];
        let upto = frames.len().saturating_sub(LOOK);
        for k in self.next.max(2)..upto {
            let mut hits = vec![];
            for (j, b) in bodies.iter().enumerate() {
                let Some(p) = (k - 2..=k + LOOK).map(|i| frames[i].get(j)).collect::<Option<Vec<_>>>() else { continue };
                let (v1, v2) = (vel(p[0], p[1]), vel(p[1], p[2]));
                // what gravity does not explain (a free body's v2 - v1 is exactly -g DT: Rapier integrates semi-implicitly)
                let dv = jump(v1, v2, 1);
                if dv < DV_MIN || norm(v2) > norm(v1) + 0.1 * dv {
                    continue; // a resting contact, or the body was pushed (it is the one that hit it that sounds)
                }
                if self.last[j].is_some_and(|l| k < l + REFRACTORY) {
                    continue;
                }
                self.last[j] = Some(k);
                // the whole change, over the next LOOK steps too
                let dv = (1..=LOOK).map(|m| jump(v1, vel(p[m + 1], p[m + 2]), m + 1)).fold(dv, f32::max);
                let energy = 0.5 * b.mass * dv * dv;
                if energy >= E_MIN {
                    hits.push(Impact { step: k, body: j, energy, mass: b.mass, mat: b.mat });
                }
            }
            hits.sort_by(|a, b| b.energy.total_cmp(&a.energy).then(a.body.cmp(&b.body)));
            hits.truncate(MAX_PER_STEP);
            out.extend(hits);
        }
        self.next = self.next.max(upto);
        out
    }
}

/// The loudest `room` (at most MAX_PER_FRAME) of the impacts that start in one rendered frame.
pub fn pick_voices(mut hits: Vec<Impact>, room: usize) -> Vec<Impact> {
    hits.sort_by(|a, b| b.energy.total_cmp(&a.energy).then(a.step.cmp(&b.step)).then(a.body.cmp(&b.body)));
    hits.truncate(room.min(MAX_PER_FRAME));
    hits
}

/// Playback volume of a hit with kinetic energy `e`: logarithmic between E_MIN and E_LOUD.
pub fn impact_gain(e: f32) -> f32 {
    let l = ((e.max(1e-9).log10() - E_MIN.log10()) / (E_LOUD.log10() - E_MIN.log10())).clamp(0.0, 1.0);
    0.05 + 0.55 * l
}

/// Playback speed (pitch) of a hit: heavier is lower, plus a few percent of jitter seeded by body and step.
pub fn impact_speed(body: usize, step: usize, mass: f32) -> f32 {
    let r = unit(hash(body as u64, step as u64));
    let size = (1.0 / mass.max(0.01)).powf(0.08).clamp(0.8, 1.3);
    (0.94 + 0.12 * r) * size
}

/// Which of the VARIANTS of the material a hit plays.
pub fn impact_variant(body: usize, step: usize) -> usize {
    (hash(body as u64, step as u64) >> 40) as usize % VARIANTS
}

/// The recorded steps a playback from `t0` to `t1` (seconds) crosses: t0 <= k DT < t1, and the last one once the
/// playback reaches the end. Consecutive windows never share a step.
pub fn crossed(t0: f64, t1: f64, frames: usize) -> Range<usize> {
    if frames == 0 || t1 <= t0 {
        return 0..0;
    }
    let dt = DT as f64;
    let at = |t: f64| ((t / dt) - 1e-6).ceil().max(0.0) as usize;
    let to = if t1 >= (frames - 1) as f64 * dt - 1e-9 { frames } else { at(t1) };
    at(t0).min(frames)..to.min(frames)
}

/// The charges of one detonation, as far as its sound goes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blast {
    pub yld: f32,    // all charges together
    pub shaped: f32, // share of the yield in shaped charges (0..1)
}

impl Blast {
    pub fn of(charges: &[Charge]) -> Blast {
        let yld: f32 = charges.iter().map(|c| c.yld.max(0.0)).sum();
        let shaped: f32 = charges.iter().filter(|c| c.kind == "shaped").map(|c| c.yld.max(0.0)).sum();
        Blast { yld: yld.max(0.05), shaped: if yld > 0.0 { shaped / yld } else { 0.0 } }
    }

    /// Rounded, for the cache: yield in steps of 0.05, shaped share in quarters.
    fn key(self) -> (u32, u32) {
        ((self.yld * 20.0).round().clamp(1.0, 400.0) as u32, (self.shaped * 4.0).round().clamp(0.0, 4.0) as u32)
    }

    fn from_key(k: (u32, u32)) -> Blast {
        Blast { yld: k.0 as f32 / 20.0, shaped: k.1 as f32 / 4.0 }
    }

    /// Yield relative to one default charge (0.5).
    fn rel(self) -> f32 {
        (self.yld / 0.5).max(0.05)
    }

    /// Playback volume: bigger is louder.
    pub fn gain(self) -> f32 {
        (0.45 + 0.18 * (1.0 + self.rel()).log2()).clamp(0.4, 1.0)
    }
}

// ---- synthesis ----

/// splitmix64
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        unit(self.next())
    }

    fn noise(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// 0..1 from the top 24 bits.
fn unit(x: u64) -> f32 {
    (x >> 40) as f32 / (1u64 << 24) as f32
}

pub fn hash(a: u64, b: u64) -> u64 {
    Rng::new(a.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ b.rotate_left(29)).next()
}

/// One-pole low-pass; `x - run(x)` is the matching high-pass.
struct Lp {
    a: f32,
    y: f32,
}

impl Lp {
    fn new(fc: f32) -> Lp {
        Lp { a: 1.0 - (-TAU * fc / RATE as f32).exp(), y: 0.0 }
    }

    fn run(&mut self, x: f32) -> f32 {
        self.y += self.a * (x - self.y);
        self.y
    }
}

/// Biquad band-pass (RBJ, 0 dB peak).
struct Bp {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Bp {
    fn new(fc: f32, q: f32) -> Bp {
        let w0 = TAU * fc.min(RATE as f32 * 0.45) / RATE as f32;
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Bp { b0: alpha / a0, b2: -alpha / a0, a1: -2.0 * w0.cos() / a0, a2: (1.0 - alpha) / a0, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        (self.x2, self.x1, self.y2, self.y1) = (self.x1, x, self.y1, y);
        y
    }
}

/// A small room: four damped feedback combs mixed under the dry sound.
fn reverb(buf: &mut [f32], mix: f32) {
    const DELAYS: [usize; 4] = [1311, 1637, 1813, 1931];
    let mut wet = vec![0.0f32; buf.len()];
    for d in DELAYS {
        let (mut line, mut pos, mut damp) = (vec![0.0f32; d], 0, 0.0f32);
        for (i, w) in wet.iter_mut().enumerate() {
            let y = line[pos];
            damp += 0.35 * (y - damp);
            line[pos] = buf[i] + 0.7 * damp;
            pos = (pos + 1) % d;
            *w += y;
        }
    }
    for (b, w) in buf.iter_mut().zip(wet) {
        *b += mix * w / DELAYS.len() as f32;
    }
}

/// Remove DC, fade the last `fade` seconds to exact silence, scale the peak to `peak`.
fn finish(buf: &mut [f32], peak: f32, fade: f32) {
    let mut dc = Lp::new(20.0);
    for x in buf.iter_mut() {
        *x -= dc.run(*x);
    }
    let n = buf.len();
    let k = ((fade * RATE as f32) as usize).clamp(1, n.max(1));
    for i in 0..k.min(n) {
        buf[n - k + i] *= 0.5 * (1.0 + (PI * (i + 1) as f32 / k as f32).cos());
    }
    let m = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if m > 0.0 {
        let s = peak / m;
        buf.iter_mut().for_each(|x| *x *= s);
    }
}

fn samples(dur: f32) -> usize {
    (dur * RATE as f32) as usize
}

/// The explosion: a falling low boom, a noise rumble, a high crack (sharper and louder for shaped charges, which also
/// get a ringing zing), a mid-band blast body and a crackle of debris, in a small room. Bigger is lower and longer.
pub fn explosion(b: Blast) -> Vec<f32> {
    let y = b.rel();
    let big = (1.0 + y).log2(); // 0.07 (tiny) .. 5 (8 full charges)
    let p = y.powf(-0.15).clamp(0.6, 1.6); // pitch factor
    let s = b.shaped.clamp(0.0, 1.0);
    let dur = (1.6 + 0.45 * big).min(4.0);
    let n = samples(dur);
    let mut rng = Rng::new(hash((b.yld * 1000.0) as u64, (s * 100.0) as u64));
    let (mut rumble1, mut rumble2) = (Lp::new(220.0 * p), Lp::new(220.0 * p));
    let mut crack_lp = Lp::new(2200.0 + 1800.0 * s);
    let mut mid = Bp::new(520.0 * p, 0.9);
    let mut zing = Bp::new(4200.0, 3.0);
    let mut sparks = Bp::new(2600.0, 1.5);
    let tb = (0.30 + 0.12 * big) * (1.0 - 0.3 * s); // boom decay
    let tr = 0.55 + 0.2 * big; // rumble decay
    let tc = 0.022 * (1.0 - 0.55 * s); // crack decay
    let (crack_amp, boom_amp) = (1.3 + 0.9 * s, 0.75 - 0.25 * s);
    let mut phase = 0.0f32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let attack = 1.0 - (-t / 0.003).exp();
        let f = (48.0 + 90.0 * (-t / 0.09).exp()) * p;
        phase = (phase + TAU * f / RATE as f32) % TAU;
        let boom = (1.5 * phase.sin()).tanh() * (-t / tb).exp() * attack * boom_amp;
        let w = rng.noise();
        let rumble = rumble2.run(rumble1.run(w)) * 4.0 * (-t / tr).exp() * attack;
        let crack = (w - crack_lp.run(w)) * (-t / tc).exp() * crack_amp * (t / 0.0003).min(1.0);
        let body = mid.run(w) * 4.0 * (-t / 0.10).exp() * attack;
        let ring = zing.run(w) * s * 3.0 * (-t / 0.05).exp();
        // debris crackle: sparse kicks, rarer as time goes by
        let density = 900.0 * (-t / 0.25).exp() + 30.0 * (-t / 1.0).exp();
        let kick = if rng.unit() < density / RATE as f32 { rng.noise() } else { 0.0 };
        let spark = sparks.run(kick) * 9.0 * (-t / 0.8).exp();
        out.push(boom + 0.5 * rumble + crack + body + ring + spark);
    }
    reverb(&mut out, 0.22);
    finish(&mut out, 0.95, 0.3 * dur);
    out
}

/// How a material rings when hit: partials (frequency ratio, decay s, amplitude) over a base frequency, a noise
/// click, a pitch drop at the start (rubber), the length.
struct Recipe {
    base: f32,
    partials: &'static [(f32, f32, f32)],
    click: Click,
    click_amp: f32,
    click_decay: f32,
    drop: f32,
    dur: f32,
}

enum Click {
    High(f32),
    Band(f32, f32),
    Low(f32),
}

fn recipe(m: Material) -> Recipe {
    match m {
        // free-bar modes: a clink that rings
        Material::Metal => Recipe { base: 1150.0, partials: &[(1.0, 0.32, 1.0), (2.76, 0.2, 0.6), (5.40, 0.11, 0.4), (8.93, 0.06, 0.25)],
            click: Click::High(3000.0), click_amp: 0.5, click_decay: 0.004, drop: 0.0, dur: 0.6 },
        Material::Glass => Recipe { base: 2700.0, partials: &[(1.0, 0.22, 1.0), (2.32, 0.14, 0.7), (4.25, 0.08, 0.5), (6.63, 0.05, 0.3)],
            click: Click::High(5000.0), click_amp: 0.6, click_decay: 0.003, drop: 0.0, dur: 0.45 },
        // short and hollow: a tock
        Material::Plastic => Recipe { base: 480.0, partials: &[(1.0, 0.035, 1.0), (2.3, 0.02, 0.5), (3.9, 0.012, 0.3)],
            click: Click::Band(1500.0, 1.0), click_amp: 1.6, click_decay: 0.008, drop: 0.0, dur: 0.16 },
        // a dull bounce whose pitch falls
        Material::Rubber => Recipe { base: 140.0, partials: &[(1.0, 0.06, 1.0), (1.9, 0.03, 0.3)],
            click: Click::Low(400.0), click_amp: 3.0, click_decay: 0.015, drop: 0.5, dur: 0.22 },
        Material::Wood => Recipe { base: 600.0, partials: &[(1.0, 0.06, 1.0), (2.57, 0.035, 0.5), (4.21, 0.02, 0.3)],
            click: Click::Band(2000.0, 1.2), click_amp: 1.2, click_decay: 0.004, drop: 0.0, dur: 0.2 },
        // a padded thud
        Material::Soft => Recipe { base: 90.0, partials: &[(1.0, 0.03, 0.5)],
            click: Click::Low(600.0), click_amp: 4.0, click_decay: 0.03, drop: 0.2, dur: 0.16 },
    }
}

/// One recording of a hit on `m` (variants differ in pitch and in the detail of their partials).
pub fn impact(m: Material, variant: usize) -> Vec<f32> {
    let r = recipe(m);
    let mut rng = Rng::new(hash(m as u64 + 1, variant as u64));
    let spread = variant as f32 / (VARIANTS - 1) as f32 - 0.5;
    let base = r.base * (1.0 + 0.18 * spread) * (1.0 + 0.03 * rng.noise());
    let parts: Vec<(f32, f32, f32, f32)> = r.partials.iter()
        .map(|&(ratio, decay, amp)| (base * ratio * (1.0 + 0.02 * rng.noise()), decay * (1.0 + 0.15 * rng.noise()), amp * (1.0 + 0.2 * rng.noise()), rng.unit() * TAU))
        .filter(|p| p.0 < RATE as f32 * 0.4)
        .collect();
    let (mut lp, mut bp) = (Lp::new(match r.click { Click::High(f) | Click::Low(f) => f, Click::Band(f, _) => f }), None);
    if let Click::Band(f, q) = r.click {
        bp = Some(Bp::new(f, q));
    }
    const BEND: f32 = 0.012; // s: how fast the starting pitch drop settles
    let n = samples(r.dur);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let warped = t + r.drop * BEND * (1.0 - (-t / BEND).exp()); // phase time of a pitch that starts (1 + drop) high
        let ring: f32 = parts.iter().map(|&(f, d, a, ph)| a * (TAU * f * warped + ph).sin() * (-t / d).exp()).sum();
        let w = rng.noise();
        let c = match (&r.click, bp.as_mut()) {
            (Click::High(_), _) => w - lp.run(w),
            (Click::Low(_), _) => lp.run(w),
            (Click::Band(..), Some(b)) => b.run(w),
            (Click::Band(..), None) => 0.0,
        };
        let attack = (t / 0.0004).min(1.0);
        out.push((ring + c * r.click_amp * (-t / r.click_decay).exp()) * attack);
    }
    finish(&mut out, 0.9, 0.3 * r.dur);
    out
}

/// A short tone gliding from `f0` to `f1` with a touch of noise: the UI sounds.
fn blip(f0: f32, f1: f32, dur: f32, decay: f32, noise: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut hp = Lp::new(3000.0);
    let (n, mut phase) = (samples(dur), 0.0f32);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let f = f1 + (f0 - f1) * (-t / (dur * 0.3)).exp();
        phase = (phase + TAU * f / RATE as f32) % TAU;
        let w = rng.noise();
        let env = (-t / decay).exp() * (t / 0.0005).min(1.0);
        out.push((phase.sin() + noise * (w - hp.run(w))) * env);
    }
    finish(&mut out, 0.9, 0.3 * dur);
    out
}

pub fn ui_click() -> Vec<f32> {
    blip(2600.0, 2400.0, 0.035, 0.006, 0.6, 1)
}

pub fn ui_place() -> Vec<f32> {
    blip(700.0, 1250.0, 0.09, 0.025, 0.3, 2)
}

pub fn ui_remove() -> Vec<f32> {
    blip(1250.0, 650.0, 0.09, 0.025, 0.3, 3)
}

/// 16-bit PCM mono WAV, to listen to the sounds outside the game.
#[cfg(test)]
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&RATE.to_le_bytes());
    b.extend_from_slice(&(RATE * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}

// ---- playback ----

/// A synthesised sound (mono, RATE).
#[derive(Asset, TypePath, Debug, Clone)]
pub struct Synth {
    samples: Arc<[Sample]>,
}

impl Synth {
    fn new(samples: Vec<f32>) -> Synth {
        Synth { samples: samples.into() }
    }

    fn secs(&self) -> f64 {
        self.samples.len() as f64 / RATE as f64
    }
}

pub struct SynthDecoder {
    data: Arc<[Sample]>,
    pos: usize,
}

impl Iterator for SynthDecoder {
    type Item = Sample;

    fn next(&mut self) -> Option<Sample> {
        let s = self.data.get(self.pos).copied();
        self.pos += 1;
        s
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.data.len().saturating_sub(self.pos);
        (n, Some(n))
    }
}

impl Source for SynthDecoder {
    fn current_span_len(&self) -> Option<usize> {
        Some(if self.pos >= self.data.len() { 0 } else { self.data.len() })
    }

    fn channels(&self) -> ChannelCount {
        ChannelCount::MIN
    }

    fn sample_rate(&self) -> SampleRate {
        SampleRate::new(RATE).expect("RATE is not zero")
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(self.data.len() as f64 / RATE as f64))
    }
}

impl Decodable for Synth {
    type Decoder = SynthDecoder;

    fn decoder(&self) -> SynthDecoder {
        SynthDecoder { data: self.samples.clone(), pos: 0 }
    }
}

/// BOOM_AUDIO=0 / off / false / no turns all sound off.
fn audio_enabled() -> bool {
    std::env::var("BOOM_AUDIO").map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")).unwrap_or(true)
}

pub struct SoundPlugin;

impl Plugin for SoundPlugin {
    fn build(&self, app: &mut App) {
        if !audio_enabled() {
            info!("sound: off (BOOM_AUDIO)");
            return;
        }
        let volume = std::env::var("BOOM_VOLUME").ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(0.8).clamp(0.0, 1.0);
        app.add_audio_source::<Synth>()
            .insert_resource(Settings { muted: false, volume, shown_until: 0.0 })
            .insert_resource(GlobalVolume::new(Volume::Linear(volume)))
            .init_resource::<Track>()
            .add_systems(Startup, setup)
            .add_systems(Update, (
                watch.after(libui::actions).before(crate::step),
                play.after(crate::step),
                ui_sounds,
                controls,
                expire,
                label,
            ));
    }
}

#[derive(Resource)]
struct Settings {
    muted: bool,
    volume: f32,
    shown_until: f64,
}

/// The sounds made at start-up, and the explosions made so far (by `Blast::key`).
#[derive(Resource)]
struct Bank {
    impacts: Vec<Vec<(Handle<Synth>, f64)>>, // [material][variant], with its length in s
    click: (Handle<Synth>, f64),
    place: (Handle<Synth>, f64),
    remove: (Handle<Synth>, f64),
    blasts: HashMap<(u32, u32), (Handle<Synth>, f64)>,
}

/// The current detonation: what its recording sounds like.
struct Run {
    bodies: Vec<BodyInfo>,
    detector: Detector,
    impacts: Vec<Impact>, // in step order
    heard: usize,         // recorded steps already sounded live
    blast: (Handle<Synth>, f64),
    blast_gain: f32,
}

/// What the game looked like: at the end of the last frame, and this frame just before its physics step.
#[derive(Resource, Default)]
struct Track {
    run: Option<Run>,
    mode: Option<Mode>,
    frames: usize,
    last: Option<(f64, bool)>, // replay (time, playing) at the end of the last frame
    before: Option<(Mode, Option<(f64, bool)>)>, // mode and replay (time, playing) before the step
    started: usize, // voices started since the last log line
}

#[derive(Component)]
struct SceneVoice; // explosion or impact: pauses with the replay, stops on a seek or a new detonation

#[derive(Component)]
struct ImpactVoice;

/// When a voice is over for sure: without an audio device Bevy never starts (nor despawns) it.
#[derive(Component)]
struct Expire(f64);

#[derive(Component)]
struct SoundLabel;

fn setup(mut commands: Commands, mut synths: ResMut<Assets<Synth>>) {
    let t = std::time::Instant::now();
    let mut add = |s: Vec<f32>| {
        let s = Synth::new(s);
        let secs = s.secs();
        (synths.add(s), secs)
    };
    let impacts = Material::ALL.iter().map(|&m| (0..VARIANTS).map(|v| add(impact(m, v))).collect()).collect();
    let bank = Bank { impacts, click: add(ui_click()), place: add(ui_place()), remove: add(ui_remove()), blasts: HashMap::new() };
    info!("sound: {} sounds synthesised in {:.0} ms", Material::ALL.len() * VARIANTS + 3, t.elapsed().as_secs_f64() * 1e3);
    commands.insert_resource(bank);
    commands.spawn((SoundLabel, Text::new(""), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(crate::TEXT_ON),
        BackgroundColor(Color::srgba(0.08, 0.09, 0.11, 0.62)),
        Node { position_type: PositionType::Absolute, top: px(8), right: px(8), padding: UiRect::axes(px(10), px(6)), display: Display::None,
            border_radius: BorderRadius::all(px(6)), ..default() }));
}

fn spawn_voice(commands: &mut Commands, now: f64, sound: &(Handle<Synth>, f64), volume: f32, speed: f32) -> Entity {
    commands.spawn((
        AudioPlayer(sound.0.clone()),
        PlaybackSettings::DESPAWN.with_volume(Volume::Linear(volume)).with_speed(speed),
        Expire(now + sound.1 / speed as f64 + 0.5),
    )).id()
}

/// Before the physics step (after the input that may have detonated, paused or restarted the replay): notice a new
/// detonation, and remember where the replay stands.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn watch(mut commands: Commands, game: Res<Game>, mut track: ResMut<Track>, mut bank: ResMut<Bank>, mut synths: ResMut<Assets<Synth>>,
    voices: Query<Entity, With<SceneVoice>>) {
    let len = game.sim.frames.len();
    // a detonation restarts the recording at one frame; missed only if Again comes before the last one's first step
    let fresh = game.mode == Mode::Live && (track.mode != Some(Mode::Live) || len < track.frames);
    let left = game.mode == Mode::Aim && track.mode.is_some_and(|m| m != Mode::Aim);
    if fresh || left {
        for e in &voices {
            commands.entity(e).despawn();
        }
    }
    if fresh {
        let b = Blast::of(&game.charges);
        let key = b.key();
        let blast = bank.blasts.entry(key).or_insert_with(|| {
            let s = Synth::new(explosion(Blast::from_key(key)));
            let secs = s.secs();
            (synths.add(s), secs)
        }).clone();
        track.run = Some(Run { bodies: body_infos(&game.sim), detector: Detector::default(), impacts: vec![], heard: 0, blast, blast_gain: b.gain() });
    }
    if game.mode == Mode::Aim {
        track.run = None;
    }
    track.before = Some((game.mode, game.replay.as_ref().map(|r| (r.t, r.playing))));
}

/// After the physics step: sound the steps simulated (live) or crossed (replay) this frame; pause the voices with the
/// replay and stop them on a seek.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn play(mut commands: Commands, game: Res<Game>, mut track: ResMut<Track>, bank: Res<Bank>, settings: Res<Settings>, time: Res<Time<Real>>,
    impacts: Query<(), With<ImpactVoice>>, sinks: Query<&AudioSink, With<SceneVoice>>, voices: Query<Entity, With<SceneVoice>>) {
    let len = game.sim.frames.len();
    let now = time.elapsed_secs_f64();
    let before = track.before.take();
    let replay = game.replay.as_ref().map(|r| (r.t, r.playing));
    // the replay position moved between the last frame and this step (a seek, a restart, or the first Replay / seek
    // after the live run): what rings is cut
    let moved = match (before.and_then(|b| b.1), track.last) {
        (Some((t0, _)), Some((last, _))) => (t0 - last).abs() > 1e-9,
        (Some(_), None) => true,
        _ => false,
    };
    if moved {
        for e in &voices {
            commands.entity(e).despawn();
        }
        track.started = 0;
    }
    // live: the explosion with the first recorded step, the hits as they are found; replay: what the playback crossed
    let (mut blast, mut hits) = (false, vec![]);
    if let (Some(run), Some((was, was_replay))) = (track.run.as_mut(), before) {
        if was == Mode::Live {
            blast = run.heard == 0 && len > 0;
            run.heard = len;
            hits = run.detector.scan(&game.sim.frames, &run.bodies);
            run.impacts.extend(hits.iter().copied());
        } else if let (Mode::Done, Mode::Done, Some((t0, true)), Some((t1, _))) = (was, game.mode, was_replay, replay) {
            let steps = crossed(t0, t1, len);
            blast = steps.contains(&0);
            let from = run.impacts.partition_point(|h| h.step < steps.start);
            let to = run.impacts.partition_point(|h| h.step < steps.end);
            hits = run.impacts[from..to].to_vec();
        }
    }
    let mut started = 0;
    if let Some(run) = track.run.as_ref().filter(|_| !settings.muted) {
        if blast {
            let e = spawn_voice(&mut commands, now, &run.blast, run.blast_gain, 1.0);
            commands.entity(e).insert(SceneVoice);
            started += 1;
        }
        let room = MAX_ACTIVE.saturating_sub(impacts.iter().count());
        for h in pick_voices(hits, room) {
            let sound = &bank.impacts[Material::ALL.iter().position(|m| *m == h.mat).unwrap_or(0)][impact_variant(h.body, h.step)];
            let e = spawn_voice(&mut commands, now, sound, impact_gain(h.energy), impact_speed(h.body, h.step, h.mass));
            commands.entity(e).insert((SceneVoice, ImpactVoice));
            started += 1;
        }
    }
    track.started += started;
    let hits_total = track.run.as_ref().map_or(0, |r| r.impacts.len());
    if track.mode == Some(Mode::Live) && game.mode == Mode::Done {
        info!("sound: explosion over: {hits_total} hits found in {len} steps, {} voices started", track.started);
        track.started = 0;
    }
    if let (Some((_, true)), Some((_, false))) = (track.last, replay) && game.mode == Mode::Done {
        info!("sound: replay stopped: {} voices started ({hits_total} hits recorded)", track.started);
        track.started = 0;
    }
    let end = len.saturating_sub(1) as f64 * DT as f64;
    let paused = game.mode == Mode::Done && replay.is_some_and(|(t, playing)| !playing && t < end);
    for s in &sinks {
        if paused && !s.is_paused() {
            s.pause();
        } else if !paused && s.is_paused() {
            s.play();
        }
    }
    track.last = replay;
    track.mode = Some(game.mode);
    track.frames = len;
}

/// A click for panel buttons, a rising / falling blip for placing / removing a charge.
fn ui_sounds(mut commands: Commands, game: Res<Game>, bank: Res<Bank>, settings: Res<Settings>, time: Res<Time<Real>>,
    pressed: Query<&Interaction, (Changed<Interaction>, With<Button>)>, mut charges: Local<Option<usize>>) {
    let n = game.charges.len();
    let sound = match *charges {
        Some(m) if game.mode == Mode::Aim && n > m => Some((&bank.place, 0.3)),
        Some(m) if game.mode == Mode::Aim && n < m => Some((&bank.remove, 0.3)),
        _ => pressed.iter().any(|i| *i == Interaction::Pressed).then_some((&bank.click, 0.18)),
    };
    *charges = Some(n);
    if let (Some((s, v)), false) = (sound, settings.muted) {
        spawn_voice(&mut commands, time.elapsed_secs_f64(), s, v, 1.0);
    }
}

/// O: sound on / off; - and =: volume (new sounds); a label says the setting for a moment.
fn controls(keys: Res<ButtonInput<KeyCode>>, lib: Res<libui::Library>, mut settings: ResMut<Settings>, mut global: ResMut<GlobalVolume>,
    mut sinks: Query<&mut AudioSink, With<Expire>>, time: Res<Time<Real>>) {
    if lib.open {
        return; // the keyboard goes to the search box
    }
    let mut changed = false;
    if keys.just_pressed(KeyCode::KeyO) {
        settings.muted = !settings.muted;
        for mut s in &mut sinks {
            if settings.muted { s.mute() } else { s.unmute() }
        }
        changed = true;
    }
    let step = if keys.any_just_pressed([KeyCode::Minus, KeyCode::NumpadSubtract]) {
        -1.0
    } else if keys.any_just_pressed([KeyCode::Equal, KeyCode::NumpadAdd]) {
        1.0
    } else {
        0.0
    };
    if step != 0.0 {
        settings.volume = ((settings.volume / VOLUME_STEP).round() + step).clamp(0.0, 1.0 / VOLUME_STEP) * VOLUME_STEP;
        global.volume = Volume::Linear(settings.volume);
        changed = true;
    }
    if changed {
        settings.shown_until = time.elapsed_secs_f64() + SHOW_FOR;
    }
}

fn label(settings: Res<Settings>, time: Res<Time<Real>>, mut q: Query<(&mut Text, &mut Node), With<SoundLabel>>) {
    let show = time.elapsed_secs_f64() < settings.shown_until;
    let text = if settings.muted {
        "Sound off   [O] on".to_string()
    } else {
        format!("Volume {:.0}%   [-] [=]   [O] off", settings.volume * 100.0)
    };
    for (mut t, mut n) in &mut q {
        let d = if show { Display::Flex } else { Display::None };
        if n.display != d {
            n.display = d;
        }
        if show && t.0 != text {
            t.0 = text.clone();
        }
    }
}

/// Voices that never started (no audio device) are cleared once they would have ended.
fn expire(mut commands: Commands, time: Res<Time<Real>>, q: Query<(Entity, &Expire), Without<AudioSink>>) {
    let now = time.elapsed_secs_f64();
    for (e, x) in &q {
        if now > x.0 {
            commands.entity(e).despawn();
        }
    }
}

#[cfg(test)]
mod tests {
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

    /// The data/ with monitor_c01: BOOM_DATA, else the repository's.
    fn data_dir() -> Option<std::path::PathBuf> {
        let d = std::env::var_os("BOOM_DATA").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data"));
        d.join("monitor_c01/boom/physics.json").is_file().then_some(d)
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
        let Some(data) = data_dir() else {
            println!("skipped: no data/monitor_c01 (set BOOM_DATA)");
            return;
        };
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
}
