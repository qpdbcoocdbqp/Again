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

/// TPT state-variable filter (Simper): stays stable while its cutoff moves.
struct Svf {
    ic1: f32,
    ic2: f32,
}

impl Svf {
    fn new() -> Svf {
        Svf { ic1: 0.0, ic2: 0.0 }
    }

    /// (low, band, high) of `x` at cutoff `fc` with resonance `q`.
    fn run(&mut self, x: f32, fc: f32, q: f32) -> (f32, f32, f32) {
        let g = (PI * fc.clamp(10.0, RATE as f32 * 0.45) / RATE as f32).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let (a2, v3) = (g * a1, x - self.ic2);
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + g * a2 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, v1, x - k * v1 - v2)
    }
}

/// Smooth random wobble in -1..1: cosine-interpolated values every `step` seconds (turbulence of a fireball).
struct Wobble {
    step: usize,
    a: f32,
    b: f32,
}

impl Wobble {
    fn new(step: f32, rng: &mut Rng) -> Wobble {
        Wobble { step: samples(step).max(1), a: rng.noise(), b: rng.noise() }
    }

    fn at(&mut self, i: usize, rng: &mut Rng) -> f32 {
        if i.is_multiple_of(self.step) && i > 0 {
            (self.a, self.b) = (self.b, rng.noise());
        }
        let f = (i % self.step) as f32 / self.step as f32;
        self.a + (self.b - self.a) * 0.5 * (1.0 - (PI * f).cos())
    }
}

fn peak(buf: &[f32]) -> f32 {
    buf.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

/// Scale to a peak of 1 (silence stays silence).
fn unit_peak(mut buf: Vec<f32>) -> Vec<f32> {
    let m = peak(&buf);
    if m > 0.0 {
        buf.iter_mut().for_each(|x| *x /= m);
    }
    buf
}

/// out += gain * layer
fn mix(out: &mut [f32], layer: &[f32], gain: f32) {
    out.iter_mut().zip(layer).for_each(|(o, l)| *o += gain * l);
}

/// Soft saturation of a unit-peak buffer: denser, punchier, still within -1..1.
fn saturate(buf: &mut [f32], drive: f32) {
    let m = peak(buf).max(1e-9);
    let norm = drive.tanh();
    buf.iter_mut().for_each(|x| *x = (drive * *x / m).tanh() / norm);
}

/// The room, about 12 x 12 x 4 m: early reflections off floor, ceiling and walls (lowpassed at `lp` Hz), then an
/// 8-line feedback delay network (Householder mixing, highs damped in the loop) with the given RT60, `late` of it.
/// Adds `wet` of it all to `buf`.
#[allow(clippy::needless_range_loop, reason = "eight delay lines advanced in lock step")]
fn room(buf: &mut [f32], wet: f32, rt60: f32, lp: f32, late_gain: f32) {
    const TAPS: [(f32, f32); 8] = [(0.0031, 0.62), (0.0079, 0.48), (0.0117, 0.42), (0.0173, 0.36), (0.0239, 0.30), (0.0298, 0.26),
        (0.0361, 0.22), (0.0437, 0.18)];
    const LINES: [usize; 8] = [1297, 1571, 1823, 2089, 2381, 2621, 2903, 3167];
    let n = buf.len();
    let mut early = vec![0.0f32; n];
    for (d, g) in TAPS {
        let k = samples(d);
        let mut wall = Lp::new(lp); // walls absorb some highs
        for i in k..n {
            early[i] += g * wall.run(buf[i - k]);
        }
    }
    let gains = LINES.map(|l| 10f32.powf(-3.0 * l as f32 / (RATE as f32 * rt60)));
    let a = 1.0 - (-TAU * lp * (5.0 / 6.0) / RATE as f32).exp();
    let mut lines: Vec<Vec<f32>> = LINES.iter().map(|&l| vec![0.0; l]).collect();
    let (mut pos, mut damp) = ([0usize; 8], [0.0f32; 8]);
    for i in 0..n {
        let mut y = [0.0f32; 8];
        for j in 0..8 {
            y[j] = lines[j][pos[j]];
        }
        let sum = y.iter().sum::<f32>() * 0.25; // Householder: y - (2 / N) sum
        let input = 0.3 * buf[i] + 0.7 * early[i];
        let mut late = 0.0;
        for j in 0..8 {
            late += if j % 2 == 0 { y[j] } else { -y[j] };
            let fb = (y[j] - sum) * gains[j];
            damp[j] += a * (fb - damp[j]);
            lines[j][pos[j]] = if j % 2 == 0 { input } else { -input } * 0.5 + damp[j];
            pos[j] = (pos[j] + 1) % LINES[j];
        }
        buf[i] += wet * (early[i] + late_gain * late);
    }
}

/// Remove DC, fade the last `fade` seconds to exact silence, scale the peak to `peak`.
fn finish(buf: &mut [f32], peak_to: f32, fade: f32) {
    let mut dc = Lp::new(20.0);
    for x in buf.iter_mut() {
        *x -= dc.run(*x);
    }
    let n = buf.len();
    let k = ((fade * RATE as f32) as usize).clamp(1, n.max(1));
    for i in 0..k.min(n) {
        buf[n - k + i] *= 0.5 * (1.0 + (PI * (i + 1) as f32 / k as f32).cos());
    }
    let m = peak(buf);
    if m > 0.0 {
        let s = peak_to / m;
        buf.iter_mut().for_each(|x| *x *= s);
    }
}

fn samples(dur: f32) -> usize {
    (dur * RATE as f32) as usize
}

/// A Friedlander pulse: the pressure of a blast wave passing, an instant rise to 1, a fall through zero at `t_pos`
/// and a shallow negative phase (the N-wave heard up close).
fn friedlander(t: f32, t_pos: f32) -> f32 {
    if t < 0.0 { 0.0 } else { (1.0 - t / t_pos) * (-1.8 * t / t_pos).exp() }
}

/// Parallel ("New York") compression: adds `amount` of a hard-compressed copy (ratio 4 above -20 dB, 2 ms attack,
/// 100 ms release, scaled back to the input's peak), which raises the quieter parts of the body: density.
fn parallel_compress(buf: &mut [f32], amount: f32) {
    let m = peak(buf).max(1e-9);
    let thr = 0.1 * m;
    let (att, rel) = (1.0 - (-1.0 / (0.002 * RATE as f32)).exp(), 1.0 - (-1.0 / (0.1 * RATE as f32)).exp());
    let mut lev = 0.0f32;
    let squashed: Vec<f32> = buf
        .iter()
        .map(|&x| {
            let a = x.abs();
            lev += if a > lev { att } else { rel } * (a - lev);
            x * if lev > thr { (thr / lev).powf(0.75) } else { 1.0 }
        })
        .collect();
    let squashed = unit_peak(squashed);
    mix(buf, &squashed, amount * m);
}

/// Presence: a broad lift around 3.5 kHz.
fn presence(buf: &mut [f32]) {
    let mut f = Svf::new();
    for x in buf.iter_mut() {
        let (_, band, _) = f.run(*x, 3500.0, 0.8);
        *x += 0.3 * band;
    }
}

/// The explosion, layered the way recorded blasts are (Farnell, Designing Sound, practical 31: shock wave, fireball,
/// blast noise; game-audio layering: transient, body, low end, debris, room), heard close by in a room:
/// - a shock, the N-wave heard up close (Friedlander pulse: instant rise, positive phase a fraction of a millisecond);
/// - a crack, broadband noise highpassed near 1.5 kHz, rising in 0.1 ms and gone in some 30 ms: the snap that tells a
///   charge from a thump; it and the shock go on top of the body so the onset stays the loudest moment;
/// - a sub thump, the pressure wave as a kick: a few cycles dropping from about 160 to 50 Hz with noise in them;
/// - a low-mid body (80 - 400 Hz noise), full within 10 ms and held for 100 - 240 ms: the boom that hits the chest;
/// - a roar, noise whose lowpass opens near 10 kHz and sweeps down as it holds and dies (turbulent, never a clean
///   envelope), debris grains, and a darker fireball rumble that carries the tail;
/// - the low band saturated hard on its own, so its weight is heard as 150 - 500 Hz harmonics on small speakers; the
///   bright band saturated gently; parallel compression on the sum for density; a 2 - 5 kHz presence lift; then a
///   bright, short room.
///
/// Scales go with the cube root of the yield (blast scaling): bigger has more and longer body and is darker and lower
/// in the tail, while every size keeps the crack; shaped charges are sharpest (shorter shock, brighter crack and roar,
/// less body). Tuned against CC0 recordings (firecrackers indoors and out, 4 kg TNT, dynamite): peak within a
/// millisecond of the onset, the level 50 - 250 ms in within 10 dB of it, -40 dB after 0.5 - 1.3 s indoors.
pub fn explosion(b: Blast) -> Vec<f32> {
    let c = b.rel().cbrt(); // 0.46 (0.05) .. 2.5 (8 full charges)
    let s = b.shaped.clamp(0.0, 1.0);
    let mut rng = Rng::new(hash((b.yld * 1000.0) as u64, (s * 100.0) as u64));
    let dur = (1.5 + 0.7 * c).min(4.0);
    let n = samples(dur);
    // 1. shock: positive phase 0.3 - 0.6 ms
    let t_pos = 0.0004 * c.sqrt() * (1.0 - 0.4 * s);
    let shock: Vec<f32> = (0..samples(12.0 * t_pos).min(n)).map(|i| friedlander(i as f32 / RATE as f32, t_pos)).collect();
    // 2. crack: a 0.6 ms spike, then a 7 - 19 ms tail
    let crack_tau = (0.004 + 0.006 * c) * (1.0 - 0.3 * s);
    let crack_hp = 1500.0 * (1.0 + 0.5 * s) / c.powf(0.2);
    let (mut hp1, mut hp2) = (Svf::new(), Svf::new());
    let crack: Vec<f32> = (0..samples(8.0 * crack_tau).min(n))
        .map(|i| {
            let t = i as f32 / RATE as f32;
            let (_, _, h) = hp1.run(rng.noise(), crack_hp, 0.7);
            let (_, _, h) = hp2.run(h, crack_hp, 0.7);
            h * (1.0 - (-t / 0.0001).exp()) * (0.6 * (-t / 0.0006).exp() + 0.4 * (-t / crack_tau).exp())
        })
        .collect();
    // 3. sub thump (a few cycles dropping from about 160 to 50 Hz, with noise in them, 50 - 110 ms decay) and
    // 4. low-mid body (80 - 400 Hz noise, full within 10 ms, held for 100 - 240 ms, less when shaped)
    let thump_tau = (0.03 + 0.03 * c) * (1.0 - 0.3 * s);
    let body_hold = (0.06 + 0.07 * c).min(0.25) * (1.0 - 0.4 * s);
    let body_tau = (0.06 + 0.08 * c) * (1.0 - 0.3 * s);
    let (f_top, f_bot) = (160.0 / c.powf(0.2), 50.0 / c.powf(0.2));
    let (mut sub_bp, mut b1, mut b2, mut b_hp) = (Svf::new(), Svf::new(), Svf::new(), Svf::new());
    let mut wob_body = Wobble::new(0.02, &mut rng);
    let (mut thump, mut body) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut ph = 0.0f32;
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let f = f_bot + (f_top - f_bot) * (-t / 0.025).exp();
        ph += TAU * f / RATE as f32;
        let (_, nb, _) = sub_bp.run(rng.noise(), f, 1.5);
        let env = (1.0 - (-t / 0.001).exp()) * (-t / thump_tau).exp();
        thump[i] = (ph.sin() + 1.5 * nb) * env;
        let (l, _, _) = b1.run(rng.noise(), 400.0 / c.powf(0.15), 0.7);
        let (l, _, _) = b2.run(l, 400.0 / c.powf(0.15), 0.7);
        let (_, _, l) = b_hp.run(l, 80.0, 0.7);
        let env = (1.0 - (-t / 0.005).exp()) * if t < body_hold { 1.0 } else { (-(t - body_hold) / body_tau).exp() };
        body[i] = l * env * (1.0 + 0.35 * wob_body.at(i, &mut rng));
    }
    // 5. roar (lowpass from about 10 kHz down to 250 - 1300 Hz in 60 - 160 ms) and 6. fireball rumble (swells in
    // over 20 - 50 ms, carries the tail)
    let hold = (0.015 + 0.06 * c * c) * (1.0 - 0.4 * s);
    let tau = (0.06 + 0.10 * c.powf(1.5)) * (1.0 - 0.35 * s);
    let f_hi = 10000.0 * (1.0 + 0.2 * s);
    let f_lo = (900.0 / c.powf(0.6)).clamp(250.0, 2000.0) * (1.0 + 0.5 * s);
    let sweep = 0.035 + 0.05 * c;
    let (mut roar_f, mut roar_hp, mut low1, mut low2, mut low_hp) = (Svf::new(), Svf::new(), Svf::new(), Svf::new(), Svf::new());
    let (mut wob, mut wob_low) = (Wobble::new(0.03, &mut rng), Wobble::new(0.05, &mut rng));
    let mut roar = vec![0.0f32; n];
    let mut low = vec![0.0f32; n];
    let low_rise = 0.03 * c.sqrt();
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let attack = 1.0 - (-t / 0.002).exp();
        let env = attack * if t < hold { 1.0 } else { (-(t - hold) / tau).exp() };
        let fc = f_lo + (f_hi - f_lo) * (-t / sweep).exp();
        let (lp, _, _) = roar_f.run(rng.noise(), fc, 0.75);
        let (_, _, lp) = roar_hp.run(lp, 140.0, 0.7);
        roar[i] = lp * (f_hi / fc).powf(0.15) * env * (1.0 + 0.5 * wob.at(i, &mut rng)).max(0.15);
        let fl = 120.0 / c.powf(0.2);
        let (l1, _, _) = low1.run(rng.noise(), fl, 0.8);
        let (l2, _, _) = low2.run(l1, fl, 0.8);
        let (_, _, l2) = low_hp.run(l2, 45.0, 0.7);
        let env_low = (1.0 - (-t / low_rise).exp()).powi(2) * (-t / (0.08 + 0.14 * c)).exp();
        low[i] = l2 * env_low * (1.0 + 0.4 * wob_low.at(i, &mut rng));
    }
    // 7. debris: short band-passed grains, dense at first, then sparse
    let mut debris = vec![0.0f32; n];
    let mut t = 0.008f32;
    loop {
        let rate = 320.0 * c * (-t / 0.45).exp() + 4.0;
        t += -(1.0 - rng.unit()).max(1e-6).ln() / rate;
        if t > 0.35 + 0.35 * c {
            break;
        }
        let (i0, len) = (samples(t), samples(0.002 + 0.010 * rng.unit()));
        let f = 1200.0 / c.powf(0.3) * 8.0f32.powf(rng.unit());
        let amp = rng.unit().powi(3) * (-t / 0.25).exp();
        let mut bp = Bp::new(f, 2.0 + 4.0 * rng.unit());
        for k in 0..len.min(n.saturating_sub(i0)) {
            debris[i0 + k] += amp * bp.run(rng.noise()) * (-(k as f32) / (len as f32 * 0.3)).exp();
        }
    }
    let (shock, crack, roar, low, debris) = (unit_peak(shock), unit_peak(crack), unit_peak(roar), unit_peak(low), unit_peak(debris));
    let (thump, body) = (unit_peak(thump), unit_peak(body));
    // the low band, saturated on its own: harmonics carry its weight to small speakers
    let mut lows = vec![0.0f32; n];
    mix(&mut lows, &thump, (0.4 + 0.1 * c.min(2.5)) * (1.0 - 0.3 * s));
    mix(&mut lows, &body, (0.2 + 0.4 * c.min(2.5)) * (1.0 - 0.4 * s));
    mix(&mut lows, &low, (0.15 + 0.2 * c.min(2.5)) * (1.0 - 0.5 * s));
    saturate(&mut lows, 2.5 + 0.5 * c);
    let mut tame = Svf::new();
    lows.iter_mut().for_each(|x| *x = tame.run(*x, 1800.0, 0.7).0);
    // the bright band
    let mut out = vec![0.0f32; n];
    mix(&mut out, &roar, 0.7 + 0.1 * s);
    mix(&mut out, &debris, 0.15);
    mix(&mut out, &crack, 0.2); // some of the crack through the saturation, for grit
    saturate(&mut out, 1.4 + 0.5 * c);
    mix(&mut out, &unit_peak(lows), (0.3 + 0.45 * c.min(2.0)) * (1.0 - 0.4 * s));
    parallel_compress(&mut out, 0.8);
    presence(&mut out);
    room(&mut out, 0.4, 0.6, 11000.0, 0.25);
    // the body, room and all, limited: dense, and never above 1
    saturate(&mut out, 2.9 + 0.8 * c);
    out.iter_mut().for_each(|x| *x *= 0.8);
    // the crack and shock go on top of it (with their own room), so the onset stays sharp and the loudest
    let mut onset = vec![0.0f32; samples(0.5).min(n)];
    let grow = 0.85 + 0.12 * c; // a bigger charge has a bigger crack, over its bigger body
    mix(&mut onset, &crack, 0.9 * grow * (1.0 + 0.2 * s));
    mix(&mut onset, &shock, 1.2 * grow * (1.0 + 0.3 * s));
    presence(&mut onset);
    room(&mut onset, 0.4, 0.6, 11000.0, 0.25);
    mix(&mut out, &onset, 1.0);
    finish(&mut out, 0.95, 0.25 * dur);
    out
}

/// Adds ringing modes (frequency Hz, decay s, amplitude) struck at `t0`, by a rotating phasor per mode.
fn add_modes(out: &mut [f32], t0: f32, modes: &[(f32, f32, f32)], rng: &mut Rng) {
    let start = samples(t0);
    for &(f, decay, amp) in modes.iter().filter(|m| m.0 < RATE as f32 * 0.45) {
        let (w, r) = (TAU * f / RATE as f32, (-1.0 / (decay * RATE as f32)).exp());
        let (cw, sw) = (w.cos(), w.sin());
        let ph = rng.unit() * TAU;
        let (mut re, mut im) = (ph.cos() * amp, ph.sin() * amp);
        let len = samples(decay * 7.0);
        for o in out.iter_mut().skip(start).take(len) {
            *o += im;
            (re, im) = ((re * cw - im * sw) * r, (re * sw + im * cw) * r);
        }
    }
}

#[derive(Clone, Copy)]
enum Pass {
    Low,
    Band,
    High,
}

/// Adds a burst of filtered noise at `t0`: exponential decay `decay` s.
#[allow(clippy::too_many_arguments, reason = "the burst's whole recipe")]
fn add_burst(out: &mut [f32], t0: f32, decay: f32, band: Pass, fc: f32, q: f32, amp: f32, rng: &mut Rng) {
    let mut f = Svf::new();
    let start = samples(t0);
    let len = samples(decay * 7.0);
    for (k, o) in out.iter_mut().skip(start).take(len).enumerate() {
        let (l, b, h) = f.run(rng.noise(), fc, q);
        let x = match band { Pass::Low => l, Pass::Band => b, Pass::High => h };
        *o += amp * x * (-(k as f32) / (decay * RATE as f32)).exp() * (k as f32 / 20.0).min(1.0);
    }
}

fn log_uniform(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo * (hi / lo).powf(rng.unit())
}

/// Inharmonic modes of a struck plate or shell: `n` from `f0`, spaced by k^`spread`, higher ones decaying faster.
fn shell_modes(rng: &mut Rng, n: usize, f0: f32, stretch: f32, spread: f32, decay0: f32, damp: f32) -> Vec<(f32, f32, f32)> {
    (0..n).map(|k| {
        let f = f0 * (1.0 + stretch * (k as f32).powf(spread)) * (1.0 + 0.04 * rng.noise());
        let d = decay0 * (f0 / f).powf(damp) * (1.0 + 0.25 * rng.noise());
        let a = (0.35 + 0.65 * rng.unit()) / (1.0 + 0.1 * k as f32);
        (f, d, a)
    }).collect()
}

/// One recording of a hit on `m`; variants differ in pitch, modes and bounces. Modal synthesis struck by a noise
/// burst, as recorded hits are: metal rings with many inharmonic partials up to 10 kHz and rattles, glass cracks and
/// tinkles with short high shards, plastic clicks bright and dies fast, wood knocks, rubber and soft things thud.
pub fn impact(m: Material, variant: usize) -> Vec<f32> {
    let mut rng = Rng::new(hash(m as u64 + 1, variant as u64));
    let v = variant as f32 / (VARIANTS - 1) as f32; // 0..1
    let (dur, wet) = match m {
        Material::Metal => (1.0, 0.16),
        Material::Glass => (0.7, 0.14),
        Material::Plastic | Material::Wood => (0.45, 0.12),
        Material::Rubber | Material::Soft => (0.35, 0.1),
    };
    let mut out = vec![0.0f32; samples(dur)];
    match m {
        Material::Metal => {
            let f0 = 1100.0 * (1.0 + 0.7 * v) * (1.0 + 0.05 * rng.noise());
            // each mode with a slightly detuned twin (a shell's mode pairs), so the ring beats instead of a clean decay
            let modes: Vec<(f32, f32, f32)> = shell_modes(&mut rng, 16, f0, 0.35, 1.35, 0.13, 0.0).into_iter().filter(|m| m.0 < 11000.0)
                .flat_map(|(f, d, a)| [(f, d, 0.1 * a), (f * (1.0 + 0.002 + 0.006 * unit(hash(f.to_bits() as u64, 7))), d * 0.8, 0.06 * a)]).collect();
            add_burst(&mut out, 0.0, 0.0015, Pass::High, 2500.0, 0.7, 1.0, &mut rng);
            add_burst(&mut out, 0.0, 0.018, Pass::Band, 4500.0, 0.8, 1.2, &mut rng); // the clang
            add_modes(&mut out, 0.0, &modes, &mut rng);
            // it bounces: re-strikes closer and closer together, each quieter, exciting the modes differently
            let (mut t, mut gap, mut g) = (0.0f32, 0.05 + 0.08 * rng.unit(), 0.6f32);
            for _ in 0..2 + variant % 3 {
                t += gap;
                gap *= 0.55 + 0.2 * rng.unit();
                g *= 0.45 + 0.25 * rng.unit();
                let again: Vec<(f32, f32, f32)> = modes.iter().map(|&(f, d, a)| (f, d * 0.7, a * g * rng.unit())).collect();
                add_burst(&mut out, t, 0.0012, Pass::High, 2500.0, 0.7, g, &mut rng);
                add_burst(&mut out, t, 0.012, Pass::Band, 4500.0, 0.8, 1.2 * g, &mut rng);
                add_modes(&mut out, t, &again, &mut rng);
            }
            out = unit_peak(out);
            saturate(&mut out, 1.3);
        }
        Material::Glass => {
            add_burst(&mut out, 0.0, 0.006, Pass::High, 900.0, 0.7, 4.0, &mut rng);
            add_burst(&mut out, 0.0, 0.01, Pass::Band, 800.0, 1.0, 12.0, &mut rng); // the thunk of the hit itself
            let modes: Vec<(f32, f32, f32)> = (0..10).map(|_| {
                let f = log_uniform(&mut rng, 1600.0, 10000.0) * (1.0 + 0.15 * (v - 0.5));
                (f, 0.12 * (1600.0 / f).powf(0.6) * (0.6 + 0.8 * rng.unit()), 0.1 + 0.25 * rng.unit())
            }).collect();
            add_modes(&mut out, 0.0, &modes, &mut rng);
            // shards: tiny high pings scattered after the break
            let mut t = 0.003f32;
            for _ in 0..12 + 3 * variant {
                t += -(1.0 - rng.unit()).max(1e-6).ln() * 0.035;
                if t > dur * 0.6 {
                    break;
                }
                let g = (0.15 + 0.5 * rng.unit()) * (-t / 0.25).exp();
                let f = log_uniform(&mut rng, 3000.0, 12000.0);
                add_modes(&mut out, t, &[(f, 0.006 + 0.025 * rng.unit(), g), (f * (1.4 + 0.8 * rng.unit()), 0.008, 0.5 * g)], &mut rng);
                add_burst(&mut out, t, 0.0008, Pass::High, 4000.0, 0.7, 0.6 * g, &mut rng);
            }
        }
        Material::Plastic => {
            let f0 = 420.0 * (1.0 + 0.6 * v);
            for (t, g) in [(0.0, 1.0), (0.02 + 0.05 * rng.unit(), 0.3), (0.08 + 0.06 * rng.unit(), 0.12)] {
                add_burst(&mut out, t, 0.003, Pass::High, 6500.0, 0.7, 5.0 * g, &mut rng);
                add_burst(&mut out, t, 0.02, Pass::Band, 2200.0 + 1500.0 * rng.unit(), 1.5, 4.0 * g, &mut rng);
                let modes = shell_modes(&mut rng, 5, f0, 1.3, 1.2, 0.035, 0.6);
                add_modes(&mut out, t, &modes.iter().map(|&(f, d, a)| (f, d, 0.1 * a * g)).collect::<Vec<_>>(), &mut rng);
            }
        }
        Material::Wood => {
            let f0 = 230.0 * (1.0 + 0.8 * v);
            add_burst(&mut out, 0.0, 0.0015, Pass::Band, 2500.0, 0.9, 0.9, &mut rng);
            add_burst(&mut out, 0.0, 0.012, Pass::Low, 300.0, 0.7, 1.2, &mut rng);
            let modes: Vec<(f32, f32, f32)> = [1.0, 2.5, 4.3, 6.1, 8.4, 11.0].iter()
                .map(|r| (f0 * r * (1.0 + 0.04 * rng.noise()), 0.07 / r.powf(0.8), 0.5 / r.sqrt())).collect();
            add_modes(&mut out, 0.0, &modes, &mut rng);
        }
        Material::Rubber => {
            add_burst(&mut out, 0.0, 0.018, Pass::Low, 400.0, 0.7, 1.0, &mut rng);
            // a low mode whose pitch falls as the rubber relaxes
            let (f0, mut ph) = (120.0 * (1.0 + 0.5 * v), 0.0f32);
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                ph += TAU * f0 * (1.0 + 0.4 * (-t / 0.015).exp()) / RATE as f32;
                *o += 0.8 * ph.sin() * (-t / 0.05).exp() * (t / 0.001).min(1.0);
            }
        }
        Material::Soft => {
            add_burst(&mut out, 0.0, 0.022, Pass::Low, 700.0 * (1.0 + 0.4 * v), 0.7, 1.0, &mut rng);
            add_burst(&mut out, 0.002, 0.035, Pass::Band, 2500.0, 1.0, 0.15, &mut rng);
        }
    }
    let mut out = unit_peak(out);
    room(&mut out, wet, 0.8, 6000.0, 0.35);
    finish(&mut out, 0.9, 0.3 * dur);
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
