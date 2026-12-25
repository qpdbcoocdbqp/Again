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

mod synth;
pub use synth::*;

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
mod tests;
