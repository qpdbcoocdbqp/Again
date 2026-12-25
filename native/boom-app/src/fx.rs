//! Explosion effects: a flash light, a fireball, sparks, smoke, a scorch mark and camera shake for every blast, plus
//! (ported from the web version's fx.js) a shockwave bubble, glowing embers and, near the floor, a ring of dust.
//!
//! Everything here is a pure function of the explosion's time (the replay time, or the time of the last recorded step
//! while the run is computed) and of the blast (its index, where it is, its yield and kind) and the run's seed, so Again,
//! seeking, pausing and replaying always show the same thing for the same recording. A pool of entities, spawned once,
//! is moved, coloured and shown or hidden each frame; nothing is spawned while the explosion plays.
//!
//! BOOM_FX=off: no effects (to compare frame times).
use crate::look::{hash, mix};
use crate::{Game, Mode, MAX_CHARGES};
use bevy::image::{ImageAddressMode, ImageSampler};
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use boom_core::sim::DT;
use std::f32::consts::TAU;

/// A charge as it went off: world position, direction into the surface, yield, kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blast {
    pub p: Vec3,
    pub dir: Vec3,
    pub yld: f32,
    pub shaped: bool,
}

const FIRE: usize = 18; // billboards per fireball (the first is the white-hot core)
const SPARKS: usize = 48;
const SMOKE: usize = 16;
const FLASH_SHADOW_S: f32 = 0.3; // the first blast's flash casts shadows this long (a point light's shadow is six renders)
// colours are picked from shared palettes (changing a material every frame re-uploads it, which costs more than the effect)
const FIRE_STEPS: usize = 32; // over a puff's life
const FIRE_VARIANTS: usize = 4;
const CORE_STEPS: usize = 16;
const SMOKE_STEPS: usize = 48; // over a puff's 7 s, denser early
const SMOKE_VARIANTS: usize = 3;
const SMOKE_LIFE: f32 = 7.0;
const SCORCH_STEPS: usize = 16;
const SCORCH_DARK: f32 = 0.8;
const WARM_FRAMES: u32 = 30;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

#[derive(Component)]
pub struct Flash(usize);

#[derive(Component)]
pub struct Fire(usize, usize);

#[derive(Component)]
pub struct Spark(usize, usize);

#[derive(Component)]
pub struct Smoke(usize, usize);

#[derive(Component)]
pub struct Scorch(usize);

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BOOM_FX").as_deref() != Ok("off"))
}

/// The explosion's time now, if one is shown.
pub fn time(game: &Game) -> Option<f32> {
    if !enabled() {
        return None;
    }
    match game.mode {
        Mode::Aim => None,
        Mode::Live => Some(game.sim.frames.len().saturating_sub(1) as f32 * DT),
        Mode::Done => Some(match &game.replay {
            Some(r) => r.t as f32,
            None => game.last_frame() as f32 * DT,
        }),
    }
}

/// A random number in [0, 1) for (seed, blast, particle, channel).
fn rnd(seed: u32, slot: usize, k: usize, ch: u32) -> f32 {
    hash(seed ^ mix(slot as u32 ^ mix(k as u32 ^ mix(ch))))
}

/// A direction within `cos_max` of `axis` (cos_max -1: any direction), from two random numbers.
fn cone(axis: Vec3, cos_max: f32, a: f32, b: f32) -> Vec3 {
    let c = 1.0 - a * (1.0 - cos_max);
    let s = (1.0 - c * c).max(0.0).sqrt();
    let (u, v) = axis.any_orthonormal_pair();
    let phi = TAU * b;
    (axis * c + u * (s * phi.cos()) + v * (s * phi.sin())).normalize_or(axis)
}

impl Blast {
    /// Length scale of the blast (m per unit of fireball): the cube root of the yield.
    fn scale(&self) -> f32 {
        self.yld.max(0.05).cbrt()
    }

    fn radius(&self) -> f32 {
        0.42 * self.scale()
    }

    /// Away from the surface the charge sits on.
    fn out(&self) -> Vec3 {
        -self.dir
    }
}

pub struct FireState {
    pub pos: Vec3,
    pub size: f32,
    pub roll: f32,
    pub look: Look,
}

/// Which palette colour a billboard shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Look {
    Core(usize),
    Fire(usize, usize), // variant, step
    Smoke(usize, usize),
}

fn step(x: f32, steps: usize) -> usize {
    ((x * steps as f32) as usize).min(steps - 1)
}

/// The white-hot core's colour at life fraction `x` (additive).
fn core_colour(x: f32) -> LinearRgba {
    LinearRgba::rgb(1.0, 0.72, 0.42) * (8.0 * (1.0 - x).powi(2))
}

/// A fireball puff's glow at life fraction `x` (additive): yellow-white while hot, cooling through orange to a dull
/// red. Variants differ in temperature (the outer puffs are cooler) and brightness.
fn fire_colour(x: f32, variant: usize) -> LinearRgba {
    let (hot, bright) = [(1.15, 1.3), (1.0, 0.8), (0.85, 1.1), (0.7, 0.6)][variant % FIRE_VARIANTS];
    let temp = ((1.0 - x).powf(1.4) * hot).min(1.0);
    let glow = 3.2 * temp.powf(2.0) * bright * (1.0 - x).sqrt();
    LinearRgba::rgb(glow, glow * (0.07 + 0.5 * temp * temp), glow * (0.01 + 0.16 * temp.powi(3)))
}

/// Smoke at `age` seconds, as what it multiplies the scene behind it by (rgb) and how much (alpha): darkens in, thins out.
fn smoke_colour(age: f32, variant: usize) -> LinearRgba {
    let v = variant as f32 / (SMOKE_VARIANTS - 1) as f32;
    let alpha = 0.34 * smooth(0.0, 0.12, age) * (-age / 1.3).exp() * (0.75 + 0.25 * v);
    let grey = 0.6 - 0.15 * v;
    LinearRgba::new(grey, grey * 0.97, grey * 0.93, alpha)
}

/// Smoke age of palette step `i` (the steps are denser early, when the smoke changes fast).
fn smoke_age(i: usize) -> f32 {
    ((i as f32 + 0.5) / SMOKE_STEPS as f32).powi(2) * SMOKE_LIFE
}

fn smoke_step(age: f32) -> usize {
    step((age / SMOKE_LIFE).max(0.0).sqrt(), SMOKE_STEPS)
}

/// Fireball billboard `k` of blast `b` at time `t` (None: not shown).
pub fn fire(b: &Blast, seed: u32, slot: usize, k: usize, t: f32) -> Option<FireState> {
    let s = b.scale();
    let r = b.radius();
    let rn = |ch| rnd(seed, slot, k, ch);
    if k == 0 {
        // the white-hot core: big, very bright, gone in a few hundredths of a second
        let life = 0.075 * s;
        if !(0.0..life).contains(&t) {
            return None;
        }
        let grow = 1.0 - (-t / 0.012).exp();
        let look = Look::Core(step(t / life, CORE_STEPS));
        return Some(FireState { pos: b.p + b.out() * r * 0.25, size: r * 2.4 * (0.55 + 0.45 * grow), roll: TAU * rn(0), look });
    }
    let delay = 0.014 * rn(1);
    let age = t - delay;
    let life = (0.2 + 0.22 * rn(2)) * s;
    if !(0.0..life).contains(&age) {
        return None;
    }
    let (axis, reach) = if b.shaped && k % 2 == 1 {
        (cone(b.dir, 0.866, rn(3), rn(4)), 1.9) // the jet, along the charge's 30 degree cone into the surface
    } else if b.shaped {
        (cone(b.out(), 0.5, rn(3), rn(4)), 0.8)
    } else if rn(5) < 0.75 {
        (cone(b.out(), 0.25, rn(3), rn(4)), 1.0)
    } else {
        (cone(Vec3::Y, -1.0, rn(3), rn(4)), 0.8)
    };
    let grow = 1.0 - (-age / (0.05 * s)).exp();
    let dist = r * (0.3 + 0.7 * rn(6)) * reach * grow;
    let pos = b.p + axis * dist + Vec3::Y * (0.9 * age * age + 0.3 * age * s);
    let size = 2.0 * r * (0.5 + 0.5 * rn(7)) * (0.35 + 0.9 * grow);
    let look = Look::Fire(step(rn(8), FIRE_VARIANTS), step(age / life, FIRE_STEPS));
    Some(FireState { pos: pos.with_y(pos.y.max(size * 0.3)), size, roll: TAU * rn(9) + age * (rn(10) - 0.5) * 3.0, look })
}

pub struct SparkState {
    pub pos: Vec3,
    pub vel: Vec3,
    pub width: f32,
    pub length: f32,
}

/// Spark `k` of blast `b` at time `t`: thrown out, slowed by drag, pulled down, bouncing off the floor.
pub fn spark(b: &Blast, seed: u32, slot: usize, k: usize, t: f32) -> Option<SparkState> {
    let count = (14.0 + 34.0 * b.yld.min(1.0)) as usize;
    if k >= count {
        return None;
    }
    let rn = |ch: u32| rnd(seed, slot, k, 100 + ch);
    let age = t - 0.004 * rn(0);
    let life = 0.3 + 0.65 * rn(1);
    if !(0.0..life).contains(&age) {
        return None;
    }
    let (axis, boost) = if b.shaped && rn(2) < 0.55 {
        (cone(b.dir, 0.866, rn(3), rn(4)), 1.5)
    } else if b.shaped {
        (cone(b.out(), 0.3, rn(3), rn(4)), 0.8)
    } else if rn(2) < 0.8 {
        (cone(b.out(), 0.0, rn(3), rn(4)), 1.0)
    } else {
        (cone(Vec3::Y, -1.0, rn(3), rn(4)), 0.7)
    };
    let v0 = axis * (5.0 + 11.0 * rn(5)) * b.yld.max(0.05).powf(0.25) * boost;
    let kd = 2.2;
    let e = (-kd * age).exp();
    let mut pos = b.p + v0 * ((1.0 - e) / kd) + GRAVITY * (age / kd - (1.0 - e) / (kd * kd));
    let mut vel = v0 * e + GRAVITY * ((1.0 - e) / kd);
    if pos.y < 0.01 {
        pos.y = 0.01 + (0.01 - pos.y) * 0.25;
        vel.y = vel.y.abs() * 0.25;
    }
    let x = age / life;
    let fade = (1.0 - x).powf(0.7);
    let length = (vel.length() * 0.028).clamp(0.015, 0.45) * fade;
    Some(SparkState { pos, vel, width: 0.016 * b.scale() * fade.sqrt(), length })
}

pub struct SmokeState {
    pub pos: Vec3,
    pub size: f32,
    pub roll: f32,
    pub look: Look,
}

/// Smoke puff `k` of blast `b` at time `t`: grows, drifts out and up, fades.
pub fn smoke(b: &Blast, seed: u32, slot: usize, k: usize, t: f32) -> Option<SmokeState> {
    let rn = |ch: u32| rnd(seed, slot, k, 200 + ch);
    let age = t - (0.03 + 0.12 * rn(0));
    if !(0.0..SMOKE_LIFE).contains(&age) {
        return None;
    }
    let s = b.scale();
    let r = b.radius();
    let axis = if b.shaped && rn(1) < 0.4 { cone(b.dir, 0.7, rn(2), rn(3)) } else { cone(b.out(), 0.3, rn(2), rn(3)) };
    let spread = r * (0.4 + 2.0 * (1.0 - (-age / 0.5).exp())) * (0.5 + 0.7 * rn(4));
    let rise = s * (0.3 + 0.6 * rn(5)) * (1.0 - (-age / 2.0).exp()) * 1.2;
    let size = 2.0 * r * (0.7 + 2.0 * (1.0 - (-age / 1.0).exp())) * (0.75 + 0.5 * rn(6));
    let variant = step(rn(7), SMOKE_VARIANTS);
    let i = smoke_step(age);
    if smoke_colour(smoke_age(i), variant).alpha < 0.004 {
        return None;
    }
    let pos = b.p + axis * spread + Vec3::Y * rise;
    Some(SmokeState { pos: pos.with_y(pos.y.max(size * 0.36)), size, roll: TAU * rn(9) + age * (rn(10) - 0.5) * 0.8, look: Look::Smoke(variant, i) })
}

/// Flash light intensity (lumens) and colour of blast `b` at time `t`.
pub fn flash(b: &Blast, slot: usize, t: f32) -> Option<(f32, Color)> {
    if !(0.0..1.4).contains(&t) {
        return None;
    }
    let curve = (-t / 0.028).exp() + 0.2 * (-t / 0.2).exp();
    let flicker = 1.0 + 0.18 * (t * 87.0 + slot as f32 * 1.7).sin() * (-t / 0.4).exp();
    let lm = 1.6e6 * b.yld.max(0.05).powf(0.8) * curve * flicker;
    let hot = (-t / 0.05).exp();
    let colour = Color::srgb(1.0, 0.5 + 0.38 * hot, 0.2 + 0.45 * hot);
    (lm > 50.0).then_some((lm, colour))
}

/// How dark the scorch under blast `b` is at time `t` (0: none, 1: SCORCH_DARK), and its radius: only near the floor.
pub fn scorch(b: &Blast, t: f32) -> (f32, f32) {
    let near = 1.0 - smooth(0.15, 0.9, b.p.y);
    (near * smooth(0.02, 0.3, t), b.radius() * (2.2 - b.p.y))
}

/// Camera shake: a small rotation (yaw, pitch) at time `t`, for a camera at `cam`.
pub fn shake(blasts: &[Blast], cam: Vec3, t: f32) -> Vec2 {
    if !(0.0..0.8).contains(&t) {
        return Vec2::ZERO;
    }
    let amp: f32 = blasts.iter().map(|b| 0.05 * b.yld / (1.0 + (cam.distance(b.p) / 5.0).powi(2))).sum::<f32>().min(0.05);
    let decay = (-t / 0.13).exp() * smooth(0.0, 0.01, t);
    let j = Vec2::new((t * 61.0 + 1.3).sin() + 0.6 * (t * 137.0 + 0.4).sin(), (t * 53.0 + 2.1).sin() + 0.6 * (t * 121.0 + 3.3).sin());
    j * amp * decay
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A random direction, from two random numbers.
fn sphere(a: f32, b: f32) -> Vec3 {
    cone(Vec3::Y, -1.0, a, b)
}

/// Where a particle is `age` s after it left `p0` at `v0`, slowed by drag `c` (1/s) under acceleration `a`.
fn flight(p0: Vec3, v0: Vec3, a: Vec3, c: f32, age: f32) -> Vec3 {
    let e = (1.0 - (-c * age).exp()) / c;
    p0 + (v0 - a / c) * e + a / c * age
}

const EMBERS: usize = 16;
const DUST: usize = 24;
const WAVE_STEPS: usize = 16;
const DUST_STEPS: usize = 24;
const EMBER_STEPS: usize = 12;

/// The shockwave of blast `b` at time `t`: radius and brightness (0..1) of an expanding bubble, quick and faint.
pub fn wave(b: &Blast, t: f32) -> Option<(f32, f32)> {
    let (s, sq) = (b.scale(), b.scale().sqrt());
    let (life, rmax, amax) = if b.shaped { (0.04 + 0.12 * sq, 0.7 * s, 0.1) } else { (0.05 + 0.2 * sq, 1.5 * s, 0.14) };
    if !(0.0..life).contains(&t) {
        return None;
    }
    let u = t / life;
    Some((rmax * (1.0 - (-t / (life * 0.3)).exp()), amax * (1.0 - u) * (1.0 - u) / 0.14))
}

/// How many dust puffs blast `b` kicks up (none when it goes off well above the floor), at most DUST.
fn dust_count(b: &Blast) -> usize {
    let hmax = 0.25 + 0.6 * b.scale();
    if b.p.y >= hmax {
        return 0;
    }
    let f = 1.0 - b.p.y.max(0.0) / hmax;
    (if b.shaped { 8.0 } else { (12.0 + 10.0 * b.yld) * f + 4.0 }).round().clamp(1.0, DUST as f32) as usize
}

/// Dust puff `k` of blast `b` at time `t`: a ring rolling out along the floor. Position, size, roll and opacity (0..1).
pub fn dust(b: &Blast, seed: u32, slot: usize, k: usize, t: f32) -> Option<(Vec3, f32, f32, f32)> {
    let n = dust_count(b);
    if k >= n {
        return None;
    }
    let rn = |ch: u32| rnd(seed, slot, k, 400 + ch);
    let (s, hmax) = (b.scale(), 0.25 + 0.6 * b.scale());
    let f = 1.0 - b.p.y.max(0.0) / hmax;
    let (t0, life) = (0.02 + 0.06 * rn(0), 1.6 + 1.2 * rn(1));
    let age = t - t0;
    if !(0.0..life).contains(&age) {
        return None;
    }
    let ang = TAU * (k as f32 + rn(2) * 0.6) / n as f32;
    let (cx, cz) = (ang.cos(), ang.sin());
    let sp = (2.0 + 2.5 * rn(3)) * s * (0.4 + 0.6 * f);
    let p0 = Vec3::new(b.p.x + cx * 0.1 * s, 0.03 + 0.07 * rn(4), b.p.z + cz * 0.1 * s);
    let v0 = Vec3::new(cx * sp, (0.05 + 0.15 * rn(5)) * sp, cz * sp);
    let pos = flight(p0, v0, Vec3::new(0.0, 0.12, 0.0), 2.6, age);
    let (s0, s1) = (0.1 * s, (0.45 + 0.3 * rn(6)) * s);
    let size = s1 + (s0 - s1) * (-1.6 * age).exp();
    let u = age / life;
    let alpha = (0.3 + 0.3 * f) * smooth(0.0, 0.08, age) * (1.0 - u).powf(1.8) / 0.6;
    Some((pos.with_y(pos.y.max(size * 0.3)), size, TAU * rn(7) + age * (rn(8) - 0.5) * 0.8, alpha))
}

/// Ember `k` of blast `b` at time `t`: a glowing fleck thrown up that falls slowly and flickers. Position and
/// brightness (0..1); none for a shaped charge, after its life or on the floor.
pub fn ember(b: &Blast, seed: u32, slot: usize, k: usize, t: f32) -> Option<(Vec3, f32, f32)> {
    if b.shaped || k >= ((8.0 + 8.0 * b.yld).round() as usize).min(EMBERS) {
        return None;
    }
    let rn = |ch: u32| rnd(seed, slot, k, 500 + ch);
    let s = b.scale();
    let (t0, life) = (0.02 + 0.1 * rn(0), 1.2 + 1.2 * rn(1));
    let age = t - t0;
    if !(0.0..life).contains(&age) {
        return None;
    }
    let p0 = b.p + sphere(rn(2), rn(3)) * 0.05 * s;
    let v0 = Vec3::new(0.0, 1.5, 0.0) + sphere(rn(4), rn(5)) * (1.5 + 2.5 * rn(6)) * s;
    let pos = flight(p0, v0, Vec3::new(0.0, -2.5, 0.0), 1.6, age);
    if pos.y < 0.003 {
        return None;
    }
    let flicker = 0.55 + 0.45 * (age * 27.0 + TAU * rn(7)).sin();
    Some((pos, 0.014 + 0.008 * rn(8), flicker * 0.9 * (1.0 - age / life).powf(0.8)))
}

#[derive(Component)]
pub struct Wave(usize);

#[derive(Component)]
pub struct Dust(usize, usize);

#[derive(Component)]
pub struct Ember(usize, usize);

/// Materials of the shockwave, dust and embers, by brightness / opacity step.
#[derive(Resource)]
pub struct ExtraPalette {
    wave: Vec<Handle<StandardMaterial>>,
    dust: Vec<Handle<StandardMaterial>>,
    ember: Vec<Handle<StandardMaterial>>,
}

/// Spawn the shockwave, dust and ember pools (all hidden), per blast slot.
pub fn spawn_extras(commands: &mut Commands, meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>, images: &mut Assets<Image>) {
    let quad = meshes.add(Rectangle::new(1.0, 1.0));
    let ball = meshes.add(Sphere::new(1.0).mesh().uv(40, 20));
    let smoke_tex = images.add(puff_image(128, 0.8, 23));
    let glow_tex = images.add(glow_image(64));
    let mat = |tex: Option<&Handle<Image>>, add: bool, c: LinearRgba, materials: &mut Assets<StandardMaterial>| materials.add(StandardMaterial {
        base_color: Color::LinearRgba(c),
        base_color_texture: tex.cloned(),
        unlit: true,
        alpha_mode: if add { AlphaMode::Add } else { AlphaMode::Multiply },
        depth_bias: if add { 1000.0 } else { 0.0 },
        cull_mode: None,
        fog_enabled: false,
        ..default()
    });
    let level = |i: usize, n: usize| (i as f32 + 1.0) / n as f32;
    let pal = ExtraPalette {
        wave: (0..WAVE_STEPS).map(|i| mat(None, true, LinearRgba::rgb(1.0, 0.93, 0.82) * (0.14 * level(i, WAVE_STEPS)), materials)).collect(),
        // multiply: darkens the scene towards the dust's colour by its opacity
        dust: (0..DUST_STEPS).map(|i| {
            let a = 0.6 * level(i, DUST_STEPS);
            mat(Some(&smoke_tex), false, LinearRgba::new(1.0 - a * (1.0 - 0.42), 1.0 - a * (1.0 - 0.38), 1.0 - a * (1.0 - 0.33), a), materials)
        }).collect(),
        ember: (0..EMBER_STEPS).map(|i| mat(Some(&glow_tex), true, LinearRgba::rgb(3.2, 1.15, 0.25) * (6.0 * level(i, EMBER_STEPS)), materials)).collect(),
    };
    for slot in 0..MAX_CHARGES {
        commands.spawn((Wave(slot), Visibility::Hidden, NotShadowCaster, Mesh3d(ball.clone()), MeshMaterial3d(pal.wave[0].clone()), Transform::default()));
        for k in 0..DUST {
            commands.spawn((Dust(slot, k), Visibility::Hidden, NotShadowCaster, Mesh3d(quad.clone()), MeshMaterial3d(pal.dust[0].clone()), Transform::default()));
        }
        for k in 0..EMBERS {
            commands.spawn((Ember(slot, k), Visibility::Hidden, NotShadowCaster, Mesh3d(quad.clone()), MeshMaterial3d(pal.ember[0].clone()), Transform::default()));
        }
    }
    commands.insert_resource(pal);
}

/// The step of `x` in 0..1 among `n` (0 for nothing to show).
fn level_of(x: f32, n: usize) -> Option<usize> {
    let i = (x.clamp(0.0, 1.0) * n as f32).round() as usize;
    (i > 0).then(|| i.min(n) - 1)
}

/// Move, colour and show the shockwave, dust and embers of every blast at the explosion's time.
#[allow(clippy::type_complexity, reason = "Bevy queries of the three pools")]
pub fn update_extras(game: Res<Game>, cam: Query<&Transform, With<Camera3d>>, pal: Res<ExtraPalette>,
    mut waves: Query<(&Wave, &mut Transform, &mut Visibility, &mut MeshMaterial3d<StandardMaterial>), (Without<Camera3d>, Without<Dust>, Without<Ember>)>,
    mut dusts: Query<(&Dust, &mut Transform, &mut Visibility, &mut MeshMaterial3d<StandardMaterial>), (Without<Camera3d>, Without<Ember>)>,
    mut embers: Query<(&Ember, &mut Transform, &mut Visibility, &mut MeshMaterial3d<StandardMaterial>), Without<Camera3d>>,
    mut was_on: Local<bool>) {
    let t = time(&game);
    if t.is_none() && !*was_on {
        return;
    }
    *was_on = t.is_some();
    let Ok(cam) = cam.single() else { return };
    let seed = game.sim.seed();
    let blast = |slot: usize| game.blasts.get(slot).zip(t);
    for (w, mut tr, mut vis, mut mat) in &mut waves {
        let st = blast(w.0).and_then(|(b, t)| wave(b, t).map(|x| (b, x)));
        let lv = st.and_then(|(_, (_, a))| level_of(a, WAVE_STEPS));
        show_as(&mut vis, &mut mat, lv.map(|i| &pal.wave[i]));
        if let (Some((b, (r, _))), Some(_)) = (st, lv) {
            *tr = Transform::from_translation(b.p).with_scale(Vec3::splat(r.max(1e-3)));
        }
    }
    for (d, mut tr, mut vis, mut mat) in &mut dusts {
        let st = blast(d.0).and_then(|(b, t)| dust(b, seed, d.0, d.1, t));
        let lv = st.and_then(|(_, _, _, a)| level_of(a, DUST_STEPS));
        show_as(&mut vis, &mut mat, lv.map(|i| &pal.dust[i]));
        if let (Some((p, size, roll, _)), Some(_)) = (st, lv) {
            *tr = Transform::from_translation(p).with_rotation(cam.rotation * Quat::from_rotation_z(roll)).with_scale(Vec3::splat(size));
        }
    }
    for (e, mut tr, mut vis, mut mat) in &mut embers {
        let st = blast(e.0).and_then(|(b, t)| ember(b, seed, e.0, e.1, t));
        let lv = st.and_then(|(_, _, a)| level_of(a, EMBER_STEPS));
        show_as(&mut vis, &mut mat, lv.map(|i| &pal.ember[i]));
        if let (Some((p, size, _)), Some(_)) = (st, lv) {
            *tr = Transform::from_translation(p).with_rotation(cam.rotation).with_scale(Vec3::splat(size * 2.5));
        }
    }
}

// ---------- entities ----------

/// A soft round puff (grey tones, alpha), `n` px; `billow`: how much noise breaks its edge.
fn puff_image(n: u32, billow: f32, seed: u32) -> Image {
    let mut px = Vec::with_capacity((n * n) as usize);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * 2.0;
            let noise = crate::look::fbm(u, v, 5, 4, seed);
            let body = smooth(1.0, 0.15, d + (noise - 0.5) * billow) * smooth(1.0, 0.75, d); // nothing at the quad's edge
            let a = body * (0.3 + 0.7 * noise);
            let tone = 0.55 + 0.45 * smooth(0.25, 0.75, crate::look::fbm(u, v, 9, 4, seed + 5));
            px.push([tone, tone, tone, a]);
        }
    }
    clamped(crate::look::mipmapped(n, px, false, false))
}

/// A gaussian glow (white, alpha), `n` px.
fn glow_image(n: u32) -> Image {
    let mut px = Vec::with_capacity((n * n) as usize);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = ((x as f32 + 0.5) / n as f32 * 2.0 - 1.0, (y as f32 + 0.5) / n as f32 * 2.0 - 1.0);
            let d2 = u * u + v * v;
            let a = (-d2 * 5.0).exp() * (1.0 - smooth(0.8, 1.0, d2.sqrt()));
            px.push([1.0, 1.0, 1.0, a]);
        }
    }
    clamped(crate::look::mipmapped(n, px, false, false))
}

fn clamped(mut img: Image) -> Image {
    if let ImageSampler::Descriptor(s) = &mut img.sampler {
        s.set_address_mode(ImageAddressMode::ClampToEdge);
    }
    img
}

/// The shared materials the effects pick their colours from.
#[derive(Resource)]
pub struct Palette {
    core: Vec<Handle<StandardMaterial>>,
    fire: Vec<Handle<StandardMaterial>>, // variant-major
    smoke: Vec<Handle<StandardMaterial>>,
    scorch: Vec<Handle<StandardMaterial>>,
}

impl Palette {
    fn get(&self, look: Look) -> &Handle<StandardMaterial> {
        match look {
            Look::Core(i) => &self.core[i],
            Look::Fire(v, i) => &self.fire[v * FIRE_STEPS + i],
            Look::Smoke(v, i) => &self.smoke[v * SMOKE_STEPS + i],
        }
    }
}

/// Spawn the palettes and the pool: per blast slot a flash light, the fireball, sparks, smoke and a scorch mark, all hidden.
pub fn spawn(commands: &mut Commands, meshes: &mut Assets<Mesh>, materials: &mut Assets<StandardMaterial>, images: &mut Assets<Image>) {
    let quad = meshes.add(Rectangle::new(1.0, 1.0));
    let fire_tex = images.add(puff_image(128, 0.55, 3));
    let smoke_tex = images.add(puff_image(128, 0.8, 17));
    let glow_tex = images.add(glow_image(64));
    let floor_quad = meshes.add(Plane3d::default().mesh().size(1.0, 1.0));
    // Order-independent blending: smoke and scorch multiply the scene, fire, its core and sparks add to it, and the
    // depth bias (which Bevy adds to the sort distance) draws every multiply before every add, so the picture is
    // scene * smoke + fire whatever order Bevy sorts each group in (its retained transparent queue sorts moving
    // billboards by where they were when queued, so the order within a group depends on what was shown before).
    let unlit = |tex: &Handle<Image>, add: bool, c: LinearRgba, materials: &mut Assets<StandardMaterial>| materials.add(StandardMaterial {
        base_color: Color::LinearRgba(c),
        base_color_texture: Some(tex.clone()),
        unlit: true,
        alpha_mode: if add { AlphaMode::Add } else { AlphaMode::Multiply },
        depth_bias: if add { 1000.0 } else { 0.0 },
        fog_enabled: false,
        ..default()
    });
    let pal = Palette {
        core: (0..CORE_STEPS).map(|i| unlit(&glow_tex, true, core_colour((i as f32 + 0.5) / CORE_STEPS as f32), materials)).collect(),
        fire: (0..FIRE_VARIANTS * FIRE_STEPS).map(|j| {
            let x = ((j % FIRE_STEPS) as f32 + 0.5) / FIRE_STEPS as f32;
            unlit(&fire_tex, true, fire_colour(x, j / FIRE_STEPS), materials)
        }).collect(),
        smoke: (0..SMOKE_VARIANTS * SMOKE_STEPS).map(|j| unlit(&smoke_tex, false, smoke_colour(smoke_age(j % SMOKE_STEPS), j / SMOKE_STEPS), materials)).collect(),
        scorch: (0..SCORCH_STEPS).map(|i| {
            unlit(&smoke_tex, false, LinearRgba::new(0.1, 0.09, 0.08, SCORCH_DARK * (i as f32 + 1.0) / SCORCH_STEPS as f32), materials)
        }).collect(),
    };
    let spark_mat = unlit(&glow_tex, true, LinearRgba::rgb(1.0, 0.5, 0.16) * 26.0, materials);
    for slot in 0..MAX_CHARGES {
        commands.spawn((Flash(slot), Visibility::Hidden, Transform::default(), PointLight { intensity: 0.0, range: 12.0, radius: 0.15, ..default() }));
        for k in 0..FIRE {
            let first = pal.get(if k == 0 { Look::Core(0) } else { Look::Fire(0, 0) }).clone();
            commands.spawn((Fire(slot, k), Visibility::Hidden, NotShadowCaster, Mesh3d(quad.clone()), MeshMaterial3d(first), Transform::default()));
        }
        for k in 0..SPARKS {
            commands.spawn((Spark(slot, k), Visibility::Hidden, NotShadowCaster, Mesh3d(quad.clone()), MeshMaterial3d(spark_mat.clone()), Transform::default()));
        }
        for k in 0..SMOKE {
            commands.spawn((Smoke(slot, k), Visibility::Hidden, NotShadowCaster, Mesh3d(quad.clone()), MeshMaterial3d(pal.smoke[0].clone()), Transform::default()));
        }
        commands.spawn((Scorch(slot), Visibility::Hidden, NotShadowCaster, Mesh3d(floor_quad.clone()), MeshMaterial3d(pal.scorch[0].clone()), Transform::default()));
    }
    commands.insert_resource(pal);
}

fn show(v: &mut Mut<Visibility>, on: bool) {
    v.set_if_neq(if on { Visibility::Inherited } else { Visibility::Hidden });
}

/// Point `m` at palette material `h` (only a real change counts as one).
fn set_material(m: &mut Mut<MeshMaterial3d<StandardMaterial>>, h: &Handle<StandardMaterial>) {
    if m.0 != *h {
        m.0 = h.clone();
    }
}

/// Show a billboard with palette material `h`, or hide it (None).
fn show_as(vis: &mut Mut<Visibility>, m: &mut Mut<MeshMaterial3d<StandardMaterial>>, h: Option<&Handle<StandardMaterial>>) {
    match h {
        Some(h) => { set_material(m, h); show(vis, true) }
        None => show(vis, false),
    }
}

/// Camera shake, after the orbit camera has been placed.
pub fn shake_camera(game: Res<Game>, mut cam: Query<&mut Transform, With<Camera3d>>) {
    let Some(t) = time(&game) else { return };
    for mut tr in &mut cam {
        let j = shake(&game.blasts, tr.translation, t);
        if j != Vec2::ZERO {
            tr.rotate_local(Quat::from_euler(EulerRot::YXZ, j.x, j.y, j.x * 0.3));
        }
    }
}

type FxQuery<'w, 's, C, F> = Query<'w, 's, (&'static C, &'static mut Transform, &'static mut Visibility, &'static mut MeshMaterial3d<StandardMaterial>), F>;

/// Move, colour, show and hide the effect entities for the explosion time now.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
#[allow(clippy::type_complexity, reason = "the queries must be disjoint, which takes the Without filters")]
pub fn update(game: Res<Game>, cam: Query<&Transform, With<Camera3d>>, pal: Res<Palette>,
    mut flashes: Query<(&Flash, &mut Transform, &mut Visibility, &mut PointLight), (Without<Camera3d>, Without<Fire>, Without<Spark>, Without<Smoke>, Without<Scorch>)>,
    mut fires: FxQuery<Fire, Without<Camera3d>>,
    mut sparks: Query<(&Spark, &mut Transform, &mut Visibility), (Without<Camera3d>, Without<Fire>, Without<Smoke>, Without<Scorch>)>,
    mut smokes: FxQuery<Smoke, (Without<Camera3d>, Without<Fire>, Without<Scorch>)>,
    mut scorches: FxQuery<Scorch, (Without<Camera3d>, Without<Fire>)>,
    mut was_on: Local<bool>, mut warm: Local<u32>) {
    let t = time(&game);
    let Ok(cam) = cam.single() else { return };
    if *warm < WARM_FRAMES && t.is_none() && enabled() {
        // the first frames show one of each effect, too small to see, so that their pipelines (and the flash's
        // shadow) are ready before the first blast instead of stalling it
        *warm += 1;
        let on = *warm < WARM_FRAMES;
        let tiny = Transform::from_translation(cam.translation + cam.forward() * 2.0).with_scale(Vec3::splat(1e-4));
        for (f, mut tr, mut vis, mut light) in flashes.iter_mut().filter(|f| f.0.0 == 0) {
            show(&mut vis, on && f.0 == 0);
            *tr = tiny;
            light.intensity = 1e-3;
            light.shadow_maps_enabled = true;
        }
        for (f, mut tr, mut vis, mut mat) in fires.iter_mut().filter(|f| f.0.0 == 0 && f.0.1 < 2) {
            show(&mut vis, on);
            *tr = tiny;
            set_material(&mut mat, pal.get(if f.1 == 0 { Look::Core(0) } else { Look::Fire(0, 0) }));
        }
        for (_, mut tr, mut vis) in sparks.iter_mut().filter(|s| s.0.0 == 0 && s.0.1 == 0) {
            show(&mut vis, on);
            *tr = tiny;
        }
        for (_, mut tr, mut vis, _) in smokes.iter_mut().filter(|s| s.0.0 == 0 && s.0.1 == 0) {
            show(&mut vis, on);
            *tr = tiny;
        }
        for (_, mut tr, mut vis, _) in scorches.iter_mut().filter(|s| s.0.0 == 0) {
            show(&mut vis, on);
            *tr = tiny;
        }
        return;
    }
    if t.is_none() && !*was_on {
        return;
    }
    *was_on = t.is_some();
    let seed = game.sim.seed();
    let blast = |slot: usize| game.blasts.get(slot).zip(t);
    let face = cam.rotation; // billboards face the camera
    for (f, mut tr, mut vis, mut light) in &mut flashes {
        let on = blast(f.0).and_then(|(b, t)| flash(b, f.0, t).map(|l| (b, t, l)));
        show(&mut vis, on.is_some());
        if let Some((b, t, (lm, colour))) = on {
            tr.translation = b.p + b.out() * 0.12;
            light.intensity = lm;
            light.color = colour;
            light.range = 10.0 * b.scale();
            light.shadow_maps_enabled = f.0 == 0 && t < FLASH_SHADOW_S;
        }
    }
    for (f, mut tr, mut vis, mut mat) in &mut fires {
        let st = blast(f.0).and_then(|(b, t)| fire(b, seed, f.0, f.1, t));
        show_as(&mut vis, &mut mat, st.as_ref().map(|st| pal.get(st.look)));
        if let Some(st) = st {
            *tr = Transform::from_translation(st.pos).with_rotation(face * Quat::from_rotation_z(st.roll)).with_scale(Vec3::splat(st.size));
        }
    }
    for (s, mut tr, mut vis) in &mut sparks {
        let st = blast(s.0).and_then(|(b, t)| spark(b, seed, s.0, s.1, t));
        show(&mut vis, st.is_some());
        if let Some(st) = st {
            // a streak along the velocity, turned about it to face the camera, trailing behind the spark
            let x = st.vel.normalize_or(Vec3::Y);
            let to_cam = (cam.translation - st.pos).normalize_or(Vec3::Z);
            let z = (to_cam - x * x.dot(to_cam)).normalize_or(x.any_orthonormal_vector());
            let rot = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z));
            *tr = Transform::from_translation(st.pos - x * st.length * 0.4).with_rotation(rot).with_scale(Vec3::new(st.length.max(st.width * 2.0), st.width, 1.0));
        }
    }
    for (s, mut tr, mut vis, mut mat) in &mut smokes {
        let st = blast(s.0).and_then(|(b, t)| smoke(b, seed, s.0, s.1, t).map(|st| (st, t)));
        show_as(&mut vis, &mut mat, st.as_ref().map(|(st, _)| pal.get(st.look)));
        if let Some((st, t)) = st {
            // the weather's wind carries the smoke off (the mean wind; the puffs slow it at first, as they spread)
            let w = &game.sim.weather;
            let a = w.wind_dir_deg.to_radians();
            let drift = Vec3::new(a.cos(), 0.0, a.sin()) * w.wind_mps * 0.6 * t * t / (t + 0.8);
            *tr = Transform::from_translation(st.pos + drift).with_rotation(face * Quat::from_rotation_z(st.roll)).with_scale(Vec3::splat(st.size));
        }
    }
    for (s, mut tr, mut vis, mut mat) in &mut scorches {
        let st = blast(s.0).map(|(b, t)| (b, scorch(b, t))).filter(|(_, (a, _))| *a > 0.5 / SCORCH_STEPS as f32);
        show_as(&mut vis, &mut mat, st.map(|(_, (a, _))| &pal.scorch[step(a, SCORCH_STEPS)]));
        if let Some((b, (_, r))) = st {
            *tr = Transform::from_xyz(b.p.x, 0.002, b.p.z).with_rotation(Quat::from_rotation_y(TAU * rnd(seed, s.0, 0, 300))).with_scale(Vec3::new(2.0 * r, 1.0, 2.0 * r));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blast(shaped: bool) -> Blast {
        Blast { p: Vec3::new(0.5, 0.3, -0.2), dir: Vec3::new(0.0, 0.0, -1.0), yld: 1.0, shaped }
    }

    #[test]
    fn same_time_same_picture() {
        // the effects depend on the time only: two evaluations (a seek back, a replay) agree bit for bit
        for b in [blast(false), blast(true)] {
            for t in [0.0, 0.013, 0.05, 0.4, 1.7] {
                for k in 0..FIRE {
                    let (a, c) = (fire(&b, 42, 1, k, t), fire(&b, 42, 1, k, t));
                    assert_eq!(a.map(|s| (s.pos, s.size, s.look)), c.map(|s| (s.pos, s.size, s.look)));
                }
                for k in 0..SPARKS {
                    assert_eq!(spark(&b, 42, 1, k, t).map(|s| s.pos), spark(&b, 42, 1, k, t).map(|s| s.pos));
                }
            }
        }
    }

    #[test]
    fn effects_end() {
        let b = blast(false);
        assert!(flash(&b, 0, 0.0).is_some());
        assert!(flash(&b, 0, 2.0).is_none());
        assert!((0..FIRE).all(|k| fire(&b, 7, 0, k, 1.5).is_none()));
        assert!((0..SPARKS).all(|k| spark(&b, 7, 0, k, 2.0).is_none()));
        assert!((0..SMOKE).all(|k| smoke(&b, 7, 0, k, 8.0).is_none()));
        assert!((0..SMOKE).any(|k| smoke(&b, 7, 0, k, 0.5).is_some()));
        assert_eq!(shake(&[b], Vec3::new(0.0, 2.0, 6.0), 1.0), Vec2::ZERO);
        assert!(fire(&b, 7, 0, 0, -0.01).is_none(), "nothing before the detonation");
    }

    #[test]
    fn shockwave_dust_and_embers_come_and_go() {
        let b = blast(false);
        let (r1, a1) = wave(&b, 0.02).unwrap();
        let (r2, a2) = wave(&b, 0.1).unwrap();
        assert!(r2 > r1 && a2 < a1 && wave(&b, 1.0).is_none(), "the bubble grows and fades");
        // near the floor a ring of dust rolls out; high above it there is none
        let low = Blast { p: Vec3::new(0.0, 0.05, 0.0), ..b };
        let n = (0..DUST).filter(|&k| dust(&low, 3, 0, k, 0.5).is_some()).count();
        assert!(n >= 8, "{n} dust puffs");
        let far = (0..DUST).filter_map(|k| dust(&low, 3, 0, k, 0.8)).map(|d| d.0.with_y(0.0).length()).fold(0.0, f32::max);
        assert!(far > 0.3, "the ring rolls out: {far}");
        assert!((0..DUST).all(|k| dust(&Blast { p: Vec3::new(0.0, 3.0, 0.0), ..b }, 3, 0, k, 0.5).is_none()));
        assert!((0..EMBERS).any(|k| ember(&b, 3, 0, k, 0.4).is_some()));
        assert!((0..EMBERS).all(|k| ember(&b, 3, 0, k, 5.0).is_none() && ember(&blast(true), 3, 0, k, 0.4).is_none()));
    }

    #[test]
    fn shaped_jet_goes_into_the_surface() {
        // a shaped charge's odd fireball puffs and most of its sparks go along its direction
        let b = blast(true);
        let along = (0..SPARKS).filter_map(|k| spark(&b, 3, 0, k, 0.05)).filter(|s| (s.pos - b.p).dot(b.dir) > 0.0).count();
        assert!(along * 2 > SPARKS / 2, "{along} sparks along the jet");
        let jet = (1..FIRE).step_by(2).filter_map(|k| fire(&b, 3, 0, k, 0.08)).all(|s| (s.pos - b.p).dot(b.dir) > -0.05);
        assert!(jet);
    }

    #[test]
    fn sparks_stay_above_the_floor() {
        let b = Blast { p: Vec3::new(0.0, 0.05, 0.0), dir: -Vec3::Y, yld: 2.0, shaped: false };
        for k in 0..SPARKS {
            for i in 0..100 {
                if let Some(s) = spark(&b, 9, 0, k, i as f32 * 0.01) {
                    assert!(s.pos.y >= 0.0, "spark {k} at {:?}", s.pos);
                }
            }
        }
    }
}
