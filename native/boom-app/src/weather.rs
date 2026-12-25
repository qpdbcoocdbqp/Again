//! The weather of the scene (`Scene::weather`), as drawn: rain, storm (heavy rain with lightning), snow, hail and sand
//! fall or blow through the room, carried by the wind; fog, sand, storm and heat haze also fill the air (distance fog
//! on the camera, and a warm light for heat). The wind's push on debris is physics (boom-core `Sim::blow`); here it
//! only tilts and carries the particles. Particles move on real time, so they keep falling in every mode.
//! Heat haze also bends the picture: a post-processing pass (heat.wgsl) on the camera while the sky is Heat.
use crate::Game;
use bevy::core_pipeline::fullscreen_material::{FullscreenMaterial, FullscreenMaterialPlugin};
use bevy::render::extract_component::ExtractComponent;
use bevy::render::render_resource::ShaderType;
use bevy::shader::ShaderRef;
use bevy::window::PrimaryWindow;
use bevy::light::NotShadowCaster;
use bevy::prelude::*;
use boom_core::sim::{Sky, Weather};

/// Most particles any sky shows; the pool is spawned once.
const POOL: usize = 3000;
/// Ambient light of the room when no lightning flashes (look.rs sets it up).
const AMBIENT: f32 = 60.0;

/// Particle `k` of the pool.
#[derive(Component)]
pub struct Drop(usize);

/// Meshes and materials of each sky's particles.
#[derive(Resource)]
struct Kinds {
    rain: (Handle<Mesh>, Handle<StandardMaterial>),
    snow: (Handle<Mesh>, Handle<StandardMaterial>),
    hail: (Handle<Mesh>, Handle<StandardMaterial>),
    sand: (Handle<Mesh>, Handle<StandardMaterial>),
}

/// How a sky's particles move: how many, how fast they fall (m/s), how much of the wind carries them, and a breeze of
/// their own when there is no wind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fall {
    pub count: usize,
    pub speed: f32,
    pub drift: f32,
    pub breeze: f32,
}

pub fn fall(sky: Sky) -> Option<Fall> {
    match sky {
        Sky::Rain => Some(Fall { count: 1600, speed: 7.0, drift: 0.5, breeze: 0.0 }),
        Sky::Storm => Some(Fall { count: POOL, speed: 9.0, drift: 0.6, breeze: 2.0 }),
        Sky::Snow => Some(Fall { count: 1400, speed: 0.9, drift: 1.0, breeze: 0.3 }),
        Sky::Hail => Some(Fall { count: 700, speed: 11.0, drift: 0.25, breeze: 0.0 }),
        Sky::Sand => Some(Fall { count: 2200, speed: 0.25, drift: 1.0, breeze: 4.0 }),
        Sky::Clear | Sky::Fog | Sky::Heat => None,
    }
}

/// The distance fog of a sky (colour, density per metre), stronger for sand in a strong wind.
pub fn fog(w: &Weather) -> Option<(Color, f32)> {
    match w.sky {
        Sky::Clear | Sky::Hail => None,
        Sky::Rain => Some((Color::srgb(0.62, 0.66, 0.72), 0.03)),
        Sky::Storm => Some((Color::srgb(0.36, 0.39, 0.45), 0.06)),
        Sky::Snow => Some((Color::srgb(0.86, 0.88, 0.92), 0.05)),
        Sky::Fog => Some((Color::srgb(0.78, 0.8, 0.82), 0.16)),
        Sky::Sand => Some((Color::srgb(0.72, 0.56, 0.36), 0.1 * (1.0 + w.wind_mps / 15.0))),
        Sky::Heat => Some((Color::srgb(1.0, 0.86, 0.66), 0.025)),
    }
}

/// How bright a lightning flash is at real time `t` s (0 most of the time): every 7–13 s a stroke of two or three
/// quick flickers.
pub fn lightning(t: f32) -> f32 {
    let (period, slot) = (10.0, (t / 10.0).floor());
    let at = 1.5 + 6.0 * hash(slot as i64 as u64, 1);
    let dt = t - slot * period - at;
    if !(0.0..0.45).contains(&dt) {
        return 0.0;
    }
    let flickers = 2 + (hash(slot as i64 as u64, 2) * 2.0) as usize;
    (0..flickers).map(|i| {
        let start = i as f32 * 0.12;
        let x = dt - start;
        if (0.0..0.09).contains(&x) { (1.0 - x / 0.09) * (1.0 - 0.25 * i as f32) } else { 0.0 }
    }).fold(0.0, f32::max)
}

/// A number in 0..1 from `k` and `salt`.
fn hash(k: u64, salt: u64) -> f32 {
    let mut x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 40) as f32 / (1u64 << 24) as f32
}

/// Where particle `k` of `f` is at time `t`, and which way it moves, in a room of half sizes `room.x`, `room.z` and
/// height `room.y`.
pub fn particle(f: &Fall, sky: Sky, wind: Vec3, k: usize, t: f32, room: Vec3) -> (Vec3, Vec3) {
    let (hx, h, hz) = (room.x, room.y, room.z);
    let r = |s: u64| hash(k as u64, s);
    let mut carry = wind * f.drift;
    if carry.length_squared() < f.breeze * f.breeze {
        let a = std::f32::consts::TAU * hash(7, 7); // the breeze's own direction, the same for every particle
        carry = Vec3::new(a.cos(), 0.0, a.sin()) * f.breeze;
    }
    let speed = f.speed * (0.85 + 0.3 * r(1));
    let vel = Vec3::new(carry.x, -speed, carry.z);
    let wrap = |v: f32, half: f32| (v + half).rem_euclid(2.0 * half) - half;
    let mut p = Vec3::new(
        wrap((r(2) * 2.0 - 1.0) * hx + carry.x * t, hx),
        0.0,
        wrap((r(3) * 2.0 - 1.0) * hz + carry.z * t, hz),
    );
    match sky {
        Sky::Hail => {
            // falls, then hops once off the floor before the next fall
            let span = h + 0.25;
            let y = h - (r(4) * span + speed * t).rem_euclid(span);
            p.y = if y >= 0.0 { y } else { let u = -y / 0.25; 0.18 * 4.0 * u * (1.0 - u) };
        }
        Sky::Sand => {
            // low, in sheets near the floor, rolling with the wind
            p.y = 0.05 + (r(4).powi(2) * 1.6 + 0.15 * (t * 2.0 + r(5) * 9.0).sin()).abs();
        }
        _ => p.y = h - (r(4) * h + speed * t).rem_euclid(h),
    }
    if sky == Sky::Snow {
        p.x += 0.15 * (t * 1.3 + r(5) * 6.3).sin();
        p.z += 0.15 * (t * 0.9 + r(6) * 6.3).cos();
    }
    (p, vel)
}

pub struct WeatherPlugin;

impl Plugin for WeatherPlugin {
    fn build(&self, app: &mut App) {
        bevy::asset::embedded_asset!(app, "heat.wgsl");
        app.add_plugins(FullscreenMaterialPlugin::<Haze>::default())
            .add_systems(Startup, setup)
            .add_systems(Update, (update, air, haze));
    }
}

/// The heat-haze pass on the camera (heat.wgsl): its time, strength and the screen's aspect.
#[derive(Component, ExtractComponent, Clone, Copy, ShaderType, Default)]
pub struct Haze {
    time: f32,
    strength: f32,
    aspect: f32,
    _pad: f32,
}

impl FullscreenMaterial for Haze {
    fn fragment_shader() -> ShaderRef {
        "embedded://boom_app/heat.wgsl".into()
    }
}

/// Largest sideways shift of the heat haze, as a share of the screen width.
pub const HAZE: f32 = 0.003;

/// The heat-haze pass is on the camera exactly while the sky is Heat; its time runs on real time.
fn haze(mut commands: Commands, game: Res<Game>, time: Res<Time<Real>>, windows: Query<&Window, With<PrimaryWindow>>,
    mut cam: Query<(Entity, Option<&mut Haze>), With<Camera3d>>) {
    let on = game.scene.weather.sky == Sky::Heat;
    let aspect = windows.single().map(|w| w.width() / w.height().max(1.0)).unwrap_or(16.0 / 9.0);
    for (e, h) in &mut cam {
        match (on, h) {
            (true, Some(mut h)) => { h.time = time.elapsed_secs() % 3600.0; h.aspect = aspect; }
            (true, None) => { commands.entity(e).insert(Haze { time: 0.0, strength: HAZE, aspect, _pad: 0.0 }); }
            (false, Some(_)) => { commands.entity(e).remove::<Haze>(); }
            (false, None) => {}
        }
    }
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let unlit = |c: Color, materials: &mut Assets<StandardMaterial>| materials.add(StandardMaterial {
        base_color: c, unlit: true, alpha_mode: AlphaMode::Blend, ..default()
    });
    let kinds = Kinds {
        rain: (meshes.add(Cuboid::new(0.004, 0.35, 0.004)), unlit(Color::srgba(0.75, 0.82, 0.95, 0.3), &mut materials)),
        snow: (meshes.add(Sphere::new(0.012).mesh().ico(1).unwrap()), unlit(Color::srgba(1.0, 1.0, 1.0, 0.9), &mut materials)),
        hail: (meshes.add(Sphere::new(0.009).mesh().ico(1).unwrap()),
            materials.add(StandardMaterial { base_color: Color::srgb(0.92, 0.95, 1.0), perceptual_roughness: 0.2, ..default() })),
        sand: (meshes.add(Cuboid::from_length(0.02)), unlit(Color::srgba(0.82, 0.66, 0.44, 0.6), &mut materials)),
    };
    for k in 0..POOL {
        commands.spawn((Drop(k), Visibility::Hidden, NotShadowCaster, Mesh3d(kinds.rain.0.clone()),
            MeshMaterial3d(kinds.rain.1.clone()), Transform::default()));
    }
    commands.insert_resource(kinds);
}

#[allow(clippy::type_complexity, reason = "a Bevy query of the particle pool")]
fn update(game: Res<Game>, time: Res<Time<Real>>, kinds: Res<Kinds>, mut shown: Local<Option<Sky>>,
    mut q: Query<(&Drop, &mut Transform, &mut Visibility, &mut Mesh3d, &mut MeshMaterial3d<StandardMaterial>)>) {
    let w = game.scene.weather;
    let f = fall(w.sky);
    let changed = *shown != Some(w.sky);
    *shown = Some(w.sky);
    let kind = match w.sky {
        Sky::Snow => &kinds.snow,
        Sky::Hail => &kinds.hail,
        Sky::Sand => &kinds.sand,
        _ => &kinds.rain,
    };
    let ([sx, sz], h) = crate::look::room_size(&game);
    let t = time.elapsed_secs();
    let wind = Vec3::from(w.wind_at(t));
    for (d, mut tr, mut vis, mut mesh, mut mat) in &mut q {
        let on = f.is_some_and(|f| d.0 < f.count);
        let want = if on { Visibility::Inherited } else { Visibility::Hidden };
        if *vis != want {
            *vis = want;
        }
        let Some(f) = f.filter(|_| on) else { continue };
        if changed {
            mesh.0 = kind.0.clone();
            mat.0 = kind.1.clone();
        }
        let (p, vel) = particle(&f, w.sky, wind, d.0, t, Vec3::new(sx * 0.5 - 0.05, h - 0.05, sz * 0.5 - 0.05));
        let rot = if matches!(w.sky, Sky::Rain | Sky::Storm) { Quat::from_rotation_arc(Vec3::NEG_Y, vel.normalize()) } else { Quat::IDENTITY };
        *tr = Transform::from_translation(p).with_rotation(rot);
    }
}

/// The air: distance fog on the camera, lightning flashes in a storm, warm light in a heat haze.
fn air(mut commands: Commands, game: Res<Game>, time: Res<Time<Real>>, cam: Query<(Entity, Option<&DistanceFog>), With<Camera3d>>,
    mut ambient: ResMut<GlobalAmbientLight>) {
    let w = game.scene.weather;
    let t = time.elapsed_secs();
    for (e, has) in &cam {
        match fog(&w) {
            Some((color, density)) => {
                let flash = if w.sky == Sky::Storm { lightning(t) } else { 0.0 };
                // brighter in a flash; only the colour: the alpha is how much fog there is and must stay 1
                let c = color.to_linear();
                let k = 1.0 + 6.0 * flash;
                let want = DistanceFog { color: LinearRgba::new(c.red * k, c.green * k, c.blue * k, 1.0).into(), falloff: FogFalloff::Exponential { density }, ..default() };
                let same = |f: &DistanceFog| f.color == want.color
                    && matches!(f.falloff, FogFalloff::Exponential { density: d } if d == density);
                if !has.is_some_and(same) {
                    commands.entity(e).insert(want);
                }
            }
            None if has.is_some() => { commands.entity(e).remove::<DistanceFog>(); }
            None => {}
        }
    }
    let flash = if w.sky == Sky::Storm { lightning(t) } else { 0.0 };
    let (color, base) = match w.sky {
        Sky::Heat => (Color::srgb(1.0, 0.86, 0.68), AMBIENT * 1.3),
        Sky::Storm => (Color::srgb(0.75, 0.8, 0.95), AMBIENT * 0.6),
        Sky::Rain | Sky::Fog => (Color::srgb(0.85, 0.89, 0.95), AMBIENT * 0.85),
        Sky::Sand => (Color::srgb(1.0, 0.85, 0.65), AMBIENT),
        _ => (Color::srgb(0.9, 0.93, 1.0), AMBIENT),
    };
    let brightness = base + 2500.0 * flash;
    if ambient.brightness != brightness || ambient.color != color {
        ambient.brightness = brightness;
        ambient.color = color;
    }
}

/// The label of the sky button.
pub fn sky_label(sky: Sky) -> &'static str {
    match sky {
        Sky::Clear => "Clear",
        Sky::Rain => "Rain",
        Sky::Snow => "Snow",
        Sky::Storm => "Storm",
        Sky::Hail => "Hail",
        Sky::Fog => "Fog",
        Sky::Sand => "Sandstorm",
        Sky::Heat => "Heat haze",
    }
}

/// The wind strengths the wind button steps through (m/s): calm, breeze, strong, gale.
pub const WINDS: [f32; 4] = [0.0, 5.0, 12.0, 20.0];

/// The next sky after `sky`, in `Sky::ALL` order.
pub fn next_sky(sky: Sky) -> Sky {
    let i = Sky::ALL.iter().position(|&s| s == sky).unwrap_or(0);
    Sky::ALL[(i + 1) % Sky::ALL.len()]
}

/// The next wind strength after `mps`.
pub fn next_wind(mps: f32) -> f32 {
    WINDS.iter().copied().find(|&v| v > mps + 0.01).unwrap_or(0.0)
}

/// The wind's strength and direction in degrees (0 = +x, 90 = +z; the panel font has no arrows).
pub fn wind_label(w: &Weather) -> String {
    if w.wind_mps <= 0.0 {
        return "Wind: calm".into();
    }
    format!("Wind: {:.0} m/s at {:.0} deg", w.wind_mps, w.wind_dir_deg.rem_euclid(360.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn particles_stay_in_the_room_and_drift_with_the_wind() {
        for sky in Sky::ALL {
            let Some(f) = fall(sky) else { continue };
            for k in (0..f.count).step_by(37) {
                for t in [0.0, 0.7, 13.3, 250.0] {
                    let (p, _) = particle(&f, sky, Vec3::new(20.0, 0.0, 0.0), k, t, Vec3::new(5.95, 3.95, 5.95));
                    assert!(p.x.abs() <= 6.2 && p.z.abs() <= 6.2 && (0.0..=3.96).contains(&p.y), "{sky:?} {k} {t}: {p}");
                }
            }
        }
        let rain = fall(Sky::Rain).unwrap();
        let (_, v) = particle(&rain, Sky::Rain, Vec3::new(10.0, 0.0, 0.0), 3, 1.0, Vec3::new(6.0, 4.0, 6.0));
        assert!(v.x > 4.0 && v.y < -5.0, "rain slants downwind: {v}");
    }

    #[test]
    fn lightning_flashes_now_and_then() {
        let samples: Vec<f32> = (0..60 * 120).map(|i| lightning(i as f32 / 120.0)).collect();
        let lit = samples.iter().filter(|&&x| x > 0.0).count();
        assert!(lit > 0 && lit < samples.len() / 20, "{lit} of {}", samples.len());
        assert!(samples.iter().all(|x| (0.0..=1.0).contains(x)));
    }

    #[test]
    fn buttons_step_through_every_sky_and_wind() {
        let mut s = Sky::Clear;
        for _ in 0..Sky::ALL.len() {
            s = next_sky(s);
        }
        assert_eq!(s, Sky::Clear);
        assert_eq!([next_wind(0.0), next_wind(5.0), next_wind(12.0), next_wind(20.0)], [5.0, 12.0, 20.0, 0.0]);
        assert_eq!(wind_label(&Weather { sky: Sky::Clear, wind_mps: 12.0, wind_dir_deg: 90.0 }), "Wind: 12 m/s at 90 deg");
        assert!(fog(&Weather { sky: Sky::Fog, ..default() }).is_some() && fog(&Weather::default()).is_none());
    }
}
