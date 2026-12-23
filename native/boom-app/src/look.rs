//! How the game looks: the camera's post-processing, the lights, a generated environment map and the room (a
//! concrete floor with a procedural texture, walls and a ceiling seen only from inside, so the orbit camera looks
//! through the ones between it and the objects).
//!
//! BOOM_GFX=low: MSAA instead of SMAA, no SSAO (for weak GPUs).
use crate::{Game, Orbit};
use bevy::anti_alias::smaa::{Smaa, SmaaPreset};
use bevy::asset::RenderAssetUsages;
use bevy::camera::{Exposure, Hdr};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::light::{CascadeShadowConfig, CascadeShadowConfigBuilder, EnvironmentMapLight, NotShadowCaster, ShadowFilteringMethod};
use bevy::math::Affine2;
use bevy::pbr::{ScreenSpaceAmbientOcclusion, ScreenSpaceAmbientOcclusionQualityLevel};
use bevy::post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension};
use bevy::render::view::{ColorGrading, ColorGradingGlobal, ColorGradingSection, Msaa};

pub const DEFAULT_ROOM: ([f32; 2], f32) = ([12.0, 12.0], 4.0);
const FLOOR_TILE_M: f32 = 4.0; // the floor texture covers 4 x 4 m (two concrete slabs each way)
const WALL_TILE_M: f32 = 4.0;
const KEY_LUX: f32 = 7000.0;
const FILL_LUX: f32 = 1100.0;
const ENV_INTENSITY: f32 = 420.0;
/// Clear colour: what shows past the room's edges when the camera is outside it.
pub const BACKDROP: Color = Color::srgb(0.085, 0.09, 0.105);

pub fn low_gfx() -> bool {
    std::env::var("BOOM_GFX").is_ok_and(|v| v == "low")
}

pub fn room_size(game: &Game) -> ([f32; 2], f32) {
    game.scene.room.clone().map(|r| (r.size_m, r.height_m)).unwrap_or(DEFAULT_ROOM)
}

/// The key light: the only shadow-casting light of the room.
#[derive(Component)]
pub struct KeyLight;

/// Room meshes, respawned when the room's size changes.
#[derive(Component)]
pub struct RoomPart;

/// The camera with HDR, a filmic tonemapper, bloom on real highlights only, SMAA and SSAO.
pub fn spawn_camera(commands: &mut Commands, images: &mut Assets<Image>) {
    let env = environment_light(images, ENV_INTENSITY);
    let mut cam = commands.spawn((
        Camera3d::default(),
        Hdr,
        Tonemapping::TonyMcMapface,
        Exposure { ev100: Exposure::EV100_BLENDER },
        // only what is brighter than white (fire, sparks, the flash, the ceiling panels) blooms
        Bloom {
            intensity: 0.18,
            low_frequency_boost: 0.6,
            low_frequency_boost_curvature: 0.9,
            high_pass_frequency: 1.0,
            prefilter: BloomPrefilter { threshold: 1.1, threshold_softness: 0.5 },
            composite_mode: BloomCompositeMode::Additive,
            ..default()
        },
        ColorGrading {
            global: ColorGradingGlobal { exposure: -0.1, post_saturation: 1.05, ..default() },
            shadows: ColorGradingSection { saturation: 0.95, contrast: 1.08, ..default() },
            midtones: ColorGradingSection { saturation: 1.04, contrast: 1.1, ..default() },
            highlights: ColorGradingSection { saturation: 1.0, contrast: 1.0, ..default() },
        },
        env,
        ShadowFilteringMethod::Gaussian,
        Transform::default(),
    ));
    if low_gfx() {
        cam.insert(Msaa::Sample4);
    } else {
        // SSAO needs MSAA off: SMAA does the edges instead (no ghosting on fast debris, unlike TAA). No contact
        // shadows: their noise changes every frame, which only TAA would hide (a paused replay would shimmer).
        cam.insert((
            Msaa::Off,
            Smaa { preset: SmaaPreset::High },
            ScreenSpaceAmbientOcclusion { quality_level: ScreenSpaceAmbientOcclusionQualityLevel::Medium, constant_object_thickness: 0.12 },
        ));
    }
}

/// Warm key light (shadows, soft filtering, cascades fitted to the view) and a cool fill from the other side.
pub fn spawn_lights(commands: &mut Commands, room: ([f32; 2], f32)) {
    commands.spawn((
        KeyLight,
        DirectionalLight {
            illuminance: KEY_LUX,
            color: Color::srgb(1.0, 0.95, 0.88),
            shadow_maps_enabled: true,
            ..default()
        },
        cascades(9.0, room),
        Transform::from_xyz(4.0, 9.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        DirectionalLight { illuminance: FILL_LUX, color: Color::srgb(0.74, 0.83, 1.0), shadow_maps_enabled: false, ..default() },
        Transform::from_xyz(-5.0, 4.0, -3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.insert_resource(GlobalAmbientLight { color: Color::srgb(0.9, 0.93, 1.0), brightness: 60.0, ..default() });
}

/// Three cascades: the first covers the objects the camera looks at, the last the far side of the room.
fn cascades(dist: f32, room: ([f32; 2], f32)) -> CascadeShadowConfig {
    let diag = (room.0[0] * room.0[0] + room.0[1] * room.0[1] + room.1 * room.1).sqrt();
    CascadeShadowConfigBuilder {
        num_cascades: 3,
        minimum_distance: 0.1,
        first_cascade_far_bound: dist + 1.5,
        maximum_distance: dist + diag * 0.75,
        overlap_proportion: 0.25,
    }
    .build()
}

/// Refit the cascades when the camera zooms or the room changes.
pub fn fit_shadows(game: Res<Game>, orbit: Res<Orbit>, mut q: Query<&mut CascadeShadowConfig, With<KeyLight>>, mut last: Local<(f32, ([f32; 2], f32))>) {
    let room = room_size(&game);
    let d = orbit.dist;
    if (last.0 - d).abs() < 0.08 * d && last.1 == room {
        return;
    }
    *last = (d, room);
    for mut c in &mut q {
        *c = cascades(d, room);
    }
}

/// Spawn the floor, walls, skirting and ceiling when the room's size changes (and at the start).
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
pub fn room(mut commands: Commands, game: Res<Game>, old: Query<Entity, With<RoomPart>>, mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>, mut images: ResMut<Assets<Image>>, mut built: Local<Option<([f32; 2], f32)>>,
    mut textures: Local<Option<RoomTextures>>) {
    let size = room_size(&game);
    if *built == Some(size) {
        return;
    }
    *built = Some(size);
    for e in &old {
        commands.entity(e).despawn();
    }
    let tex = textures.get_or_insert_with(|| RoomTextures::new(&mut images));
    let ([w, d], h) = size;
    let (hx, hz) = (w / 2.0, d / 2.0);
    // floor: concrete slabs, tangents for the normal map
    let floor_mesh = Plane3d::default().mesh().size(w, d).build().with_generated_tangents().expect("plane has normals and uvs");
    commands.spawn((RoomPart, Mesh3d(meshes.add(floor_mesh)),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color_texture: Some(tex.floor_color.clone()),
            metallic_roughness_texture: Some(tex.floor_rough.clone()),
            normal_map_texture: Some(tex.floor_normal.clone()),
            perceptual_roughness: 1.0,
            reflectance: 0.4,
            uv_transform: Affine2::from_scale(Vec2::new(w / FLOOR_TILE_M, d / FLOOR_TILE_M)),
            ..default()
        }))));
    // walls face inwards and are culled from behind: from outside the room the camera looks through the near ones
    let wall_mat = |len: f32, materials: &mut Assets<StandardMaterial>| materials.add(StandardMaterial {
        base_color_texture: Some(tex.wall_color.clone()),
        perceptual_roughness: 0.88,
        reflectance: 0.35,
        uv_transform: Affine2::from_scale(Vec2::new(len / WALL_TILE_M, 1.0)),
        ..default()
    });
    let skirting = materials.add(StandardMaterial { base_color: Color::srgb(0.3, 0.3, 0.31), perceptual_roughness: 0.55, ..default() });
    let skirt_h = 0.08;
    for (centre, normal, len) in [
        (Vec3::new(0.0, h / 2.0, -hz), Vec3::Z, w),
        (Vec3::new(0.0, h / 2.0, hz), -Vec3::Z, w),
        (Vec3::new(-hx, h / 2.0, 0.0), Vec3::X, d),
        (Vec3::new(hx, h / 2.0, 0.0), -Vec3::X, d),
    ] {
        // a plane's mesh lies in XZ with +Y up; turn +Y to the inward normal and its V (+Z) to point down the wall
        let rot = Quat::from_mat3(&Mat3::from_cols(Vec3::Y.cross(normal), normal, -Vec3::Y));
        let mat = wall_mat(len, &mut materials);
        commands.spawn((RoomPart, NotShadowCaster, Mesh3d(meshes.add(Plane3d::default().mesh().size(len, h))), MeshMaterial3d(mat),
            Transform::from_translation(centre).with_rotation(rot)));
        // skirting board: a thin dark strip, seen from both sides (it outlines the room from outside)
        let along = Vec3::Y.cross(normal).abs();
        let size = along * len + Vec3::Y * skirt_h + normal.abs() * 0.025;
        commands.spawn((RoomPart, NotShadowCaster, Mesh3d(meshes.add(Cuboid::from_size(size))), MeshMaterial3d(skirting.clone()),
            Transform::from_translation(Vec3::new(centre.x, skirt_h / 2.0, centre.z) + normal * 0.0125)));
    }
    // ceiling, facing down, with four light panels (they match the environment map's)
    commands.spawn((RoomPart, NotShadowCaster, Mesh3d(meshes.add(Plane3d::new(-Vec3::Y, Vec2::new(hx, hz)).mesh())),
        MeshMaterial3d(materials.add(StandardMaterial { base_color: Color::srgb(0.82, 0.82, 0.8), perceptual_roughness: 0.95, ..default() })),
        Transform::from_xyz(0.0, h, 0.0)));
    let panel = materials.add(StandardMaterial { base_color: Color::BLACK, emissive: LinearRgba::rgb(9.0, 9.3, 10.0) * 600.0, ..default() });
    let panel_mesh = meshes.add(Plane3d::new(-Vec3::Y, Vec2::new(0.6, 0.3)).mesh());
    for (x, z) in PANELS {
        commands.spawn((RoomPart, NotShadowCaster, Mesh3d(panel_mesh.clone()), MeshMaterial3d(panel.clone()),
            Transform::from_xyz(x * w / 12.0, h - 0.005, z * d / 12.0)));
    }
}

/// Light panel centres on the ceiling (m, for a 12 x 12 m room; scaled with the room).
const PANELS: [(f32, f32); 4] = [(-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (2.0, 2.0)];

pub struct RoomTextures {
    floor_color: Handle<Image>,
    floor_rough: Handle<Image>,
    floor_normal: Handle<Image>,
    wall_color: Handle<Image>,
}

impl RoomTextures {
    fn new(images: &mut Assets<Image>) -> RoomTextures {
        let t = std::time::Instant::now();
        let (c, r, n) = concrete(1024);
        let wall = plaster(256);
        let out = RoomTextures {
            floor_color: images.add(c),
            floor_rough: images.add(r),
            floor_normal: images.add(n),
            wall_color: images.add(wall),
        };
        info!("room textures generated in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        out
    }
}

// ---------- procedural textures ----------

/// Integer hash (lowbias32).
pub fn mix(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Integer hash to [0, 1).
pub fn hash(x: u32) -> f32 {
    (mix(x) >> 8) as f32 / (1u32 << 24) as f32
}

fn lattice(ix: i32, iy: i32, period: i32, seed: u32) -> f32 {
    let (x, y) = (ix.rem_euclid(period) as u32, iy.rem_euclid(period) as u32);
    hash(x.wrapping_mul(0x9e37_79b9) ^ y.wrapping_mul(0x85eb_ca6b) ^ seed.wrapping_mul(0xc2b2_ae35))
}

/// Value noise on a lattice of `period` cells over the unit square (tiles seamlessly), smooth interpolation.
fn value_noise(u: f32, v: f32, period: i32, seed: u32) -> f32 {
    let (x, y) = (u * period as f32, v * period as f32);
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - ix as f32, y - iy as f32);
    let s = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx), s(fy));
    let a = lattice(ix, iy, period, seed);
    let b = lattice(ix + 1, iy, period, seed);
    let c = lattice(ix, iy + 1, period, seed);
    let d = lattice(ix + 1, iy + 1, period, seed);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

/// Fractal noise in [0, 1], tileable over the unit square.
pub fn fbm(u: f32, v: f32, period: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut p) = (0.0, 1.0, 0.0, period);
    for o in 0..octaves {
        sum += amp * value_noise(u, v, p, seed.wrapping_add(o * 7919));
        norm += amp;
        amp *= 0.5;
        p *= 2;
    }
    sum / norm
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// A square RGBA8 image with its full mip chain (box filtered; averaged in linear light when `srgb`; normal maps
/// renormalised when `normals`), repeating, trilinear and anisotropic.
pub fn mipmapped(size: u32, base: Vec<[f32; 4]>, srgb: bool, normals: bool) -> Image {
    let mut levels = vec![base];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().expect("at least the base level");
        let h = s / 2;
        let mut next = Vec::with_capacity((h * h) as usize);
        for y in 0..h {
            for x in 0..h {
                let mut acc = [0.0f32; 4];
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = prev[((2 * y + dy) * s + 2 * x + dx) as usize];
                    for k in 0..4 {
                        acc[k] += p[k] * 0.25;
                    }
                }
                if normals {
                    let n = Vec3::new(acc[0] * 2.0 - 1.0, acc[1] * 2.0 - 1.0, acc[2] * 2.0 - 1.0).normalize_or(Vec3::Z);
                    acc = [n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, n.z * 0.5 + 0.5, 1.0];
                }
                next.push(acc);
            }
        }
        levels.push(next);
        s = h;
    }
    let mut data = Vec::new();
    for level in &levels {
        for p in level {
            for (k, c) in p.iter().enumerate() {
                let c = if srgb && k < 3 { linear_to_srgb(*c) } else { *c };
                data.push((c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
    }
    let format = if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm };
    let mut img = Image::new_uninit(Extent3d { width: size, height: size, depth_or_array_layers: 1 }, TextureDimension::D2, format,
        RenderAssetUsages::RENDER_WORLD);
    img.texture_descriptor.mip_level_count = levels.len() as u32;
    img.data = Some(data);
    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.set_address_mode(ImageAddressMode::Repeat);
    sampler.set_anisotropic_filter(16);
    img.sampler = ImageSampler::Descriptor(sampler);
    img
}

/// Concrete floor, `n` px for FLOOR_TILE_M: colour (sRGB), roughness (G) and a normal map. Two slabs each way with
/// sawn joints, cloudy stains, aggregate speckle, smoother worn patches.
fn concrete(n: u32) -> (Image, Image, Image) {
    let size = n as usize;
    let joint_px = n as f32 / 2.0; // a joint every 2 m
    // per texel: colour, roughness, height
    let texels = par_rows(size, |y| (0..size).map(|x| {
        let (u, v) = ((x as f32 + 0.5) / n as f32, (y as f32 + 0.5) / n as f32);
        let cloud = fbm(u, v, 4, 4, 11);
        let mid = fbm(u, v, 16, 4, 23);
        let fine = fbm(u, v, 128, 2, 37);
        let grain = hash((x as u32).wrapping_mul(73_856_093) ^ (y as u32).wrapping_mul(19_349_663));
        let worn = smoothstep(0.45, 0.75, fbm(u, v, 3, 3, 51));
        // distance (px) to the nearest joint line
        let dj = |p: f32| { let m = p % joint_px; m.min(joint_px - m) };
        let j = dj(x as f32 + 0.5).min(dj(y as f32 + 0.5));
        let groove = 1.0 - smoothstep(0.6, 2.2, j);
        let pit = if grain > 0.985 { 1.0 } else { 0.0 };
        let tone = 0.80 + 0.20 * cloud + 0.10 * (mid - 0.5) + 0.06 * (fine - 0.5) + 0.05 * (grain - 0.5) - 0.18 * pit;
        let tone = tone * (1.0 - 0.45 * groove) * (1.0 - 0.06 * worn);
        let base = [0.27, 0.27, 0.265];
        let r = (0.78 + 0.12 * (mid - 0.5) + 0.08 * grain - 0.24 * worn + 0.2 * groove + 0.15 * pit).clamp(0.3, 1.0);
        let colour = [base[0] * tone, base[1] * tone * 0.995, base[2] * tone * 0.985, 1.0];
        (colour, [1.0, r, 0.0, 1.0], 0.5 * mid + 0.35 * fine + 0.15 * grain - 3.0 * groove - 1.2 * pit) // roughness in G, metallic in B
    }).collect());
    let height: Vec<f32> = texels.iter().map(|t| t.2).collect();
    let strength = 0.9;
    let normal = par_rows(size, |y| (0..size).map(|x| {
        let at = |dx: i32, dy: i32| height[((y as i32 + dy).rem_euclid(n as i32) as usize) * size + (x as i32 + dx).rem_euclid(n as i32) as usize];
        let gx = (at(1, 0) - at(-1, 0)) * 0.5 * strength;
        let gy = (at(0, 1) - at(0, -1)) * 0.5 * strength;
        let nv = Vec3::new(-gx, -gy, 1.0).normalize();
        [nv.x * 0.5 + 0.5, nv.y * 0.5 + 0.5, nv.z * 0.5 + 0.5, 1.0]
    }).collect());
    let colour = texels.iter().map(|t| t.0).collect();
    let rough = texels.iter().map(|t| t.1).collect();
    (mipmapped(n, colour, true, false), mipmapped(n, rough, false, false), mipmapped(n, normal, false, true))
}

/// `rows` rows made by `row(y)` on every core, in order.
fn par_rows<T: Send>(rows: usize, row: impl Fn(usize) -> Vec<T> + Sync) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..threads).map(|i| {
            let row = &row;
            scope.spawn(move || (i * per..((i + 1) * per).min(rows)).flat_map(row).collect::<Vec<T>>())
        }).collect();
        jobs.into_iter().flat_map(|j| j.join().expect("texture rows")).collect()
    })
}

/// Painted plaster for the walls, `w` px square: WALL_TILE_M across (repeating), the wall's full height down
/// (clamped; darker towards the floor).
fn plaster(w: u32) -> Image {
    let size = w as usize;
    let mut px = vec![[0.0f32; 4]; size * size];
    for y in 0..size {
        for x in 0..size {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / w as f32);
            let n = fbm(u, v, 8, 4, 91);
            let streak = fbm(u, v, 32, 2, 97);
            let down = v; // v runs down the wall
            let grime = smoothstep(0.75, 1.0, down) * 0.18;
            let tone = (0.93 + 0.06 * (n - 0.5) + 0.03 * (streak - 0.5)) * (1.0 - grime) * (1.0 - 0.06 * down);
            px[y * size + x] = [0.56 * tone, 0.56 * tone, 0.55 * tone, 1.0];
        }
    }
    let mut img = mipmapped(w, px, true, false);
    // repeat across, clamp down the wall
    if let ImageSampler::Descriptor(s) = &mut img.sampler {
        s.address_mode_v = ImageAddressMode::ClampToEdge;
    }
    img
}

// ---------- environment ----------

fn f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = b & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7bff
    } else {
        sign | ((exp as u16) << 10) | (mant >> 13) as u16
    }
}

/// Radiance of the room around the objects, in a direction: a warm grey plaster room, a concrete floor, a lighter
/// ceiling with four bright panels (what metal and glass reflect).
fn environment(d: Vec3) -> Vec3 {
    let wall = Vec3::new(0.46, 0.46, 0.45);
    let floor = Vec3::new(0.20, 0.195, 0.185);
    let ceiling = Vec3::new(0.72, 0.72, 0.70);
    let mut c = if d.y >= 0.0 { wall.lerp(ceiling, smoothstep(0.25, 0.6, d.y)) } else { wall.lerp(floor, smoothstep(0.0, 0.25, -d.y)) };
    if d.y > 0.15 {
        // the ray hits the ceiling 3 m above the eye: is it on a panel?
        let (x, z) = (d.x / d.y * 3.0, d.z / d.y * 3.0);
        for (px, pz) in PANELS {
            let ex = smoothstep(0.65, 0.55, (x - px).abs());
            let ez = smoothstep(0.35, 0.25, (z - pz).abs());
            c += Vec3::new(9.0, 9.3, 10.0) * ex * ez;
        }
    }
    // the darker skirting band just under the horizon
    let band = smoothstep(0.0, 0.03, -d.y) * (1.0 - smoothstep(0.05, 0.09, -d.y));
    c.lerp(Vec3::splat(0.08), band * 0.5)
}

/// Direction of texel (x, y) of cubemap face `face` (+X, -X, +Y, -Y, +Z, -Z), `size` px per face, in the world
/// (Bevy samples cubemaps with z negated).
fn texel_dir(face: usize, x: u32, y: u32, size: u32) -> Vec3 {
    let u = 2.0 * (x as f32 + 0.5) / size as f32 - 1.0;
    let v = 2.0 * (y as f32 + 0.5) / size as f32 - 1.0;
    let d = match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    };
    Vec3::new(d.x, d.y, -d.z).normalize()
}

/// A cubemap (Rgba16Float, `levels` mips from `size` px per face) whose texels are `f(direction, mip)`; faces in parallel.
fn cubemap(size: u32, levels: u32, f: impl Fn(Vec3, u32) -> Vec3 + Sync) -> Image {
    let faces: Vec<Vec<u8>> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..6).map(|face| {
            let f = &f;
            scope.spawn(move || {
                let mut out = Vec::new();
                for m in 0..levels {
                    let s = (size >> m).max(1);
                    for y in 0..s {
                        for x in 0..s {
                            let c = f(texel_dir(face, x, y, s), m);
                            for k in [c.x, c.y, c.z, 1.0] {
                                out.extend_from_slice(&f16_bits(k).to_le_bytes());
                            }
                        }
                    }
                }
                out
            })
        }).collect();
        jobs.into_iter().map(|j| j.join().expect("cubemap face")).collect()
    });
    let mut img = Image::new_uninit(Extent3d { width: size, height: size, depth_or_array_layers: 6 }, TextureDimension::D2,
        TextureFormat::Rgba16Float, RenderAssetUsages::RENDER_WORLD);
    img.texture_descriptor.mip_level_count = levels;
    img.data = Some(faces.concat()); // layer major: every mip of +X, then of -X, ...
    img.texture_view_descriptor = Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::Cube), ..default() });
    let mut sampler = ImageSamplerDescriptor::linear();
    sampler.set_address_mode(ImageAddressMode::ClampToEdge);
    img.sampler = ImageSampler::Descriptor(sampler);
    img
}

/// Point `i` of `n` of the Hammersley set.
fn hammersley(i: u32, n: u32) -> (f32, f32) {
    (i as f32 / n as f32, i.reverse_bits() as f32 / 4_294_967_296.0)
}

/// The environment seen in a mirror of GGX roughness `alpha` facing `n` (the split-sum prefilter, N = V = R).
fn prefiltered(n: Vec3, alpha: f32, samples: u32) -> Vec3 {
    let (t, b) = n.any_orthonormal_pair();
    let (mut sum, mut weight) = (Vec3::ZERO, 0.0);
    for i in 0..samples {
        let (u1, u2) = hammersley(i, samples);
        let phi = std::f32::consts::TAU * u1;
        let cos_t = ((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2)).sqrt();
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let h = t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + n * cos_t;
        let l = 2.0 * n.dot(h) * h - n;
        let ndl = n.dot(l);
        if ndl > 0.0 {
            sum += environment(l) * ndl;
            weight += ndl;
        }
    }
    if weight > 0.0 { sum / weight } else { environment(n) }
}

/// The environment's radiance in spherical harmonics (bands 0 to 2).
fn environment_sh() -> [Vec3; 9] {
    let n = 4096;
    let mut sh = [Vec3::ZERO; 9];
    for i in 0..n {
        // Fibonacci sphere: evenly spread directions, equal solid angles
        let y = 1.0 - 2.0 * (i as f32 + 0.5) / n as f32;
        let r = (1.0 - y * y).sqrt();
        let phi = i as f32 * 2.399_963;
        let d = Vec3::new(r * phi.cos(), y, r * phi.sin());
        let c = environment(d) * (4.0 * std::f32::consts::PI / n as f32);
        for (k, b) in sh_basis(d).iter().enumerate() {
            sh[k] += c * *b;
        }
    }
    sh
}

fn sh_basis(d: Vec3) -> [f32; 9] {
    [0.282_095, 0.488_603 * d.y, 0.488_603 * d.z, 0.488_603 * d.x, 1.092_548 * d.x * d.y, 1.092_548 * d.y * d.z,
        0.315_392 * (3.0 * d.z * d.z - 1.0), 1.092_548 * d.x * d.z, 0.546_274 * (d.x * d.x - d.y * d.y)]
}

/// The room's environment light: a diffuse map (irradiance over pi, from spherical harmonics) and a specular map
/// prefiltered for GGX, one roughness per mip, made once on the CPU (GeneratedEnvironmentMapLight would filter it
/// again on the GPU every frame).
pub fn environment_light(images: &mut Assets<Image>, intensity: f32) -> EnvironmentMapLight {
    let t = std::time::Instant::now();
    let sh = environment_sh();
    let band = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25];
    let diffuse = cubemap(32, 1, |d, _| {
        sh_basis(d).iter().enumerate().fold(Vec3::ZERO, |acc, (k, b)| acc + sh[k] * (band[k] * b)).max(Vec3::ZERO)
    });
    let (size, levels) = (128, 8);
    let specular = cubemap(size, levels, |d, m| {
        if m == 0 {
            return environment(d);
        }
        let rough = m as f32 / (levels - 1) as f32; // Bevy picks the mip at perceptual roughness * (levels - 1)
        prefiltered(d, (rough * rough).max(1e-3), 32 << m.min(3))
    });
    info!("environment map prefiltered in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    EnvironmentMapLight { diffuse_map: images.add(diffuse), specular_map: images.add(specular), intensity, ..default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats() {
        assert_eq!(f16_bits(1.0), 0x3c00);
        assert_eq!(f16_bits(0.5), 0x3800);
        assert_eq!(f16_bits(2.0), 0x4000);
        assert_eq!(f16_bits(0.0), 0);
        assert_eq!(f16_bits(1e9), 0x7bff);
    }

    #[test]
    fn noise_tiles() {
        for i in 0..20 {
            let v = i as f32 / 20.0;
            assert!((fbm(0.0, v, 4, 3, 1) - fbm(1.0, v, 4, 3, 1)).abs() < 1e-5);
            assert!((fbm(v, 0.0, 4, 3, 1) - fbm(v, 1.0, 4, 3, 1)).abs() < 1e-5);
        }
    }

    #[test]
    fn diffuse_of_a_uniform_room() {
        // spherical harmonics of the environment give back roughly its mean below and above
        let sh = environment_sh();
        let band = [1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25];
        let e = |d: Vec3| sh_basis(d).iter().enumerate().fold(Vec3::ZERO, |acc, (k, b)| acc + sh[k] * (band[k] * b));
        assert!(e(Vec3::Y).x > e(-Vec3::Y).x, "the lit ceiling is brighter than the floor");
        assert!(e(-Vec3::Y).x > 0.1);
    }

    #[test]
    fn cubemap_faces_point_outwards() {
        assert!(texel_dir(2, 8, 8, 16).y > 0.99);
        assert!(texel_dir(0, 8, 8, 16).x > 0.99);
        assert!(texel_dir(4, 8, 8, 16).z < -0.99, "z is negated: Bevy samples cubemaps left handed");
    }

    #[test]
    fn mips_reach_one_pixel() {
        let img = mipmapped(8, vec![[0.5, 0.5, 0.5, 1.0]; 64], true, false);
        assert_eq!(img.texture_descriptor.mip_level_count, 4);
        assert_eq!(img.data.as_ref().map(Vec::len), Some((64 + 16 + 4 + 1) * 4));
    }
}
