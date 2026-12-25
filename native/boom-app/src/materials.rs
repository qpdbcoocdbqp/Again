//! Materials of the pieces. A chunk with a glTF material in pieces.glb (`Chunk::look`) is drawn with it: PBR factors,
//! alpha mode and base-colour texture (sampled with the piece's own UVs, so fragments keep their chunk's texture). A
//! chunk without one is drawn from its part in physics.json, with the dark screen-glass look for parts of kind glass.
//!
//! pieces.glb files written by app/boom/prepare.py (trimesh) hold each part's sRGB colour as its baseColorFactor,
//! although glTF factors are linear, and nothing beyond the part. Their looks are not used: their chunks are drawn
//! from the part as before, which keeps their colours and the glass look.
use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use boom_core::asset::{Asset, Part};
use boom_core::glb::{self, Look, Texture};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// What a piece's material is made from: its part (no usable look), or a look, by value. Chunks with equal looks
/// share one material.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Key {
    Part(usize),
    Look(LookKey),
}

/// A `Look` with its floats as bits, to hash it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LookKey {
    factors: [u32; 9], // base colour, metallic, roughness, emissive
    alpha: (u8, u32),
    double_sided: bool,
    texture: Option<usize>,
}

impl From<&Look> for LookKey {
    fn from(l: &Look) -> LookKey {
        let [r, g, b, a] = l.base_color;
        let [er, eg, eb] = l.emissive;
        let alpha = match l.alpha {
            glb::AlphaMode::Opaque => (0, 0),
            glb::AlphaMode::Mask(c) => (1, c.to_bits()),
            glb::AlphaMode::Blend => (2, 0),
        };
        LookKey {
            factors: [r, g, b, a, l.metallic, l.roughness, er, eg, eb].map(f32::to_bits),
            alpha,
            double_sided: l.double_sided,
            texture: l.texture,
        }
    }
}

/// Materials and textures made so far, per asset; and per asset whether its looks are used (see the module doc).
#[derive(Default)]
pub struct Cache {
    materials: HashMap<(String, Key), Handle<StandardMaterial>>,
    images: HashMap<(String, usize), Option<Handle<Image>>>,
    use_looks: HashMap<String, bool>,
    /// The interior material of each piece material, by asset, that material and whether the part is glass (chunks of
    /// a glass and a non-glass part can share one look, but not one interior).
    interiors: HashMap<(String, AssetId<StandardMaterial>, bool), Handle<StandardMaterial>>,
}

impl Cache {
    /// Forget the materials and textures of asset `name`, and whether its looks are used, so that they are made again
    /// from its new data.
    pub fn forget(&mut self, name: &str) {
        self.materials.retain(|k, _| k.0 != name);
        self.images.retain(|k, _| k.0 != name);
        self.use_looks.remove(name);
        self.interiors.retain(|k, _| k.0 != name);
    }

    /// How many materials are held.
    pub fn count(&self) -> usize {
        self.materials.len()
    }

    /// The assets that have materials held, sorted.
    #[cfg(test)]
    pub fn assets(&self) -> Vec<String> {
        let mut a: Vec<String> = self.materials.keys().map(|k| k.0.clone()).collect();
        a.sort();
        a.dedup();
        a
    }

    /// Hold a stand-in material, texture and looks flag for part `part` of asset `name`.
    #[cfg(test)]
    pub fn insert_for_test(&mut self, name: &str, part: usize) {
        self.materials.insert((name.to_string(), Key::Part(part)), Handle::default());
        self.images.insert((name.to_string(), part), None);
        self.use_looks.insert(name.to_string(), true);
    }

    /// The material of a piece of `chunk` (part `part`) of asset `name`, loaded from `data/<name>`.
    #[allow(clippy::too_many_arguments, reason = "the piece, its asset and the two Bevy asset stores")]
    pub fn piece(&mut self, data: &Path, name: &str, asset: &Asset, chunk: &str, part: usize,
        materials: &mut Assets<StandardMaterial>, images: &mut Assets<Image>) -> Handle<StandardMaterial> {
        let use_looks = *self.use_looks.entry(name.to_string())
            .or_insert_with(|| !glb_generator(&data.join(name).join("boom/pieces.glb")).is_some_and(|g| g.contains("trimesh")));
        let look = asset.chunks.get(chunk).and_then(|c| c.look.as_ref()).filter(|_| use_looks);
        let key = look.map_or(Key::Part(part), |l| Key::Look(l.into()));
        if let Some(h) = self.materials.get(&(name.to_string(), key.clone())) {
            return h.clone();
        }
        let m = match look {
            None => part_material(&asset.physics.parts[part]),
            Some(l) => {
                let tex = l.texture.and_then(|t| {
                    self.images.entry((name.to_string(), t))
                        .or_insert_with(|| asset.textures.get(t).and_then(texture_image).map(|i| images.add(i)))
                        .clone()
                });
                look_material(l, tex)
            }
        };
        let h = materials.add(m);
        self.materials.insert((name.to_string(), key), h.clone());
        h
    }

    /// The material of the cap faces of a fragment of `chunk` (see `Geom::inner`): the bared inside of the solid, made
    /// from the piece's own material by `interior_material`.
    #[allow(clippy::too_many_arguments, reason = "the piece, its asset and the two Bevy asset stores")]
    pub fn interior(&mut self, data: &Path, name: &str, asset: &Asset, chunk: &str, part: usize,
        materials: &mut Assets<StandardMaterial>, images: &mut Assets<Image>) -> Handle<StandardMaterial> {
        let outer = self.piece(data, name, asset, chunk, part, materials, images);
        let glass = asset.physics.parts.get(part).is_some_and(|p| p.kind == "glass");
        let key = (name.to_string(), outer.id(), glass);
        if let Some(h) = self.interiors.get(&key) {
            return h.clone();
        }
        let use_looks = self.use_looks.get(name).copied().unwrap_or(false);
        let tint = asset.chunks.get(chunk).and_then(|c| c.look.as_ref()).filter(|_| use_looks)
            .and_then(|l| l.texture).and_then(|t| asset.textures.get(t)).and_then(texture_mean);
        let m = materials.get(&outer).map(|o| interior_material(o, tint, glass)).unwrap_or_default();
        let h = materials.add(m);
        self.interiors.insert(key, h.clone());
        h
    }
}

/// The inside of a solid whose surface is drawn with `outer`: its colour (times `tint`, the mean colour of its
/// texture, if it has one) a little darker, untextured, not glowing and matte, as a fresh break is; glass stays glossy.
pub fn interior_material(outer: &StandardMaterial, tint: Option<[f32; 3]>, glass: bool) -> StandardMaterial {
    let c = outer.base_color.to_linear();
    let [tr, tg, tb] = tint.unwrap_or([1.0; 3]);
    let k = if glass { 1.0 } else { 0.72 };
    let metal = outer.metallic >= 0.5;
    StandardMaterial {
        base_color: Color::linear_rgba(c.red * tr * k, c.green * tg * k, c.blue * tb * k, c.alpha),
        base_color_texture: None,
        emissive: LinearRgba::BLACK,
        perceptual_roughness: if glass { outer.perceptual_roughness } else if metal { outer.perceptual_roughness.max(0.45) }
            else { outer.perceptual_roughness.max(0.85) },
        ..outer.clone()
    }
}

/// The mean colour of a texture, linear, from at most about 4096 of its pixels; `None` for an empty or bad one.
pub fn texture_mean(t: &Texture) -> Option<[f32; 3]> {
    let n = t.width as usize * t.height as usize;
    if n == 0 || t.rgba8.len() != 4 * n {
        return None;
    }
    let step = n.div_ceil(4096).max(1);
    let lin = |v: u8| Color::srgb_u8(v, 0, 0).to_linear().red;
    let (mut sum, mut k) = ([0f32; 3], 0f32);
    for px in t.rgba8.chunks_exact(4).step_by(step) {
        for c in 0..3 {
            sum[c] += lin(px[c]);
        }
        k += 1.0;
    }
    Some(sum.map(|v| v / k))
}

/// A part's material (physics.json): its colour (sRGB), roughness and metallic, or dark glossy glass.
pub fn part_material(part: &Part) -> StandardMaterial {
    let glass = part.kind == "glass";
    StandardMaterial {
        base_color: if glass { Color::srgb(0.02, 0.024, 0.027) } else { Color::srgb(part.color[0], part.color[1], part.color[2]) },
        perceptual_roughness: if glass { 0.04 } else { part.roughness.clamp(0.04, 1.0) },
        metallic: if glass { 0.0 } else { part.metallic },
        double_sided: true,
        cull_mode: None,
        ..default()
    }
}

/// A glTF material. Always drawn from both sides like the part materials (`Look::double_sided` is not used):
/// fracture opens the surfaces, so the inside of a fragment shows.
pub fn look_material(l: &Look, texture: Option<Handle<Image>>) -> StandardMaterial {
    let [r, g, b, a] = l.base_color;
    let [er, eg, eb] = l.emissive;
    StandardMaterial {
        base_color: Color::linear_rgba(r, g, b, a),
        base_color_texture: texture,
        perceptual_roughness: l.roughness.clamp(0.04, 1.0),
        metallic: l.metallic.clamp(0.0, 1.0),
        emissive: LinearRgba::rgb(er, eg, eb),
        alpha_mode: match l.alpha {
            glb::AlphaMode::Opaque => AlphaMode::Opaque,
            glb::AlphaMode::Mask(c) => AlphaMode::Mask(c),
            glb::AlphaMode::Blend => AlphaMode::Blend,
        },
        double_sided: true,
        cull_mode: None,
        ..default()
    }
}

/// A base-colour texture as an sRGB image, repeating, with linear filtering (Bevy 0.19 makes no mipmaps by itself);
/// `None` when its size and data do not agree.
pub fn texture_image(t: &Texture) -> Option<Image> {
    if t.width == 0 || t.height == 0 || t.rgba8.len() != 4 * t.width as usize * t.height as usize {
        return None;
    }
    let size = Extent3d { width: t.width, height: t.height, depth_or_array_layers: 1 };
    let mut img = Image::new(size, TextureDimension::D2, t.rgba8.clone(), TextureFormat::Rgba8UnormSrgb, RenderAssetUsages::RENDER_WORLD);
    let mut s = ImageSamplerDescriptor::linear();
    s.set_address_mode(ImageAddressMode::Repeat);
    img.sampler = ImageSampler::Descriptor(s);
    Some(img)
}

/// `asset.generator` of a glb file, read from its JSON chunk.
fn glb_generator(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 20];
    f.read_exact(&mut head).ok()?;
    if &head[0..4] != b"glTF" || &head[16..20] != b"JSON" {
        return None;
    }
    let mut json = vec![0u8; u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as usize];
    f.read_exact(&mut json).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&json).ok()?;
    v["asset"]["generator"].as_str().map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(kind: &str) -> Part {
        Part { name: "p".into(), kind: kind.into(), friction: 0.4, restitution: 0.1, shell_m: 0.003, color: [0.85, 0.85, 0.82], roughness: 0.01, metallic: 0.0 }
    }

    #[test]
    fn interior_is_darker_untextured_matte_and_not_glowing() {
        let outer = StandardMaterial { base_color: Color::linear_rgb(0.5, 0.4, 0.2), base_color_texture: Some(Handle::default()),
            emissive: LinearRgba::rgb(1.0, 1.0, 1.0), perceptual_roughness: 0.3, ..default() };
        let m = interior_material(&outer, Some([1.0, 0.5, 0.5]), false);
        let c = m.base_color.to_linear();
        assert!((c.red - 0.36).abs() < 1e-6 && (c.green - 0.144).abs() < 1e-6 && (c.blue - 0.072).abs() < 1e-6, "{c:?}");
        assert!(m.base_color_texture.is_none());
        assert_eq!((m.emissive, m.perceptual_roughness, m.double_sided), (LinearRgba::BLACK, 0.85, outer.double_sided));
        let g = interior_material(&part_material(&part("glass")), None, true);
        assert_eq!((g.base_color, g.perceptual_roughness), (Color::srgb(0.02, 0.024, 0.027).to_linear().into(), 0.04));
    }

    #[test]
    fn texture_mean_is_linear() {
        let t = Texture { width: 2, height: 1, rgba8: vec![255, 0, 0, 255, 255, 255, 0, 255] };
        let m = texture_mean(&t).unwrap();
        assert!((m[0] - 1.0).abs() < 1e-6 && (m[1] - 0.5).abs() < 1e-6 && m[2].abs() < 1e-6, "{m:?}");
        assert!(texture_mean(&Texture { width: 2, height: 2, rgba8: vec![0; 4] }).is_none());
    }

    #[test]
    fn part_material_is_unchanged() {
        let m = part_material(&part("plastic"));
        assert_eq!(m.base_color, Color::srgb(0.85, 0.85, 0.82));
        assert_eq!((m.perceptual_roughness, m.metallic, m.double_sided, m.cull_mode), (0.04, 0.0, true, None));
        let g = part_material(&part("glass"));
        assert_eq!((g.base_color, g.perceptual_roughness), (Color::srgb(0.02, 0.024, 0.027), 0.04));
    }

    #[test]
    fn look_maps_to_standard_material() {
        let l = Look { base_color: [0.9, 0.9, 1.0, 0.3], metallic: 0.25, roughness: 0.6, emissive: [2.0, 0.5, 0.0], alpha: glb::AlphaMode::Blend, double_sided: false, texture: None };
        let m = look_material(&l, None);
        assert_eq!(m.base_color, Color::linear_rgba(0.9, 0.9, 1.0, 0.3));
        assert_eq!((m.metallic, m.perceptual_roughness), (0.25, 0.6));
        assert_eq!(m.emissive, LinearRgba::rgb(2.0, 0.5, 0.0));
        assert_eq!(m.alpha_mode, AlphaMode::Blend);
        assert_eq!((m.double_sided, m.cull_mode), (true, None));
        assert!(m.base_color_texture.is_none());
        let mask = look_material(&Look { alpha: glb::AlphaMode::Mask(0.4), roughness: 0.0, ..l.clone() }, Some(Handle::default()));
        assert_eq!((mask.alpha_mode, mask.perceptual_roughness), (AlphaMode::Mask(0.4), 0.04));
        assert!(mask.base_color_texture.is_some());
        assert_eq!(look_material(&Look::default(), None).alpha_mode, AlphaMode::Opaque);
    }

    #[test]
    fn equal_looks_share_a_key() {
        let a = Look { texture: Some(0), ..Look::default() };
        assert_eq!(LookKey::from(&a), LookKey::from(&a.clone()));
        assert_ne!(LookKey::from(&a), LookKey::from(&Look { texture: Some(1), ..a.clone() }));
        assert_ne!(LookKey::from(&Look { alpha: glb::AlphaMode::Mask(0.5), ..a.clone() }), LookKey::from(&Look { alpha: glb::AlphaMode::Mask(0.6), ..a.clone() }));
    }

    #[test]
    fn texture_to_srgb_repeating_image() {
        let t = Texture { width: 2, height: 1, rgba8: vec![255, 0, 0, 255, 0, 0, 255, 128] };
        let img = texture_image(&t).unwrap();
        assert_eq!(img.texture_descriptor.format, TextureFormat::Rgba8UnormSrgb);
        assert_eq!((img.width(), img.height()), (2, 1));
        assert_eq!(img.data.as_deref(), Some(&t.rgba8[..]));
        let ImageSampler::Descriptor(s) = &img.sampler else { panic!("sampler {:?}", img.sampler) };
        assert_eq!((s.address_mode_u, s.address_mode_v), (ImageAddressMode::Repeat, ImageAddressMode::Repeat));
        assert_eq!(s.min_filter, bevy::image::ImageFilterMode::Linear);
        assert!(texture_image(&Texture { width: 2, height: 2, rgba8: vec![0; 8] }).is_none());
        assert!(texture_image(&Texture { width: 0, height: 0, rgba8: vec![] }).is_none());
    }

    #[test]
    fn generator_of_glb() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../boom-core/tests/fixtures/scene.glb");
        let g = glb_generator(&fixture).unwrap();
        assert!(!g.contains("trimesh"), "{g}");
        assert_eq!(glb_generator(Path::new("no/such.glb")), None);
    }
}
