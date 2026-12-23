//! Reading any glTF / glb file (as Blender or trimesh write it) into world-space triangle meshes with their materials.
//!
//! Every mesh node of the scene is placed by its world transform (the product of its own and its ancestors'
//! transforms): positions by the matrix, normals by its inverse transpose, triangles turned around under a mirroring
//! transform so they keep facing outwards. Materials keep their PBR factors and base-colour texture, decoded to RGBA8.
use crate::geom::Geom;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::Path;

/// A decoded image, row-major from the top-left texel, 4 bytes per texel.
#[derive(Debug, Clone, PartialEq)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// glTF alpha mode; `Mask` carries the alpha cutoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlphaMode {
    Opaque,
    Mask(f32),
    Blend,
}

/// How a surface looks: the glTF metallic-roughness material, with the base-colour texture as an index into the
/// asset's textures (`Asset::textures`, `Scene::textures`). The texture is sampled with the geometry's UVs
/// (`Geom::uv`) and multiplied by `base_color`.
#[derive(Debug, Clone, PartialEq)]
pub struct Look {
    /// Linear RGBA.
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    /// Linear RGB, already multiplied by KHR_materials_emissive_strength.
    pub emissive: [f32; 3],
    pub alpha: AlphaMode,
    pub double_sided: bool,
    pub texture: Option<usize>,
}

impl Default for Look {
    /// The glTF default material.
    fn default() -> Look {
        Look { base_color: [1.0; 4], metallic: 1.0, roughness: 1.0, emissive: [0.0; 3], alpha: AlphaMode::Opaque, double_sided: false, texture: None }
    }
}

#[derive(Debug, Clone)]
pub struct Material {
    pub name: Option<String>,
    pub look: Look,
    /// KHR_materials_transmission factor (0 without the extension).
    pub transmission: f32,
    pub extras: Map<String, Value>,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub name: Option<String>,
    pub parent: Option<usize>,
    /// The node's extras (Blender: the object's custom properties, exported with "Custom Properties").
    pub extras: Map<String, Value>,
    /// Extras of the node's mesh (Blender: the mesh data's custom properties).
    pub mesh_extras: Map<String, Value>,
}

/// One triangle primitive of one node, in world space (glTF frame: Y-up, metres).
#[derive(Debug, Clone)]
pub struct Primitive {
    pub node: usize,
    /// Index into `Scene::materials`; `None`: the primitive has no material.
    pub material: Option<usize>,
    pub geom: Geom,
}

/// The default scene of a glTF file.
#[derive(Debug, Clone)]
pub struct Scene {
    /// Every node of the file, by glTF index.
    pub nodes: Vec<Node>,
    /// Every material of the file, by glTF index.
    pub materials: Vec<Material>,
    /// The base-colour textures the materials use (`Look::texture`).
    pub textures: Vec<Texture>,
    /// Triangle primitives of the scene's nodes, depth first in scene order.
    pub prims: Vec<Primitive>,
}

impl Scene {
    /// The node's ancestors, nearest first, starting with the node itself (stopping at a cycle of parents, which
    /// only invalid glTF has).
    pub fn chain(&self, node: usize) -> Vec<usize> {
        let mut out = vec![node];
        while let Some(p) = self.nodes[*out.last().unwrap()].parent {
            if out.contains(&p) {
                break;
            }
            out.push(p);
        }
        out
    }
}

fn extras_map(e: &gltf::json::Extras) -> Map<String, Value> {
    e.as_ref().and_then(|raw| serde_json::from_str::<Value>(raw.get()).ok()).and_then(|v| match v {
        Value::Object(m) => Some(m),
        _ => None,
    }).unwrap_or_default()
}

type M4 = [[f64; 4]; 4]; // column-major, as glTF

fn mul(a: &M4, b: &M4) -> M4 {
    let mut o = [[0.0; 4]; 4];
    for (c, col) in o.iter_mut().enumerate() {
        for (r, x) in col.iter_mut().enumerate() {
            *x = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    o
}

const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

/// Upper 3x3 of `m` as rows, its normal matrix (cofactors, signed so it keeps orientation) and determinant.
fn linear_parts(m: &M4) -> ([[f64; 3]; 3], [[f64; 3]; 3], f64) {
    let a: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]));
    let cof = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1]
    };
    let det = a[0][0] * cof(0, 0) + a[0][1] * cof(0, 1) + a[0][2] * cof(0, 2);
    let s = if det < 0.0 { -1.0 } else { 1.0 };
    // inverse transpose = cofactor matrix / det; the scale does not matter for normals, the sign does
    let n: [[f64; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| s * cof(r, c)));
    (a, n, det)
}

fn apply(a: &[[f64; 3]; 3], v: [f32; 3]) -> [f64; 3] {
    std::array::from_fn(|r| a[r][0] * v[0] as f64 + a[r][1] * v[1] as f64 + a[r][2] * v[2] as f64)
}

/// Area-weighted vertex normals (as app/glb.py `vertex_normals`).
pub fn vertex_normals(pos: &[f32], idx: &[u32]) -> Vec<f32> {
    let mut n = vec![0.0f64; pos.len()];
    let p = |i: u32| [pos[3 * i as usize] as f64, pos[3 * i as usize + 1] as f64, pos[3 * i as usize + 2] as f64];
    for t in idx.chunks_exact(3) {
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let q = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for &i in t {
            for k in 0..3 {
                n[3 * i as usize + k] += q[k];
            }
        }
    }
    n.chunks_exact(3).flat_map(|v| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() + 1e-12;
        [(v[0] / l) as f32, (v[1] / l) as f32, (v[2] / l) as f32]
    }).collect()
}

fn to_rgba8(img: &gltf::image::Data) -> Texture {
    use gltf::image::Format::*;
    let px = (img.width * img.height) as usize;
    let p = &img.pixels;
    let u16_at = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
    let f32_at = |i: usize| f32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]]);
    let (ch, get): (usize, Box<dyn Fn(usize) -> u8>) = match img.format {
        R8 => (1, Box::new(|i| p[i])),
        R8G8 => (2, Box::new(|i| p[i])),
        R8G8B8 => (3, Box::new(|i| p[i])),
        R8G8B8A8 => (4, Box::new(|i| p[i])),
        R16 => (1, Box::new(move |i| (u16_at(i) >> 8) as u8)),
        R16G16 => (2, Box::new(move |i| (u16_at(i) >> 8) as u8)),
        R16G16B16 => (3, Box::new(move |i| (u16_at(i) >> 8) as u8)),
        R16G16B16A16 => (4, Box::new(move |i| (u16_at(i) >> 8) as u8)),
        R32G32B32FLOAT => (3, Box::new(move |i| (f32_at(i).clamp(0.0, 1.0) * 255.0).round() as u8)),
        R32G32B32A32FLOAT => (4, Box::new(move |i| (f32_at(i).clamp(0.0, 1.0) * 255.0).round() as u8)),
    };
    let mut rgba8 = Vec::with_capacity(4 * px);
    for t in 0..px {
        let c = |k: usize| get(ch * t + k);
        let px4 = match ch {
            1 => [c(0), c(0), c(0), 255],
            2 => [c(0), c(0), c(0), c(1)], // grey + alpha
            3 => [c(0), c(1), c(2), 255],
            _ => [c(0), c(1), c(2), c(3)],
        };
        rgba8.extend_from_slice(&px4);
    }
    Texture { width: img.width, height: img.height, rgba8 }
}

/// Read the default scene (else the first, else every node without a parent) of a .glb / .gltf file.
pub fn read(path: &Path) -> Result<Scene, String> {
    let (doc, buffers, images) = gltf::import(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut nodes: Vec<Node> = doc.nodes().map(|n| Node {
        name: n.name().map(str::to_string),
        parent: None,
        extras: extras_map(n.extras()),
        mesh_extras: n.mesh().map(|m| extras_map(m.extras())).unwrap_or_default(),
    }).collect();
    for n in doc.nodes() {
        for c in n.children() {
            nodes[c.index()].parent = Some(n.index());
        }
    }
    // base-colour images, decoded once each
    let mut tex_of_image: HashMap<usize, usize> = HashMap::new();
    let mut textures = Vec::new();
    let materials: Vec<Material> = doc.materials().map(|m| {
        let pbr = m.pbr_metallic_roughness();
        let texture = pbr.base_color_texture().map(|t| t.texture().source().index()).filter(|i| *i < images.len()).map(|i| {
            *tex_of_image.entry(i).or_insert_with(|| {
                textures.push(to_rgba8(&images[i]));
                textures.len() - 1
            })
        });
        let strength = m.emissive_strength().unwrap_or(1.0);
        Material {
            name: m.name().map(str::to_string),
            look: Look {
                base_color: pbr.base_color_factor(),
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                emissive: m.emissive_factor().map(|e| e * strength),
                alpha: match m.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
                    gltf::material::AlphaMode::Mask => AlphaMode::Mask(m.alpha_cutoff().unwrap_or(0.5)),
                    gltf::material::AlphaMode::Blend => AlphaMode::Blend,
                },
                double_sided: m.double_sided(),
                texture,
            },
            transmission: m.transmission().map_or(0.0, |t| t.transmission_factor()),
            extras: extras_map(m.extras()),
        }
    }).collect();
    let uv_set: Vec<u32> = doc.materials().map(|m| m.pbr_metallic_roughness().base_color_texture().map_or(0, |t| t.tex_coord())).collect();

    let roots: Vec<usize> = match doc.default_scene().or_else(|| doc.scenes().next()) {
        Some(s) => s.nodes().map(|n| n.index()).collect(),
        None => (0..nodes.len()).filter(|&i| nodes[i].parent.is_none()).collect(),
    };
    let mut prims = Vec::new();
    let mut stack: Vec<(usize, M4)> = roots.into_iter().rev().map(|i| (i, IDENTITY)).collect();
    let mut seen = vec![false; nodes.len()];
    let gnodes: Vec<gltf::Node> = doc.nodes().collect();
    while let Some((ni, parent)) = stack.pop() {
        if std::mem::replace(&mut seen[ni], true) {
            continue; // a node listed twice (invalid glTF): place it once
        }
        let node = &gnodes[ni];
        let local = node.transform().matrix().map(|c| c.map(|x| x as f64));
        let world = mul(&parent, &local);
        if let Some(mesh) = node.mesh() {
            let (lin, nlin, det) = linear_parts(&world);
            let t = [world[3][0], world[3][1], world[3][2]];
            for prim in mesh.primitives() {
                let mode = prim.mode();
                if !matches!(mode, gltf::mesh::Mode::Triangles | gltf::mesh::Mode::TriangleStrip | gltf::mesh::Mode::TriangleFan) {
                    continue; // points and lines carry no surface
                }
                let r = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(pos) = r.read_positions() else { continue };
                let pos: Vec<[f32; 3]> = pos.collect();
                let raw: Vec<u32> = match r.read_indices() {
                    Some(i) => i.into_u32().collect(),
                    None => (0..pos.len() as u32).collect(),
                };
                let mut idx: Vec<u32> = match mode {
                    gltf::mesh::Mode::TriangleStrip => (2..raw.len()).flat_map(|i| if i % 2 == 0 { [raw[i - 2], raw[i - 1], raw[i]] } else { [raw[i - 1], raw[i - 2], raw[i]] }).collect(),
                    gltf::mesh::Mode::TriangleFan => (2..raw.len()).flat_map(|i| [raw[0], raw[i - 1], raw[i]]).collect(),
                    _ => raw[..raw.len() / 3 * 3].to_vec(),
                };
                if idx.iter().any(|&i| i as usize >= pos.len()) {
                    return Err(format!("{}: mesh {:?} has indices past its vertices", path.display(), mesh.name()));
                }
                if det < 0.0 {
                    for t in idx.chunks_exact_mut(3) {
                        t.swap(1, 2);
                    }
                }
                let wpos: Vec<f32> = pos.iter().flat_map(|p| {
                    let q = apply(&lin, *p);
                    [(q[0] + t[0]) as f32, (q[1] + t[1]) as f32, (q[2] + t[2]) as f32]
                }).collect();
                let nrm: Vec<f32> = match r.read_normals() {
                    Some(n) => n.flat_map(|n| {
                        let q = apply(&nlin, n);
                        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                        let l = if l > 0.0 { l } else { 1.0 };
                        [(q[0] / l) as f32, (q[1] / l) as f32, (q[2] / l) as f32]
                    }).collect(),
                    None => vertex_normals(&wpos, &idx),
                };
                if nrm.len() != wpos.len() {
                    return Err(format!("{}: mesh {:?} has {} normals for {} vertices", path.display(), mesh.name(), nrm.len() / 3, pos.len()));
                }
                let material = prim.material().index();
                let set = material.map_or(0, |m| uv_set[m]);
                let uv: Vec<f32> = r.read_tex_coords(set).map(|t| t.into_f32().flatten().collect()).unwrap_or_default();
                let uv = if uv.len() == 2 * pos.len() { uv } else { Vec::new() };
                prims.push(Primitive { node: ni, material, geom: Geom { pos: wpos, nrm, idx, uv, ..Default::default() } });
            }
        }
        for c in node.children().collect::<Vec<_>>().into_iter().rev() {
            stack.push((c.index(), world));
        }
    }
    Ok(Scene { nodes, materials, textures, prims })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_matrix_keeps_normals_perpendicular() {
        // non-uniform scale and a turn: a surface tangent t and its normal n stay perpendicular
        let m: M4 = [[2.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, -3.0, 0.0], [5.0, 6.0, 7.0, 1.0]];
        let (lin, nlin, det) = linear_parts(&m);
        assert!(det < 0.0);
        let (t, n) = ([1.0f32, -1.0, 0.0], [1.0f32, 1.0, 0.0]);
        let (tw, nw) = (apply(&lin, t), apply(&nlin, n));
        assert!((tw[0] * nw[0] + tw[1] * nw[1] + tw[2] * nw[2]).abs() < 1e-12);
    }
}
