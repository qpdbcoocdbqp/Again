//! Any glb (one exported from Blender, say) -> the game's data: `physics.json` and `pieces.glb`, in the format
//! app/boom/prepare.py writes for SimReady assets, so the native loader (`asset`), the web game and the Blender add-on
//! read it unchanged.
//!
//! - Parts are the (node, material) groups of the scene's triangle primitives, in scene order.
//! - A part's kind comes from its material name (`material_kind`), else glass when the material is alpha-blended or
//!   transmissive, else "other". Density, friction and restitution come from the kind (`KIND_DEFAULTS`).
//! - glTF extras override them: `boom_kind`, `boom_density` (kg/m^3), `boom_friction`, `boom_restitution`, looked up on
//!   the node, its mesh, then its ancestors (nearest first), then the material. Blender writes an object's custom
//!   properties there when exporting with "Custom Properties" (`export_extras=True`).
//! - Bodies: nodes with the same `boom_body` (own or inherited) share one rigid body; any other node belongs to the
//!   body of its top-level ancestor (a top-level node with its children is one body). There are no joints.
//! - Chunks are the connected components of each part, vertices closer than `MERGE_TOL` (rounded to that grid, as
//!   prepare.py) counting as shared. A chunk is closed when it is watertight (vertices welded at 1e-8 m as trimesh,
//!   every edge shared by exactly two triangles) with volume > 0. Mass: volume x density when closed, else
//!   area x shell_m x density. Rounding and field names are prepare.py's.
use crate::geom::Geom;
use crate::glb::{self, AlphaMode, Look, Material, Scene, Texture};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

/// physics.json format version (prepare.py VERSION).
pub const VERSION: u32 = 3;
/// m: vertices on the same point of this grid are one point when finding components (prepare.py MERGE_TOL).
pub const MERGE_TOL: f64 = 1e-5;
/// Vertex weld for the watertight test: trimesh merges vertices rounded to 8 decimals (tol.merge = 1e-8).
const WELD_SCALE: f64 = 1e8;

/// Physical defaults of a material kind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KindDefaults {
    /// kg/m^3
    pub density: f64,
    pub friction: f64,
    pub restitution: f64,
    /// m: wall thickness assumed for an open shell (prepare.py SHELL_M).
    pub shell_m: f64,
}

const fn kd(density: f64, friction: f64, restitution: f64, shell_m: f64) -> KindDefaults {
    KindDefaults { density, friction, restitution, shell_m }
}

/// Defaults by kind. Densities and coefficients are the most common values of the SimReady physics materials in data/
/// (steel for metal, polypropylene-like plastic); shell thicknesses are prepare.py's SHELL_M.
pub const KIND_DEFAULTS: [(&str, KindDefaults); 6] = [
    ("glass", kd(2500.0, 0.4, 0.05, 0.004)),
    ("metal", kd(7850.0, 0.3, 0.1, 0.002)),
    ("plastic", kd(950.0, 0.4, 0.4, 0.003)),
    ("rubber", kd(1200.0, 0.8, 0.8, 0.005)),
    ("wood", kd(700.0, 0.5, 0.4, 0.003)),
    ("fabric", kd(1000.0, 0.5, 0.3, 0.003)),
];
/// Any other kind (prepare.py DEFAULT_PHYSICS and DEFAULT_SHELL_M).
pub const OTHER_DEFAULTS: KindDefaults = kd(1000.0, 0.5, 0.3, 0.003);

pub fn kind_defaults(kind: &str) -> KindDefaults {
    KIND_DEFAULTS.iter().find(|(k, _)| *k == kind).map_or(OTHER_DEFAULTS, |(_, d)| *d)
}

/// Keywords of a material name, by kind, tried in this order.
const KEYWORDS: [(&str, &[&str]); 6] = [
    ("glass", &["glass"]),
    ("metal", &["metal", "steel", "alumin", "iron", "chrome", "copper", "brass", "bronze"]),
    ("plastic", &["plastic", "acrylic"]),
    ("rubber", &["rubber"]),
    ("wood", &["wood", "bamboo"]),
    ("fabric", &["fabric", "cloth", "textile"]),
];

fn keyword_kind(n: &str) -> Option<&'static str> {
    KEYWORDS.iter().find(|(_, words)| words.iter().any(|w| n.contains(w))).map(|(k, _)| *k)
}

/// Kind from a material name alone: SimReady style `m_opaque__metal__steel_a01` gives its second field ("metal"; a
/// field that is itself a keyword such as "steel" gives that keyword's kind), any other name a keyword it contains.
/// `None`: the name says nothing.
pub fn material_kind(name: Option<&str>) -> Option<String> {
    let n = name?.to_lowercase();
    if n.matches("__").count() >= 2 {
        let field = n.split("__").nth(1).unwrap_or("");
        if !field.is_empty() {
            return Some(keyword_kind(field).map_or_else(|| field.to_string(), str::to_string));
        }
    }
    keyword_kind(&n).map(str::to_string)
}

/// Kind of a part with this material: `material_kind`, else "glass" for an alpha-blended or transmissive material,
/// else "other".
pub fn part_kind(m: Option<&Material>) -> String {
    match m {
        Some(m) => material_kind(m.name.as_deref()).filter(|k| k != "other").unwrap_or_else(|| {
            if m.look.alpha == AlphaMode::Blend || m.transmission > 0.0 { "glass".into() } else { "other".into() }
        }),
        None => "other".into(),
    }
}

// ---------------------------------------------------------------- output records (prepare.py field names)
#[derive(Debug, Clone, Serialize)]
pub struct PartData {
    pub name: String,
    pub material: Option<String>,
    pub kind: String,
    pub screen: bool,
    pub density: f64,
    pub friction: f64,
    pub restitution: f64,
    pub shell_m: f64,
    pub color: [f64; 3], // sRGB, as physics.json holds it (the glb's base colour is linear)
    pub roughness: f64,
    pub metallic: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BodyData {
    pub path: String,
    pub chunks: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkData {
    pub node: String,
    pub part: usize,
    pub body: usize,
    pub tris: usize,
    pub area: f64,
    pub closed: bool,
    pub volume: Option<f64>,
    pub mass: f64,
    /// Mean of the chunk's vertices (as prepare.py: a position split into several vertices counts that often).
    pub centroid: [f64; 3],
}

/// physics.json.
#[derive(Debug, Clone, Serialize)]
pub struct Data {
    pub version: u32,
    pub source: String,
    pub asset: String,
    pub up: String,
    pub size_m: [f64; 3],
    pub bbox: [[f64; 3]; 2],
    pub mass_kg: f64,
    pub parts: Vec<PartData>,
    pub bodies: Vec<BodyData>,
    pub chunks: Vec<ChunkData>,
    pub joints: Vec<Value>,
    /// File name of the glb it was made from.
    pub source_file: String,
}

/// The game data of one glb: physics.json's content and pieces.glb's bytes.
pub struct Prepared {
    pub data: Data,
    pub glb: Vec<u8>,
}

impl Prepared {
    pub fn physics_json(&self) -> String {
        serde_json::to_string(&self.data).expect("physics data serialises")
    }
}

/// `x` rounded to `n` decimals, correctly (as Python's round()).
/// A linear colour channel (glTF's baseColorFactor) as sRGB (physics.json's part colour).
fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn round(x: f64, n: usize) -> f64 {
    format!("{x:.n$}").parse().unwrap_or(x)
}

fn round3(v: [f64; 3], n: usize) -> [f64; 3] {
    v.map(|x| round(x, n))
}

/// The first of the node chain's, then the material's, extras with this key.
fn extra<'a>(scene: &'a Scene, node: usize, mat: Option<usize>, key: &str) -> Option<&'a Value> {
    scene.chain(node).into_iter().find_map(|n| scene.nodes[n].extras.get(key).or_else(|| scene.nodes[n].mesh_extras.get(key)))
        .or_else(|| mat.and_then(|m| scene.materials[m].extras.get(key)))
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
    .filter(|x| x.is_finite())
}

fn text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

fn node_name(scene: &Scene, n: usize) -> String {
    scene.nodes[n].name.clone().unwrap_or_else(|| format!("node{n}"))
}

// ---------------------------------------------------------------- geometry
fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Triangle indices of each connected component (prepare.py `components`): vertices on the same `MERGE_TOL` grid
/// point count as shared. Components are ordered by their first triangle, triangles ascending.
pub fn components(g: &Geom) -> Vec<Vec<usize>> {
    let mut ids: HashMap<[i64; 3], usize> = HashMap::new();
    let vid: Vec<usize> = (0..g.vertex_count()).map(|i| {
        let key = g.vertex(i).map(|x| (x as f64 / MERGE_TOL).round_ties_even() as i64);
        let n = ids.len();
        *ids.entry(key).or_insert(n)
    }).collect();
    let mut parent: Vec<usize> = (0..ids.len()).collect();
    for t in g.idx.chunks_exact(3) {
        let a = find(&mut parent, vid[t[0] as usize]);
        for &k in &t[1..] {
            let b = find(&mut parent, vid[k as usize]);
            if a != b {
                parent[b] = a;
            }
        }
    }
    let mut order: HashMap<usize, usize> = HashMap::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (f, t) in g.idx.chunks_exact(3).enumerate() {
        let root = find(&mut parent, vid[t[0] as usize]);
        let c = *order.entry(root).or_insert_with(|| {
            out.push(Vec::new());
            out.len() - 1
        });
        out[c].push(f);
    }
    out
}

/// Area, closed and volume of a triangle set, and the mean of its vertices (prepare.py `measure` and centroid).
/// `pos` holds just the set's vertices.
pub fn measure_chunk(pos: &[[f64; 3]], tris: &[[usize; 3]]) -> (f64, bool, Option<f64>, [f64; 3]) {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |u: [f64; 3], v: [f64; 3]| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let mut area = 0.0;
    for t in tris {
        let q = cross(sub(pos[t[1]], pos[t[0]]), sub(pos[t[2]], pos[t[0]]));
        area += (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() / 2.0;
    }
    let centroid: [f64; 3] = std::array::from_fn(|k| pos.iter().map(|p| p[k]).sum::<f64>() / pos.len().max(1) as f64);
    let mut ids: HashMap<[i64; 3], usize> = HashMap::new();
    let weld: Vec<usize> = pos.iter().map(|p| {
        let n = ids.len();
        *ids.entry(p.map(|x| (x * WELD_SCALE).round_ties_even() as i64)).or_insert(n)
    }).collect();
    let mut edges: HashMap<(usize, usize), u32> = HashMap::new();
    for t in tris {
        let w = t.map(|i| weld[i]);
        for (a, b) in [(w[0], w[1]), (w[1], w[2]), (w[2], w[0])] {
            *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    let watertight = !tris.is_empty() && edges.values().all(|&c| c == 2);
    if watertight {
        let o = pos[tris[0][0]];
        let vol: f64 = tris.iter().map(|t| {
            let (a, b, c) = (sub(pos[t[0]], o), sub(pos[t[1]], o), sub(pos[t[2]], o));
            let q = cross(b, c);
            (a[0] * q[0] + a[1] * q[1] + a[2] * q[2]) / 6.0
        }).sum::<f64>().abs();
        if vol > 0.0 {
            return (area, true, Some(vol), centroid);
        }
    }
    (area, false, None, centroid)
}

// ---------------------------------------------------------------- build
struct PartIn {
    node: usize,
    material: Option<usize>,
    geom: Geom,
}

/// Game data of the glb at `path`, as asset `asset`.
pub fn prepare(path: &Path, asset: &str) -> Result<Prepared, String> {
    let scene = glb::read(path)?;
    let file = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
    prepare_scene(&scene, asset, &file)
}

/// Game data of a scene read with `glb::read`; `file` is recorded as `source_file`.
pub fn prepare_scene(scene: &Scene, asset: &str, file: &str) -> Result<Prepared, String> {
    let mut parts: Vec<PartIn> = Vec::new();
    let mut part_of: HashMap<(usize, Option<usize>), usize> = HashMap::new();
    for p in scene.prims.iter().filter(|p| !p.geom.idx.is_empty()) {
        let pi = *part_of.entry((p.node, p.material)).or_insert_with(|| {
            parts.push(PartIn { node: p.node, material: p.material, geom: Geom::default() });
            parts.len() - 1
        });
        crate::asset::append(&mut parts[pi].geom, &p.geom);
    }
    if parts.is_empty() {
        return Err(format!("{asset}: the glb has no triangle meshes"));
    }
    let mut per_node: HashMap<usize, usize> = HashMap::new();
    for p in &parts {
        *per_node.entry(p.node).or_insert(0) += 1;
    }

    let mut body_keys: Vec<(String, String)> = Vec::new(); // (key, path)
    let mut part_data = Vec::new();
    let mut chunks: Vec<ChunkData> = Vec::new();
    let mut meshes: Vec<(Geom, usize)> = Vec::new(); // chunk geometry, part
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for (pi, p) in parts.iter().enumerate() {
        let mat = p.material.map(|m| &scene.materials[m]);
        let kind = extra(scene, p.node, p.material, "boom_kind").and_then(text).map(|k| k.to_lowercase()).unwrap_or_else(|| part_kind(mat));
        let d = kind_defaults(&kind);
        let get = |key: &str, default: f64| extra(scene, p.node, p.material, key).and_then(number).unwrap_or(default);
        let density = get("boom_density", d.density).max(0.0);
        let (friction, restitution) = (get("boom_friction", d.friction).max(0.0), get("boom_restitution", d.restitution).clamp(0.0, 1.0));
        let look = mat.map_or_else(default_look, |m| m.look.clone());
        let mut name = node_name(scene, p.node);
        if per_node[&p.node] > 1 {
            name = format!("{name}/{}", mat.and_then(|m| m.name.clone()).unwrap_or_else(|| p.material.map_or("none".into(), |m| format!("material{m}"))));
        }
        part_data.push(PartData {
            name,
            material: mat.and_then(|m| m.name.clone()),
            kind,
            screen: false,
            density,
            friction: round(friction, 4),
            restitution: round(restitution, 4),
            shell_m: d.shell_m,
            color: [0, 1, 2].map(|k| round(linear_to_srgb(look.base_color[k] as f64), 6)),
            roughness: round(look.roughness as f64, 6),
            metallic: round(look.metallic as f64, 6),
        });
        let chain = scene.chain(p.node);
        let (key, path) = match extra(scene, p.node, None, "boom_body").and_then(text) {
            Some(b) => (format!("body:{b}"), b),
            None => {
                let top = *chain.last().unwrap();
                (format!("node:{top}"), node_name(scene, top))
            }
        };
        let body = body_keys.iter().position(|(k, _)| *k == key).unwrap_or_else(|| {
            body_keys.push((key, path));
            body_keys.len() - 1
        });

        let g = &p.geom;
        for i in 0..g.vertex_count() {
            let v = g.vertex(i);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k] as f64);
                hi[k] = hi[k].max(v[k] as f64);
            }
        }
        for faces in components(g) {
            // the component's vertices in index order, renumbered (prepare.py np.unique)
            let mut used: Vec<u32> = faces.iter().flat_map(|&f| g.idx[3 * f..3 * f + 3].iter().copied()).collect();
            used.sort_unstable();
            used.dedup();
            let new_of: HashMap<u32, usize> = used.iter().enumerate().map(|(n, &o)| (o, n)).collect();
            let pos: Vec<[f64; 3]> = used.iter().map(|&i| g.vertex(i as usize).map(|x| x as f64)).collect();
            let tris: Vec<[usize; 3]> = faces.iter().map(|&f| std::array::from_fn(|k| new_of[&g.idx[3 * f + k]])).collect();
            let (area, closed, volume, centroid) = measure_chunk(&pos, &tris);
            let mass = if closed { volume.unwrap_or(0.0) * density } else { area * d.shell_m * density };
            let ci = chunks.len();
            chunks.push(ChunkData {
                node: format!("c{ci}"),
                part: pi,
                body,
                tris: tris.len(),
                area: round(area, 8),
                closed,
                volume: volume.map(|v| round(v, 10)),
                mass: round(mass, 6),
                centroid: round3(centroid, 6),
            });
            let mut cg = Geom::default();
            for &i in &used {
                let i = i as usize;
                cg.pos.extend_from_slice(&g.pos[3 * i..3 * i + 3]);
                cg.nrm.extend_from_slice(&g.nrm[3 * i..3 * i + 3]);
                if g.has_uv() {
                    cg.uv.extend_from_slice(&g.uv[2 * i..2 * i + 2]);
                }
            }
            cg.idx = tris.iter().flatten().map(|&i| i as u32).collect();
            meshes.push((cg, pi));
        }
    }
    let bodies = body_keys.iter().enumerate().map(|(bi, (_, path))| BodyData {
        path: path.clone(),
        chunks: chunks.iter().filter(|c| c.body == bi).map(|c| c.node.clone()).collect(),
    }).collect();
    let mass_kg = round(chunks.iter().map(|c| c.mass).sum(), 3);
    let data = Data {
        version: VERSION,
        source: "glb".into(),
        asset: asset.into(),
        up: "Y".into(),
        size_m: round3([hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], 4),
        bbox: [round3(lo, 6), round3(hi, 6)],
        mass_kg,
        parts: part_data,
        bodies,
        chunks,
        joints: vec![],
        source_file: file.into(),
    };
    let looks: Vec<Look> = parts.iter().map(|p| p.material.map_or_else(default_look, |m| scene.materials[m].look.clone())).collect();
    let glb = write_glb(&meshes, &looks, &scene.textures)?;
    Ok(Prepared { data, glb })
}

/// Look of a primitive without a material: prepare.py's default grey (and asset.rs Part's defaults).
fn default_look() -> Look {
    Look { base_color: [0.5, 0.5, 0.5, 1.0], metallic: 0.0, roughness: 0.5, ..Look::default() }
}

/// One-line summary, as prepare.py prints.
pub fn summary(d: &Data) -> String {
    let closed = d.chunks.iter().filter(|c| c.closed).count();
    let tiny = d.chunks.iter().filter(|c| c.tris < 4).count();
    let tris: usize = d.chunks.iter().map(|c| c.tris).sum();
    format!("{}: {} chunks ({closed} closed, {tiny} with <4 triangles), {} bodies, {} joints, {tris} triangles, {} kg, size {:?} m",
        d.asset, d.chunks.len(), d.bodies.len(), d.joints.len(), d.mass_kg, d.size_m)
}

// ---------------------------------------------------------------- import into data/
/// `boom-sim import`: prepare the glb at `src` and write `data/<name>/boom/{physics.json,pieces.glb}` plus the import
/// marker (`library::IMPORT_MARKER`) that makes the library list it. Refuses unsafe names and folders that hold
/// anything but an earlier import (a downloaded SimReady asset, say).
pub fn import(src: &Path, data: &Path, name: &str) -> Result<Data, String> {
    let reserved = ["CON", "PRN", "AUX", "NUL"].iter().any(|r| name.eq_ignore_ascii_case(r))
        || (name.len() == 4 && ["COM", "LPT"].iter().any(|r| name[..3].eq_ignore_ascii_case(r)) && name.as_bytes()[3].is_ascii_digit());
    if !crate::library::safe_name(name) || reserved {
        return Err(format!("{name:?} is not a safe asset name: use ASCII letters, digits, '_' and '-'"));
    }
    let dir = data.join(name);
    let marker = dir.join(crate::library::IMPORT_MARKER);
    if dir.exists() && !marker.exists() && std::fs::read_dir(&dir).map_or(true, |mut d| d.next().is_some()) {
        return Err(format!("{} already exists and is not an imported asset; choose another name", dir.display()));
    }
    let p = prepare(src, name)?;
    let out = dir.join("boom");
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::create_dir_all(marker.parent().unwrap()).map_err(|e| format!("{}: {e}", dir.display()))?;
    // the marker first: a failed import leaves a Partial asset that can be imported again, not a foreign folder
    let src_abs = std::path::absolute(src).unwrap_or_else(|_| src.to_path_buf());
    let note = json!({"tool": "boom-sim import", "source": src_abs.to_string_lossy(), "version": VERSION});
    std::fs::write(&marker, note.to_string()).map_err(|e| format!("{}: {e}", marker.display()))?;
    let write = |file: &str, bytes: &[u8]| -> Result<(), String> {
        let (path, tmp) = (out.join(file), out.join(format!("{file}.tmp")));
        std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, &path)).map_err(|e| format!("{}: {e}", path.display()))
    };
    write("pieces.glb", &p.glb)?;
    write("physics.json", p.physics_json().as_bytes())?; // after pieces.glb, as prepare.py
    Ok(p.data)
}

// ---------------------------------------------------------------- pieces.glb
struct Bin {
    data: Vec<u8>,
    views: Vec<Value>,
}

impl Bin {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.data.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.data.extend_from_slice(bytes);
        self.views.push(v);
        self.views.len() - 1
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn png(t: &Texture) -> Result<Vec<u8>, String> {
    use image::ImageEncoder;
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out).write_image(&t.rgba8, t.width, t.height, image::ExtendedColorType::Rgba8)
        .map_err(|e| format!("texture {}x{}: {e}", t.width, t.height))?;
    Ok(out)
}

/// pieces.glb: one node `c<i>` per chunk with POSITION, NORMAL and (when the part has them) TEXCOORD_0, and material
/// `p<part>` per part with its PBR factors and embedded base-colour texture (PNG).
fn write_glb(meshes: &[(Geom, usize)], looks: &[Look], textures: &[Texture]) -> Result<Vec<u8>, String> {
    const ARRAY: u32 = 34962;
    const ELEMENTS: u32 = 34963;
    let mut bin = Bin { data: Vec::new(), views: Vec::new() };
    let mut accessors: Vec<Value> = Vec::new();
    let mut acc = |view: usize, ctype: u32, count: usize, ty: &str, minmax: Option<([f32; 3], [f32; 3])>| {
        let mut a = json!({"bufferView": view, "componentType": ctype, "count": count, "type": ty});
        if let Some((lo, hi)) = minmax {
            a["min"] = json!(lo);
            a["max"] = json!(hi);
        }
        accessors.push(a);
        accessors.len() - 1
    };
    // textures the looks use, embedded once each
    let mut images: Vec<Value> = Vec::new();
    let mut tex_out: HashMap<usize, usize> = HashMap::new();
    let mut emissive_strength = false;
    let mut materials: Vec<Value> = Vec::new();
    for (pi, l) in looks.iter().enumerate() {
        let mut pbr = json!({"baseColorFactor": l.base_color, "metallicFactor": l.metallic, "roughnessFactor": l.roughness});
        if let Some(t) = l.texture.filter(|t| *t < textures.len()) {
            let n = tex_out.len();
            let ti = match tex_out.get(&t) {
                Some(&ti) => ti,
                None => {
                    let view = bin.view(&png(&textures[t])?, None);
                    images.push(json!({"bufferView": view, "mimeType": "image/png"}));
                    tex_out.insert(t, n);
                    n
                }
            };
            pbr["baseColorTexture"] = json!({"index": ti});
        }
        let mut m = json!({"name": format!("p{pi}"), "pbrMetallicRoughness": pbr, "doubleSided": l.double_sided});
        let e = l.emissive.iter().copied().fold(0.0f32, f32::max);
        if e > 0.0 {
            if e > 1.0 {
                m["emissiveFactor"] = json!(l.emissive.map(|x| x / e));
                m["extensions"] = json!({"KHR_materials_emissive_strength": {"emissiveStrength": e}});
                emissive_strength = true;
            } else {
                m["emissiveFactor"] = json!(l.emissive);
            }
        }
        match l.alpha {
            AlphaMode::Opaque => {}
            AlphaMode::Mask(c) => {
                m["alphaMode"] = json!("MASK");
                m["alphaCutoff"] = json!(c);
            }
            AlphaMode::Blend => m["alphaMode"] = json!("BLEND"),
        }
        materials.push(m);
    }
    let mut gl_meshes = Vec::new();
    let mut nodes = Vec::new();
    for (ci, (g, part)) in meshes.iter().enumerate() {
        let n = g.vertex_count();
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for i in 0..n {
            let v = g.vertex(i);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        let iv = bin.view(&g.idx.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>(), Some(ELEMENTS));
        let indices = acc(iv, 5125, g.idx.len(), "SCALAR", None);
        let pv = bin.view(&f32_bytes(&g.pos), Some(ARRAY));
        let position = acc(pv, 5126, n, "VEC3", Some((lo, hi)));
        let nv = bin.view(&f32_bytes(&g.nrm), Some(ARRAY));
        let normal = acc(nv, 5126, n, "VEC3", None);
        let mut attributes = json!({"POSITION": position, "NORMAL": normal});
        if g.has_uv() {
            let uv = bin.view(&f32_bytes(&g.uv), Some(ARRAY));
            attributes["TEXCOORD_0"] = json!(acc(uv, 5126, n, "VEC2", None));
        }
        gl_meshes.push(json!({"name": format!("c{ci}"), "primitives": [{"attributes": attributes, "indices": indices, "mode": 4, "material": part}]}));
        nodes.push(json!({"name": format!("c{ci}"), "mesh": ci}));
    }
    while !bin.data.len().is_multiple_of(4) {
        bin.data.push(0);
    }
    let mut root = json!({
        "asset": {"version": "2.0", "generator": "boom-core prepare"},
        "scene": 0,
        "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": bin.views,
        "buffers": [{"byteLength": bin.data.len()}],
    });
    if !images.is_empty() {
        root["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987}]);
        root["images"] = json!(images);
        root["textures"] = json!((0..images.len()).map(|i| json!({"sampler": 0, "source": i})).collect::<Vec<_>>());
    }
    if emissive_strength {
        root["extensionsUsed"] = json!(["KHR_materials_emissive_strength"]);
    }
    let mut js = serde_json::to_vec(&root).map_err(|e| e.to_string())?;
    while !js.len().is_multiple_of(4) {
        js.push(b' ');
    }
    let total = 12 + 8 + js.len() + 8 + bin.data.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(js.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&js);
    out.extend_from_slice(&(bin.data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin.data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_from_material_names() {
        let k = |n: &str| material_kind(Some(n));
        assert_eq!(k("m_opaque__metal__steel_a01").as_deref(), Some("metal"));
        assert_eq!(k("m_trans__glass__clean_a01").as_deref(), Some("glass"));
        assert_eq!(k("m_opaque__steel__brushed").as_deref(), Some("metal"));
        assert_eq!(k("m_opaque__leather__brown").as_deref(), Some("leather"));
        assert_eq!(k("Brushed_Aluminium").as_deref(), Some("metal"));
        assert_eq!(k("WoodPlanks").as_deref(), Some("wood"));
        assert_eq!(k("seat_cloth").as_deref(), Some("fabric"));
        assert_eq!(k("Material.001"), None);
        assert_eq!(material_kind(None), None);
        assert_eq!(kind_defaults("leather"), OTHER_DEFAULTS);
        assert_eq!(kind_defaults("metal").density, 7850.0);
    }

    #[test]
    fn rounding_is_decimal() {
        assert_eq!(round(0.123456789, 6), 0.123457);
        assert_eq!(round(1.2268e-05, 10), 1.2268e-05);
        assert_eq!(round(-0.0000004, 6), -0.0);
    }

    /// A unit cube of 12 triangles with its 8 corners split per face (24 vertices), as exporters write it.
    fn split_cube() -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        for axis in 0..3 {
            for side in [0.0, 1.0] {
                let b = pos.len();
                let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
                for (a, c) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                    let mut p = [0.0; 3];
                    p[axis] = side;
                    p[u] = a;
                    p[v] = c;
                    pos.push(p);
                }
                if side > 0.0 { tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]) } else { tris.extend([[b, b + 2, b + 1], [b, b + 3, b + 2]]) }
            }
        }
        (pos, tris)
    }

    #[test]
    fn a_split_cube_is_closed_and_an_open_box_is_not() {
        let (pos, tris) = split_cube();
        let (area, closed, vol, c) = measure_chunk(&pos, &tris);
        assert!((area - 6.0).abs() < 1e-12 && closed && (vol.unwrap() - 1.0).abs() < 1e-12);
        assert!(c.iter().all(|x| (x - 0.5).abs() < 1e-12), "centroid: {c:?}");
        let (_, closed, vol, _) = measure_chunk(&pos, &tris[..10]);
        assert!(!closed && vol.is_none());
    }

    #[test]
    fn components_merge_close_vertices_only() {
        // two triangles sharing an edge up to 1e-7, and a third one apart
        let g = Geom {
            pos: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1e-7, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 5.0, 1.0, 0.0],
            nrm: vec![0.0; 27],
            idx: vec![6, 7, 8, 0, 1, 2, 3, 5, 4],
            ..Default::default()
        };
        assert_eq!(components(&g), vec![vec![0], vec![1, 2]]);
    }

    #[test]
    fn part_colours_are_srgb() {
        // glTF holds linear light; physics.json the sRGB colour (prepare.py's GLASS_LOOK and default colours round-trip)
        assert_eq!(linear_to_srgb(0.0), 0.0);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-12);
        assert!((linear_to_srgb(0.214_041) - 0.5).abs() < 1e-5);
        assert!((linear_to_srgb(0.002_322) - 0.03).abs() < 1e-5); // 0.03 / 12.92 (the linear segment)
    }
}
