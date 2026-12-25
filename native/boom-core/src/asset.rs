//! Asset data: `boom/physics.json` + `boom/pieces.glb` (one mesh node per chunk), as the former web game loaded them.
//! pieces.glb is read with `glb::read`: node transforms are applied, and each chunk keeps
//! its material (`Chunk::look`), UVs (`Geom::uv`) and base-colour texture (`Asset::textures`).
use crate::glb::{self, Look, Texture};
use crate::geom::{hull_points, measure, Geom, Measure, MIN_COLLIDER_THICKNESS};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct Part {
    pub name: String,
    pub kind: String,
    pub friction: f32,
    pub restitution: f32,
    pub shell_m: f32,
    #[serde(default = "grey")]
    pub color: [f32; 3],
    #[serde(default = "half")]
    pub roughness: f32,
    #[serde(default)]
    pub metallic: f32,
}
fn grey() -> [f32; 3] {
    [0.5, 0.5, 0.5]
}
fn half() -> f32 {
    0.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct BodyRec {
    pub path: String,
    pub chunks: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChunkRec {
    pub node: String,
    pub part: usize,
    pub body: usize,
    pub mass: f32,
    pub closed: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Drive {
    pub damping: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JointRec {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub body0: i64,
    pub body1: i64,
    pub anchor: [f32; 3],
    #[serde(default)]
    pub axis: Option<[f32; 3]>,
    #[serde(default)]
    pub limits: Option<[f32; 2]>,
    #[serde(default)]
    pub drive: Option<Drive>,
}

/// The first physics.json version of app/boom/prepare.py whose pieces.glb looks are drawable: linear colours and the
/// game's glass look. Older prepare.py output (sRGB colours as linear factors, glass as plain colour) is drawn from its
/// parts instead.
pub const LOOKS_VERSION: u32 = 3;

#[derive(Debug, Clone, Deserialize)]
pub struct Physics {
    /// Format version (0: none written).
    #[serde(default)]
    pub version: u32,
    /// What it was made from; boom-core's prepare (`boom-sim import`) writes it, prepare.py does not.
    #[serde(default)]
    pub source: Option<String>,
    pub bbox: [[f32; 3]; 2],
    pub parts: Vec<Part>,
    pub bodies: Vec<BodyRec>,
    pub chunks: Vec<ChunkRec>,
    pub joints: Vec<JointRec>,
}

impl Physics {
    /// Whether the looks of its pieces.glb are drawn (`Chunk::look`): made by boom-core from a glb, or by prepare.py
    /// from `LOOKS_VERSION` on.
    pub fn looks_drawable(&self) -> bool {
        self.source.is_some() || self.version >= LOOKS_VERSION
    }
}

/// One chunk: its record, geometry in the asset frame, measures and collider points.
pub struct Chunk {
    pub rec: ChunkRec,
    pub geom: Geom,
    pub m: Measure,
    pub hull: Vec<[f32; 3]>,
    /// The chunk's glTF material in pieces.glb (`None`: it has none); its texture indexes `Asset::textures`.
    pub look: Option<Look>,
}

pub struct Asset {
    pub name: String,
    pub physics: Physics,
    pub chunks: HashMap<String, Chunk>,
    /// Which colliders of each body are covered (see `cover`), worked out when first asked for.
    pub covered: std::sync::Mutex<HashMap<usize, Vec<bool>>>,
    /// Base-colour textures of the chunks' looks (`Look::texture`), decoded to RGBA8.
    pub textures: Vec<Texture>,
}

/// Append `b` to `a`. UVs stay per vertex: when only one side has them, the other side's vertices get (0, 0). So do
/// the cap flags per triangle: a side without them has none.
pub(crate) fn append(a: &mut Geom, b: &Geom) {
    let (na, base) = (a.vertex_count(), a.vertex_count() as u32);
    if b.has_uv() && !a.has_uv() {
        a.uv = vec![0.0; 2 * na];
    }
    if !a.inner.is_empty() || !b.inner.is_empty() {
        let (ta, tb) = (a.idx.len() / 3, b.idx.len() / 3);
        a.inner.resize(ta, false);
        a.inner.extend((0..tb).map(|t| b.is_inner(t)));
    }
    a.pos.extend_from_slice(&b.pos);
    a.nrm.extend_from_slice(&b.nrm);
    a.idx.extend(b.idx.iter().map(|i| i + base));
    if b.has_uv() {
        a.uv.extend_from_slice(&b.uv);
    } else if a.has_uv() {
        a.uv.resize(2 * a.vertex_count(), 0.0);
    }
}

impl Asset {
    /// `dir` is `data/<asset>`.
    pub fn load(dir: &Path) -> Result<Asset, String> {
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        let text = std::fs::read_to_string(dir.join("boom/physics.json")).map_err(|e| format!("{name}: {e}"))?;
        let physics: Physics = serde_json::from_str(&text).map_err(|e| format!("{name}: physics.json: {e}"))?;
        let scene = glb::read(&dir.join("boom/pieces.glb")).map_err(|e| format!("{name}: pieces.glb: {e}"))?;
        // world-space geometry of each named mesh node (today's pieces.glb nodes have identity transforms); a node's
        // primitives are concatenated and its look is that of the first primitive with a material
        let mut meshes: HashMap<String, (Geom, Option<Look>)> = HashMap::new();
        let mut by_node: Vec<(usize, Geom, Option<Look>)> = Vec::new();
        for p in &scene.prims {
            if by_node.last().is_none_or(|(n, _, _)| *n != p.node) {
                by_node.push((p.node, Geom::default(), None));
            }
            let (_, g, look) = by_node.last_mut().unwrap();
            if look.is_none() {
                *look = p.material.map(|m| scene.materials[m].look.clone());
            }
            append(g, &p.geom);
        }
        for (n, g, look) in by_node {
            if let Some(nm) = &scene.nodes[n].name {
                meshes.insert(nm.clone(), (g, look));
            }
        }
        let looks = physics.looks_drawable();
        let mut chunks = HashMap::new();
        for rec in &physics.chunks {
            let (geom, look) = meshes.remove(&rec.node).ok_or_else(|| format!("{name}: chunk {} is missing from pieces.glb", rec.node))?;
            let m = measure(&geom);
            let part = &physics.parts[rec.part];
            let hull = hull_points(&geom, &m, part.shell_m.max(MIN_COLLIDER_THICKNESS));
            let look = look.filter(|_| looks);
            chunks.insert(rec.node.clone(), Chunk { rec: rec.clone(), geom, m, hull, look });
        }
        Ok(Asset { name, physics, chunks, covered: Default::default(), textures: scene.textures })
    }
}
