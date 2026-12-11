//! Asset data: `boom/physics.json` + `boom/pieces.glb` (one mesh node per chunk), as the web game loads them
//! (app/boom/web/assets.js).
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

#[derive(Debug, Clone, Deserialize)]
pub struct Physics {
    pub bbox: [[f32; 3]; 2],
    pub parts: Vec<Part>,
    pub bodies: Vec<BodyRec>,
    pub chunks: Vec<ChunkRec>,
    pub joints: Vec<JointRec>,
}

/// One chunk: its record, geometry in the asset frame, measures and collider points.
pub struct Chunk {
    pub rec: ChunkRec,
    pub geom: Geom,
    pub m: Measure,
    pub hull: Vec<[f32; 3]>,
}

pub struct Asset {
    pub name: String,
    pub physics: Physics,
    pub chunks: HashMap<String, Chunk>,
    /// Which colliders of each body are covered (see `cover`), worked out when first asked for.
    pub covered: std::sync::Mutex<HashMap<usize, Vec<bool>>>,
}

impl Asset {
    /// `dir` is `data/<asset>`.
    pub fn load(dir: &Path) -> Result<Asset, String> {
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("?").to_string();
        let text = std::fs::read_to_string(dir.join("boom/physics.json")).map_err(|e| format!("{name}: {e}"))?;
        let physics: Physics = serde_json::from_str(&text).map_err(|e| format!("{name}: physics.json: {e}"))?;
        let (doc, buffers, _) = gltf::import(dir.join("boom/pieces.glb")).map_err(|e| format!("{name}: pieces.glb: {e}"))?;
        // mesh-local vertex positions, like three.js geometry attributes (node transforms are not applied)
        let mut meshes: HashMap<String, Geom> = HashMap::new();
        for node in doc.nodes() {
            let (Some(mesh), Some(nm)) = (node.mesh(), node.name()) else { continue };
            let mut g = Geom::default();
            for prim in mesh.primitives() {
                let r = prim.reader(|b| Some(&buffers[b.index()]));
                let base = (g.pos.len() / 3) as u32;
                let pos: Vec<[f32; 3]> = r.read_positions().map(|p| p.collect()).unwrap_or_default();
                let nrm: Vec<[f32; 3]> = r.read_normals().map(|n| n.collect()).unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; pos.len()]);
                let idx: Vec<u32> = match r.read_indices() {
                    Some(i) => i.into_u32().map(|i| i + base).collect(),
                    None => (0..pos.len() as u32).map(|i| i + base).collect(),
                };
                g.pos.extend(pos.iter().flatten());
                g.nrm.extend(nrm.iter().flatten());
                g.idx.extend(idx);
            }
            meshes.insert(nm.to_string(), g);
        }
        let mut chunks = HashMap::new();
        for rec in &physics.chunks {
            let geom = meshes.remove(&rec.node).ok_or_else(|| format!("{name}: chunk {} is missing from pieces.glb", rec.node))?;
            let m = measure(&geom);
            let part = &physics.parts[rec.part];
            let hull = hull_points(&geom, &m, part.shell_m.max(MIN_COLLIDER_THICKNESS));
            chunks.insert(rec.node.clone(), Chunk { rec: rec.clone(), geom, m, hull });
        }
        Ok(Asset { name, physics, chunks, covered: Default::default() })
    }
}
