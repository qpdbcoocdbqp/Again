//! Headless simulation for the Blender version of the game (app/boom/blendgame): the same `boom_core::sim::Sim` the
//! native game runs, driven from the command line, with its results written to files Blender turns into keyframes.
//!
//!     boom-sim levels <levels.yaml>          the levels as JSON on stdout (Blender's Python has no YAML reader)
//!     boom-sim run <data dir> <out dir>      scene JSON (scene.js format) on stdin
//!
//! `run` settles the scene; with charges it then detonates and runs the explosion to its end. It writes to <out dir>:
//!     result.json     objects, bodies (in frame order), pieces, final centre of mass and mass of every body, blasts
//!     frames.bin      f32 LE, steps x bodies x 7 (x y z qx qy qz qw, Y-up): one pose per body per step (DT apart);
//!                     without charges a single step, the settled poses
//!     fragments.bin   f32 LE positions then normals of every fragment (pieces a chunk broke into), see `fragment`
//!     indices.bin     u32 LE triangle indices of the fragments
//! Errors go to stderr with exit code 1; a request the engine would panic on (unknown asset or chunk) is rejected first.
use boom_core::asset::Asset;
use boom_core::sim::{Phase, Scene, Sim, DT};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(String::as_str) {
        Some("levels") if args.len() == 3 => levels(Path::new(&args[2])),
        Some("run") if args.len() == 4 => run(Path::new(&args[2]), Path::new(&args[3])),
        _ => Err("usage: boom-sim levels <levels.yaml> | boom-sim run <data dir> <out dir> < scene.json".into()),
    };
    if let Err(e) = r {
        eprintln!("boom-sim: {e}");
        std::process::exit(1);
    }
}

fn levels(path: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: Value = serde_norway::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("{v}");
    Ok(())
}

fn run(data: &Path, out: &Path) -> Result<(), String> {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).map_err(|e| e.to_string())?;
    let scene: Scene = serde_json::from_str(&text).map_err(|e| format!("scene: {e}"))?;
    let mut assets = HashMap::new();
    for o in &scene.objects {
        if !assets.contains_key(&o.asset) {
            assets.insert(o.asset.clone(), Asset::load(&data.join(&o.asset))?);
        }
    }
    let mut sim = Sim::new(&scene, &assets);
    for ch in &scene.charges {
        let id = format!("{}/{}", ch.object, ch.chunk);
        if !sim.pieces.values().any(|p| p.id == id) {
            return Err(format!("charge on unknown chunk {id}"));
        }
    }
    let blasts: Vec<Value> = scene.charges.iter().map(|ch| {
        let id = format!("{}/{}", ch.object, ch.chunk);
        let pc = sim.pieces.values().find(|p| p.id == id).unwrap();
        let pose = sim.world.bodies[sim.bodies[pc.body].rb].position();
        let p = pose.transform_point(boom_core::Vector::new(ch.point[0], ch.point[1], ch.point[2]));
        json!({"p": [p.x, p.y, p.z], "yield": ch.yld, "type": ch.kind})
    }).collect();
    if scene.charges.is_empty() {
        record_now(&mut sim);
    } else {
        sim.detonate(&scene.charges);
        while sim.phase == Phase::Live {
            sim.tick();
        }
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    write(out, &sim, &scene, &assets, blasts)
}

/// The settled poses as the only frame (detonate() records the first frame itself).
fn record_now(sim: &mut Sim) {
    let f = sim.order.iter().map(|&i| {
        let b = &sim.world.bodies[sim.bodies[i].rb];
        let (t, q) = (b.translation(), b.rotation());
        [t.x, t.y, t.z, q.x, q.y, q.z, q.w]
    }).collect();
    sim.frames.push(f);
}

fn write(out: &Path, sim: &Sim, scene: &Scene, assets: &HashMap<String, Asset>, blasts: Vec<Value>) -> Result<(), String> {
    let object_id = |oi: usize| sim.objects[oi].0.clone();
    let body_path = |oi: usize, chunk: &str| -> String {
        let ph = &assets[&sim.objects[oi].1].physics;
        ph.chunks.iter().find(|c| c.node == chunk).map(|c| ph.bodies[c.body].path.clone()).unwrap_or_default()
    };
    let (mut floats, mut ints): (Vec<f32>, Vec<u32>) = (vec![], vec![]);
    let mut pieces: Vec<_> = sim.pieces.values().collect();
    pieces.sort_by(|a, b| a.id.cmp(&b.id));
    let pieces_json: Vec<Value> = pieces.iter().map(|p| {
        let whole = p.id == format!("{}/{}", object_id(p.object), p.chunk);
        // a fragment's mesh is new (fracture.rs); a whole chunk keeps the one of pieces.glb
        let fragment = if whole { Value::Null } else {
            let (pos, n) = (floats.len(), p.geom.vertex_count());
            floats.extend(&p.geom.pos);
            floats.extend(&p.geom.nrm);
            let idx = ints.len();
            ints.extend(&p.geom.idx);
            json!({"pos": pos, "vertices": n, "idx": idx, "indices": p.geom.idx.len()})
        };
        json!({"id": p.id, "object": object_id(p.object), "chunk": p.chunk, "part": p.part, "kind": p.kind,
               "mass": p.mass, "fragment": fragment})
    }).collect();
    let bodies: Vec<Value> = sim.order.iter().map(|&i| {
        let w = &sim.bodies[i];
        let mut ids: Vec<&Piece> = w.pieces.iter().map(|h| &sim.pieces[h]).collect();
        ids.sort_by(|a, b| a.id.cmp(&b.id));
        let rb = &sim.world.bodies[w.rb];
        let com = rb.center_of_mass();
        json!({"key": ids[0].id, "object": object_id(w.object), "path": body_path(w.object, &ids[0].chunk),
               "pieces": ids.iter().map(|p| &p.id).collect::<Vec<_>>(), "mass": ids.iter().map(|p| p.mass).sum::<f32>(),
               "com": [com.x, com.y, com.z]})
    }).collect();
    let result = json!({
        "seed": scene.seed, "dt": DT, "settle_steps": sim.settle_steps, "steps": sim.frames.len(),
        "detonated": !scene.charges.is_empty(), "peak_kinetic_J": sim.peak_ke,
        "objects": sim.objects.iter().map(|(id, asset, origin)| json!({"id": id, "asset": asset, "origin": origin})).collect::<Vec<_>>(),
        "bodies": bodies, "pieces": pieces_json, "blasts": blasts,
    });
    let frames: Vec<f32> = sim.frames.iter().flatten().flatten().copied().collect();
    save(&out.join("frames.bin"), &frames.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
    save(&out.join("fragments.bin"), &floats.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
    save(&out.join("indices.bin"), &ints.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
    save(&out.join("result.json"), result.to_string().as_bytes()) // last: its presence marks a complete run
}

use boom_core::sim::Piece;

fn save(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))
}
