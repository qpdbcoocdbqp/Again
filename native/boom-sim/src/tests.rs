//! `boom-sim import` of the Blender fixture scene, then played by the engine.
use super::*;
use boom_core::asset::Asset;
use boom_core::sim::{Phase, Scene, Sim};
use std::collections::HashMap;

#[test]
fn an_imported_blender_glb_plays() {
    // `boom-sim import` of the Blender fixture scene into a fresh data dir, then a scene with it, detonated once
    let data = std::env::temp_dir().join(format!("boom-sim-import-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&data);
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../boom-core/tests/fixtures/scene.glb");
    let args: Vec<String> = [src.to_str().unwrap(), "--name", "blender_scene", "--data", data.to_str().unwrap()].map(String::from).to_vec();
    let (file, name, dir) = import_args(&args).unwrap();
    let line = import(&file, &name, &dir).unwrap();
    assert!(line.starts_with("blender_scene: 8 chunks (7 closed, 1 with <4 triangles), 5 bodies, 0 joints"), "{line}");
    assert!(import_args(&args[..1]).unwrap_err().contains("--name"));
    assert!(import(&file, "../evil", &dir).unwrap_err().contains("safe"));
    assert_eq!(boom_core::library::local_assets(&data), vec![("blender_scene".to_string(), boom_core::library::Local::Ready)]);

    let asset = Asset::load(&data.join("blender_scene")).unwrap();
    let crate_chunk = asset.physics.chunks.iter().find(|c| asset.physics.parts[c.part].name == "Crate").unwrap().node.clone();
    let assets = HashMap::from([("blender_scene".to_string(), asset)]);
    let scene: Scene = serde_json::from_value(serde_json::json!({"seed": 3,
        "objects": [{"id": "o1", "asset": "blender_scene", "pose": {"pos": [0.0, 0.0, 0.0]}}]})).unwrap();
    let mut sim = Sim::new(&scene, &assets);
    let bodies0 = sim.alive_bodies();
    assert_eq!(bodies0, 5);
    let ch = sim.charge_at("o1", &crate_chunk, "blast", 1.0);
    sim.detonate(&[ch]);
    while sim.phase == Phase::Live {
        sim.tick();
    }
    let bodies = sim.alive_bodies();
    println!("imported scene: {} steps, {bodies0} -> {bodies} bodies", sim.frames.len());
    assert!(sim.frames.len() > 10);
    assert!(bodies > bodies0, "the blast broke something off: {bodies0} -> {bodies} bodies");
    std::fs::remove_dir_all(&data).ok();
}
