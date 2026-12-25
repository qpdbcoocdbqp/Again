//! The Move tool's rules (`boom_core::moves`, as boom-app's movetool.rs applies them) and the explosion from a settled
//! scene, on the real assets in data/ (see `boom_core::testdata`).
use boom_core::asset::Asset;
use boom_core::moves::{next_id, Mover};
use boom_core::sim::{Object, Phase, Pose3, Scene, Sim};
use boom_core::{Rotation, Vector};
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::path::Path;

fn assets(data: &Path) -> HashMap<String, Asset> {
    ["monitor_c01", "misc_pole_bamboo_a01"].iter()
        .map(|n| (n.to_string(), Asset::load(&data.join(n)).unwrap()))
        .collect()
}

/// The world for `scene`, settled or as it rests, with the poses its objects came to rest in written back (what the
/// game holds after a rebuild).
fn world(mut scene: Scene, settle: bool, assets: &HashMap<String, Asset>) -> (Scene, Sim) {
    let sim = if settle { Sim::new(&scene, assets) } else { Sim::new_at_rest(&scene, assets) };
    let poses = Mover { sim: &sim, scene: &scene, assets }.rest_poses();
    for (o, p) in scene.objects.iter_mut().zip(poses) {
        o.pose = p;
    }
    (scene, sim)
}

fn monitor() -> Scene {
    serde_json::from_value(serde_json::json!({"seed": 7, "objects": [{"id": "obj1", "asset": "monitor_c01", "pose": {"pos": [0.0, 0.0, 0.0]}}]})).unwrap()
}

/// The scene after the move `m` plans (movetool.rs `commit_with`), and whether rebuilding it must settle.
fn committed(m: &Mover, mv: &boom_core::moves::Move) -> (Scene, bool) {
    let mut scene = m.scene.clone();
    for (o, p) in scene.objects.iter_mut().zip(m.apply_move(mv)) {
        o.pose = p;
    }
    (scene, mv.drops)
}

#[test]
fn turn_turns_by_90_degrees_on_the_floor() {
    let Some(data) = boom_core::testdata::data_dir(&["monitor_c01", "misc_pole_bamboo_a01"]) else { return };
    let assets = assets(&data);
    let (scene, sim) = world(monitor(), true, &assets);
    let m = Mover { sim: &sim, scene: &scene, assets: &assets };
    let yaw0 = scene.objects[0].pose.yaw;
    let mv = m.plan_stack(0, Rotation::from_axis_angle(m.turn_axis(0), FRAC_PI_2), m.frame_of(0).centre, None);
    let (turned, settle) = committed(&m, &mv);
    let p = &turned.objects[0].pose;
    let d = (p.yaw - yaw0 - 90.0).rem_euclid(360.0);
    assert!(d.min(360.0 - d) < 1.0, "yaw {yaw0} -> {}", p.yaw);
    assert_eq!(p.pos[1], 0.0, "on the floor: {p:?}");
    assert_eq!(p.mount, None);
    assert!(!settle, "a turn in place drops nothing");
    let (scene2, sim2) = world(turned, settle, &assets);
    let b = Mover { sim: &sim2, scene: &scene2, assets: &assets }.world_box(0);
    assert!(b.lo.y.abs() < 0.02, "resting on the floor: {b:?}");
}

#[test]
fn add_then_drag_the_pole() {
    let Some(data) = boom_core::testdata::data_dir(&["monitor_c01", "misc_pole_bamboo_a01"]) else { return };
    let assets = assets(&data);
    let (scene, sim) = world(monitor(), true, &assets);
    // add: a free floor spot, the next id, then the scene settles (the new object drops)
    let m = Mover { sim: &sim, scene: &scene, assets: &assets };
    let pos = m.free_spot(&assets["misc_pole_bamboo_a01"].physics.bbox).expect("room for the pole");
    let id = next_id(&scene);
    let mut with_pole = scene.clone();
    with_pole.objects.push(Object { id: id.clone(), asset: "misc_pole_bamboo_a01".into(), pose: Pose3 { pos, mount: None, yaw: 0.0, rot: None } });
    let (scene, sim) = world(with_pole, true, &assets);
    assert_eq!(scene.objects.len(), 2);
    assert_eq!(scene.objects[1].id, id);

    // drag the pole 1 m in x, away from the monitor: the plan moves it there and nothing else, not onto anything
    let m = Mover { sim: &sim, scene: &scene, assets: &assets };
    let (c, mon) = (m.frame_of(1).centre, m.frame_of(0).centre);
    let sx = if c.x >= mon.x { 1.0 } else { -1.0 };
    let mv = m.plan_stack(1, Rotation::IDENTITY, c + Vector::new(sx, 0.0, 0.0), None);
    assert_eq!(mv.poses.len(), 1, "only the pole moves: {:?}", mv.poses);
    let (k, pose) = &mv.poses[0];
    assert_eq!(*k, 1);
    let to = boom_core::moves::centre_of(&assets["misc_pole_bamboo_a01"].physics.bbox, pose);
    assert!((to.x - c.x - sx).abs() < 1e-3 && (to.z - c.z).abs() < 1e-3 && (to.y - c.y).abs() < 0.05, "{c:?} -> {to:?}");
    assert!(pose.pos[1] == 0.0 && pose.mount.is_none(), "not stacked: {pose:?}");

    // commit: rebuilt, the pole rests where the plan put it
    let (moved, settle) = committed(&m, &mv);
    let (scene2, sim2) = world(moved, settle, &assets);
    let now = Mover { sim: &sim2, scene: &scene2, assets: &assets }.frame_of(1).centre;
    assert!((now.x - to.x).abs() < 0.05 && (now.z - to.z).abs() < 0.05, "committed at {now:?}, planned {to:?}");
}

#[test]
fn detonation_repeats_exactly_from_the_settled_scene() {
    let Some(data) = boom_core::testdata::data_dir(&["monitor_c01", "misc_pole_bamboo_a01"]) else { return };
    let assets = assets(&data);
    let (_, settled) = world(monitor(), true, &assets);
    let before = settled.pose_hash();
    let ch = settled.charge_at("obj1", "c0", "blast", 0.5);
    // the explosion runs on a copy of the settled world (the game's Again / New seed)
    let run = |seed: u32| {
        let mut sim = settled.snapshot();
        sim.reseed(seed);
        sim.detonate(std::slice::from_ref(&ch));
        while sim.phase == Phase::Live {
            sim.tick();
        }
        // c0 is a closed chunk: its fragments are closed solids, with cap faces
        let caps: Vec<usize> = sim.pieces.values().filter(|p| p.id.starts_with("obj1/c0.")).map(|p| p.geom.inner.iter().filter(|&&f| f).count()).collect();
        assert!(!caps.is_empty() && caps.iter().all(|&n| n > 0), "fragments of c0 have caps: {caps:?}");
        (sim.frames.clone(), sim.pose_hash(), sim.pieces.len())
    };
    let (a, b, c) = (run(1), run(1), run(2));
    assert!(a == b, "same seed and charge: the same recording");
    assert!(a.0 != c.0, "another seed: another recording");
    assert_eq!(settled.pose_hash(), before, "the settled world is untouched");
}
