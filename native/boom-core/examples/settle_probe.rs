use boom_core::asset::Asset;
use boom_core::moves::Mover;
use boom_core::sim::{Scene, Sim};
use boom_core::{Rotation, Vector};
use std::collections::HashMap;
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let load = |n: &str| -> Scene { serde_json::from_str(&std::fs::read_to_string(root.join("scenes").join(n)).unwrap()).unwrap() };
    let mut assets = HashMap::new();
    for n in ["stack4.json", "apart4.json", "perf_c.json"] {
        for o in load(n).objects {
            assets.entry(o.asset.clone()).or_insert_with(|| Asset::load(&root.join("../../data").join(&o.asset)).unwrap());
        }
    }
    let run = |label: &str, s: &Scene| {
        // best of 3: the wall time of one settle varies with the machine's load
        let mut best = f64::MAX;
        let mut sim = None;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            sim = Some(Sim::new(s, &assets));
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        let sim = sim.unwrap();
        let ys: Vec<String> = sim.object_min_y().iter().map(|(_, y)| format!("{y:.3}")).collect();
        println!("{label:<18} {:>4} steps {best:>7.0} ms  lowest {}", sim.settle_steps, ys.join(" "));
        sim
    };
    for n in ["apart4.json", "perf_c.json"] {
        run(n, &load(n));
    }
    let mut scene = load("stack4.json");
    let sim = run("stack4.json", &scene);
    let m = Mover { sim: &sim, scene: &scene, assets: &assets };
    let rest = m.rest_poses();
    let tipped = m.apply_move(&m.plan_stack(0, Rotation::from_axis_angle(Vector::X, std::f32::consts::FRAC_PI_2), m.frame_of(0).centre + Vector::new(2.0, 0.0, 0.0), None));
    for (o, p) in scene.objects.iter_mut().zip(rest) {
        o.pose = p;
    }
    let mut s = scene.clone();
    s.objects.remove(0);
    run("bottom removed", &s);
    let mut s = scene.clone();
    for (o, p) in s.objects.iter_mut().zip(tipped) {
        o.pose = p;
    }
    run("bottom tipped", &s);
}
