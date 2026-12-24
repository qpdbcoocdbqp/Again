//! Fracture on real assets (data/ of this checkout, or of the main checkout when this is a git worktree; skipped
//! when absent): every closed chunk breaks into closed solids that keep its volume, and the timings of one
//! detonation and of fracturing every closed chunk (with and without cap faces).
use boom_core::asset::Asset;
use boom_core::fracture::{fracture, rng_for};
use boom_core::geom::Geom;
use boom_core::sim::{Object, Phase, Pose3, Scene, Sim};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

fn data_dir() -> Option<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut cands = vec![root.join("data")];
    if let Ok(s) = std::fs::read_to_string(root.join(".git"))
        && let Some(gitdir) = s.trim().strip_prefix("gitdir:")
    {
        let g = PathBuf::from(gitdir.trim());
        if let Some(main_git) = g.ancestors().find(|a| a.file_name().is_some_and(|n| n == ".git")) {
            cands.push(main_git.parent().unwrap().join("data"));
        }
    }
    cands.into_iter().find(|d| d.join("monitor_c01/boom/physics.json").is_file())
}

/// Volume of a closed mesh, about `o` (near the mesh: far from it, float noise at the seams adds up).
fn volume(g: &Geom, o: [f32; 3]) -> f64 {
    g.idx.chunks_exact(3).map(|t| {
        let [a, b, c] = [0, 1, 2].map(|i| { let p = g.vertex(t[i] as usize); [0, 1, 2].map(|k| p[k] as f64 - o[k] as f64) });
        (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    }).sum()
}

/// Edges used other than by exactly one triangle each way, after merging points within `eps` of each other
/// (transitively) and dropping the triangles that collapse: none for a watertight, consistently oriented mesh.
fn open_edges(g: &Geom, eps: f32) -> usize {
    let n = g.vertex_count();
    let mut rep: Vec<usize> = (0..n).collect();
    fn find(rep: &mut [usize], mut i: usize) -> usize {
        while rep[i] != i {
            rep[i] = rep[rep[i]];
            i = rep[i];
        }
        i
    }
    let mut cells: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for i in 0..n {
        let p = g.vertex(i);
        let k = p.map(|x| (x / eps).floor() as i64);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &j in cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]).into_iter().flatten() {
                        let q = g.vertex(j);
                        if (0..3).all(|c| (p[c] - q[c]).abs() <= eps) {
                            let (a, b) = (find(&mut rep, i), find(&mut rep, j));
                            rep[a.max(b)] = a.min(b);
                        }
                    }
                }
            }
        }
        cells.entry(k).or_default().push(i);
    }
    let rep: Vec<usize> = (0..n).map(|i| find(&mut rep, i)).collect();
    let mut edges: HashMap<(usize, usize), i64> = HashMap::new();
    for t in g.idx.chunks_exact(3) {
        let v = [0, 1, 2].map(|i| rep[t[i] as usize]);
        if v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
            continue;
        }
        for i in 0..3 {
            let (a, b) = (v[i], v[(i + 1) % 3]);
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { 1 << 20 };
        }
    }
    edges.values().filter(|&&n| n != 1 + (1 << 20)).count()
}

fn frames_hash(sim: &Sim) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for f in &sim.frames {
        for p in f {
            for x in p {
                h ^= x.to_bits() as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

#[test]
fn detonation_timings_on_real_assets() {
    let Some(data) = data_dir() else {
        println!("skipped: no data/");
        return;
    };
    for name in ["monitor_c01", "misc_pole_bamboo_a01", "chair_hospital_a01"] {
        let dir = data.join(name);
        if !dir.join("boom/physics.json").is_file() {
            println!("{name}: missing, skipped");
            continue;
        }
        let t = Instant::now();
        let a = Asset::load(&dir).unwrap();
        let load = t.elapsed();
        // the heaviest closed chunk
        let chunk = a.physics.chunks.iter().filter(|c| c.closed).max_by(|x, y| x.mass.partial_cmp(&y.mass).unwrap()).unwrap().node.clone();
        let tris = a.chunks[&chunk].geom.idx.len() / 3;
        let mut assets = HashMap::new();
        assets.insert(name.to_string(), a);
        let scene = Scene { seed: 7, charges: vec![], objects: vec![Object { id: "o".into(), asset: name.into(),
            pose: Pose3 { pos: [0.0, 0.0, 0.0], mount: None, yaw: 0.0, rot: None } }], room: None, skip_covered: false, weather: Default::default() };
        let settled = Sim::new(&scene, &assets);
        let ch = settled.charge_at("o", &chunk, "blast", 1.0);
        let mut runs = vec![];
        for _ in 0..2 {
            let mut sim = settled.snapshot();
            sim.reseed(1);
            let t = Instant::now();
            sim.detonate(std::slice::from_ref(&ch));
            let det = t.elapsed();
            let t = Instant::now();
            while sim.phase == Phase::Live {
                sim.tick();
            }
            runs.push((det, t.elapsed(), sim.frames.len(), sim.alive_bodies(), frames_hash(&sim)));
        }
        assert_eq!(runs[0].4, runs[1].4, "{name}: same seed, same frames");
        let (det, live, steps, bodies, hash) = runs[1];
        println!("{name}: load {load:.2?}, charge on {chunk} ({tris} tris): detonate {det:.2?}, live {live:.2?} ({steps} steps, {bodies} bodies), frames hash {hash:016x}");
        // fracture of every closed chunk into 10, as shells (as before) and as closed solids
        let a = &assets[name];
        let mut nodes: Vec<&String> = a.chunks.keys().filter(|n| a.chunks[*n].rec.closed).collect();
        nodes.sort();
        for closed in [false, true] {
            let t = Instant::now();
            let mut pieces = 0;
            for n in &nodes {
                let c = &a.chunks[*n];
                pieces += fracture(&c.geom, c.m.centroid, 10, closed, &mut rng_for(5, n)).len();
            }
            println!("{name}: fracture of {} closed chunks into 10, {}: {:.2?} ({pieces} pieces)", nodes.len(),
                if closed { "capped" } else { "shells" }, t.elapsed());
        }
        // every piece of a closed chunk is watertight and together they keep its volume. Points are merged within
        // 1e-5; the chair has parts 0.5 mm thin, cut into slivers a few microns wide, which merging that coarse folds
        // into non-manifold edges: there a piece counts as watertight when it is at a finer scale, down to 1e-7
        // (the float noise at the seams; a real gap would show at every scale below its size)
        let (mut pieces, mut open, mut finer, mut worst, mut caps) = (0, 0, 0, 0.0f64, 0);
        for n in &nodes {
            let c = &a.chunks[*n];
            let v0 = volume(&c.geom, c.m.centroid);
            let frags = fracture(&c.geom, c.m.centroid, 10, true, &mut rng_for(5, n));
            if frags.len() < 2 {
                continue;
            }
            let mut v = 0.0;
            for (g, _) in &frags {
                assert_eq!((g.inner.len(), g.uv.len() / 2, g.nrm.len()), (g.idx.len() / 3, if c.geom.has_uv() { g.vertex_count() } else { 0 }, g.pos.len()), "{name} {n}");
                caps += g.inner.iter().filter(|&&b| b).count();
                let e = open_edges(g, 1e-5);
                if e > 0 {
                    if [3e-6, 1e-6, 3e-7, 1e-7].iter().any(|&eps| open_edges(g, eps) == 0) {
                        finer += 1;
                    } else {
                        open += 1;
                        println!("{name} {n}: a piece has {e} open edges");
                    }
                }
                v += volume(g, c.m.centroid);
            }
            pieces += frags.len();
            worst = worst.max((v - v0).abs() / v0);
        }
        println!("{name}: {pieces} pieces of {} closed chunks, {caps} cap triangles, {open} not watertight ({finer} only at a finer \
            scale than 1e-5), worst volume error {worst:.2e}", nodes.len());
        assert_eq!(open, 0, "{name}: every piece is watertight");
        assert!(worst < 1e-4, "{name}: volumes add up");
    }
}

