//! glb import (boom_core::prepare, glb, asset): the Blender fixture scene (tests/fixtures, made by make_fixtures.py),
//! parity with prepare.py on real assets, and a Blender round trip of monitor_c01.
//!
//! Real-asset tests read data/ of the repository, or of the main checkout when this is a git worktree (data/ is not
//! in git); they are skipped when it is absent. `BOOM_PARITY_ALL=1` checks every prepared asset, not just a few.
use boom_core::asset::Asset;
use boom_core::glb::{self, AlphaMode};
use boom_core::prepare::{self, ChunkData, Data};
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixture() -> PathBuf {
    manifest().join("tests/fixtures/scene.glb")
}

/// data/ of this checkout, else of the main checkout this worktree belongs to (`.git` is then a file
/// `gitdir: <main>/.git/worktrees/<name>`).
fn data_dir() -> Option<PathBuf> {
    let root = manifest().join("../..");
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

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("boom_import_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn expect() -> Value {
    serde_json::from_str(&std::fs::read_to_string(manifest().join("tests/fixtures/scene.expect.json")).unwrap()).unwrap()
}

/// Chunks of a part, by part name.
fn by_part(d: &Data) -> HashMap<String, Vec<&ChunkData>> {
    let mut m: HashMap<String, Vec<&ChunkData>> = HashMap::new();
    for c in &d.chunks {
        m.entry(d.parts[c.part].name.clone()).or_default().push(c);
    }
    m
}

#[test]
fn fixture_kinds_extras_bodies_and_closed() {
    let p = prepare::prepare(&fixture(), "fixture").unwrap();
    let d = &p.data;
    assert_eq!((d.version, d.source.as_str(), d.joints.len()), (2, "glb", 0));
    let part = |n: &str| d.parts.iter().find(|p| p.name == n).unwrap_or_else(|| panic!("no part {n}: {:?}", d.parts.iter().map(|p| &p.name).collect::<Vec<_>>()));
    assert_eq!(part("Box").kind, "plastic");
    assert_eq!(part("Lamp/m_opaque__metal__steel").kind, "metal");
    assert_eq!(part("Lamp/Shade").kind, "glass", "an alpha-blended material without a kind in its name is glass");
    assert_eq!(part("Cart").kind, "plastic");
    assert_eq!(part("Wheel").kind, "rubber");
    assert_eq!(part("Sheet").kind, "fabric");
    // custom properties: boom_kind and boom_density on Crate; Lid has the same material and no overrides
    let (crate_, lid) = (part("Crate"), part("Lid"));
    assert_eq!((crate_.kind.as_str(), crate_.density), ("wood", 600.0));
    assert_eq!((crate_.friction, crate_.restitution), (0.5, 0.4), "wood defaults");
    assert_eq!((lid.kind.as_str(), lid.density), ("other", 1000.0));
    assert_eq!(part("Lamp/m_opaque__metal__steel").density, 7850.0);
    assert_eq!(part("Lamp/m_opaque__metal__steel").shell_m, 0.002);
    assert!((part("Lamp/m_opaque__metal__steel").metallic - 1.0).abs() < 1e-6);

    let chunks = by_part(d);
    for (n, cs) in &chunks {
        assert_eq!(cs.len(), 1, "{n} is one connected piece");
    }
    let c = |n: &str| chunks[n][0];
    for n in ["Box", "Lamp/m_opaque__metal__steel", "Lamp/Shade", "Cart", "Wheel", "Crate", "Lid"] {
        assert!(c(n).closed, "{n} is closed");
        assert_eq!(c(n).tris, 12);
    }
    assert!(!c("Sheet").closed && c("Sheet").volume.is_none());
    // volume x density when closed, area x shell x density when open
    let cr = c("Crate");
    assert!((cr.volume.unwrap() - 0.25f64.powi(3)).abs() < 1e-7 && (cr.mass - 0.25f64.powi(3) * 600.0).abs() < 1e-5, "{cr:?}");
    let sh = c("Sheet");
    assert!((sh.area - 0.16).abs() < 1e-6 && (sh.mass - 0.16 * 0.003 * 1000.0).abs() < 1e-6, "{sh:?}");
    // the wheel is scaled 1.5 along one axis: 0.06^3 * 1.5
    assert!((c("Wheel").volume.unwrap() - 0.06f64.powi(3) * 1.5).abs() < 1e-8);

    // bodies: boom_body groups Crate and Lid, Cart takes its child Wheel, the others are one each
    let path = |n: &str| d.bodies[c(n).body].path.as_str();
    assert_eq!(path("Crate"), "crate");
    assert_eq!(c("Crate").body, c("Lid").body);
    assert_eq!(c("Cart").body, c("Wheel").body);
    assert_eq!(path("Wheel"), "Cart");
    assert_eq!(c("Lamp/m_opaque__metal__steel").body, c("Lamp/Shade").body);
    assert_eq!(d.bodies.len(), 5, "{:?}", d.bodies);
    let mut all: Vec<&String> = d.bodies.iter().flat_map(|b| &b.chunks).collect();
    all.sort();
    assert_eq!(all.len(), d.chunks.len());
    assert!(d.mass_kg > 0.0);
}

#[test]
fn fixture_world_transforms_textures_and_round_trip() {
    let data = tmp("fixture");
    let d = prepare::import(&fixture(), &data, "fixture_scene").unwrap();
    assert_eq!(boom_core::library::local_state(&data, "fixture_scene"), boom_core::library::Local::Ready);
    // the written physics.json is what the loader reads, with prepare.py's field names
    let js: Value = serde_json::from_str(&std::fs::read_to_string(data.join("fixture_scene/boom/physics.json")).unwrap()).unwrap();
    for k in ["version", "source", "asset", "up", "size_m", "bbox", "mass_kg", "parts", "bodies", "chunks", "joints"] {
        assert!(js.get(k).is_some(), "physics.json has {k}");
    }
    for k in ["node", "part", "body", "tris", "area", "closed", "volume", "mass", "centroid"] {
        assert!(js["chunks"][0].get(k).is_some(), "chunk has {k}");
    }
    let a = Asset::load(&data.join("fixture_scene")).unwrap();
    assert_eq!(a.chunks.len(), d.chunks.len());

    // world transforms, through the parent: each object's chunks span the bounding box Blender reports
    let exp = expect();
    let chunks = by_part(&d);
    for (obj, e) in exp.as_object().unwrap() {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for (n, cs) in &chunks {
            if n == obj || n.starts_with(&format!("{obj}/")) {
                for c in cs {
                    let m = &a.chunks[&c.node].m;
                    for k in 0..3 {
                        lo[k] = lo[k].min(m.lo[k]);
                        hi[k] = hi[k].max(m.hi[k]);
                    }
                }
            }
        }
        for k in 0..3 {
            let (el, eh) = (e["bbox"][0][k].as_f64().unwrap() as f32, e["bbox"][1][k].as_f64().unwrap() as f32);
            assert!((lo[k] - el).abs() < 1e-5 && (hi[k] - eh).abs() < 1e-5, "{obj} axis {k}: [{}, {}] vs Blender [{el}, {eh}]", lo[k], hi[k]);
        }
    }
    assert!(exp["Wheel"]["parent"] == "Cart");

    // looks: the textured box has a 16x16 checker and UVs, the shade is blended, every chunk has a material
    let node = |n: &str| &chunks[n][0].node;
    let bx = &a.chunks[node("Box")];
    let look = bx.look.as_ref().unwrap();
    let t = &a.textures[look.texture.expect("Box is textured")];
    assert_eq!((t.width, t.height, t.rgba8.len()), (16, 16, 16 * 16 * 4));
    assert!(t.rgba8.chunks_exact(4).any(|p| p[0] > 200 && p[1] < 80), "red checker squares");
    assert!(t.rgba8.chunks_exact(4).any(|p| p[0] > 200 && p[1] > 200), "white checker squares");
    assert_eq!(bx.geom.uv.len(), 2 * bx.geom.vertex_count());
    assert!(bx.geom.uv.iter().any(|u| *u > 0.1) && bx.geom.uv.iter().all(|u| (-1e-4..=1.0001).contains(u)));
    let shade = a.chunks[node("Lamp/Shade")].look.as_ref().unwrap();
    assert_eq!(shade.alpha, AlphaMode::Blend);
    assert!((shade.base_color[3] - 0.3).abs() < 1e-5 && shade.texture.is_none());
    let steel = a.chunks[node("Lamp/m_opaque__metal__steel")].look.as_ref().unwrap();
    assert!((steel.metallic - 1.0).abs() < 1e-6 && (steel.roughness - 0.3).abs() < 1e-5);
    assert!(a.chunks.values().all(|c| c.look.is_some()));

    // importing pieces.glb again gives the same chunks (its nodes are chunks already)
    let again = prepare::prepare(&data.join("fixture_scene/boom/pieces.glb"), "again").unwrap().data;
    assert_eq!(again.chunks.len(), d.chunks.len());
    for (x, y) in d.chunks.iter().zip(&again.chunks) {
        assert_eq!((x.tris, x.closed), (y.tris, y.closed));
        assert!((x.area - y.area).abs() < 1e-7 && x.centroid.iter().zip(y.centroid).all(|(p, q)| (p - q).abs() < 1e-6));
    }
    let _ = std::fs::remove_dir_all(&data);
}

#[test]
fn import_refuses_unsafe_names_and_foreign_folders() {
    let data = tmp("refuse");
    for bad in ["", "../x", "a/b", "a b", "名前", "nul", "COM1"] {
        assert!(prepare::import(&fixture(), &data, bad).unwrap_err().contains("safe"), "{bad:?}");
    }
    std::fs::create_dir_all(data.join("taken/simready_usd")).unwrap();
    assert!(prepare::import(&fixture(), &data, "taken").unwrap_err().contains("not an imported asset"));
    prepare::import(&fixture(), &data, "mine").unwrap();
    prepare::import(&fixture(), &data, "mine").expect("an import can be redone");
    let _ = std::fs::remove_dir_all(&data);
}

/// Python-parity numbers of one asset.
#[derive(Debug, Default)]
struct Parity {
    chunks: usize,
    max_area_rel: f64,
    max_volume_rel: f64,
    max_centroid: f64,
    closed_mismatch: usize,
}

/// Map each chunk of physics.json `want` to exactly one of `got` (same triangle count, nearest centroid), and measure
/// the differences. Panics when the mapping is not one to one.
fn compare(asset: &str, want: &Value, got: &Data, tri_tol: f64) -> Parity {
    let want = want["chunks"].as_array().unwrap();
    assert_eq!(want.len(), got.chunks.len(), "{asset}: chunk count");
    let mut used = vec![false; got.chunks.len()];
    let mut p = Parity { chunks: want.len(), ..Default::default() };
    for w in want {
        let tris = w["tris"].as_u64().unwrap() as f64;
        let wc: Vec<f64> = (0..3).map(|k| w["centroid"][k].as_f64().unwrap()).collect();
        let dist = |c: &ChunkData| (0..3).map(|k| (c.centroid[k] - wc[k]).powi(2)).sum::<f64>().sqrt();
        let best = (0..got.chunks.len())
            .filter(|&i| !used[i] && (got.chunks[i].tris as f64 - tris).abs() <= tri_tol * tris)
            .min_by(|&a, &b| dist(&got.chunks[a]).total_cmp(&dist(&got.chunks[b])))
            .unwrap_or_else(|| panic!("{asset}: chunk {} has no match", w["node"]));
        used[best] = true;
        let g = &got.chunks[best];
        let area = w["area"].as_f64().unwrap();
        p.max_area_rel = p.max_area_rel.max((g.area - area).abs() / area.max(1e-12));
        p.max_centroid = p.max_centroid.max(dist(g));
        if w["closed"].as_bool().unwrap() != g.closed {
            p.closed_mismatch += 1;
        } else if let (Some(a), Some(b)) = (w["volume"].as_f64(), g.volume) {
            p.max_volume_rel = p.max_volume_rel.max((a - b).abs() / a.max(1e-12));
        }
    }
    p
}

#[test]
fn parity_with_prepare_py_on_real_assets() {
    let Some(data) = data_dir() else {
        println!("skipped: no data/monitor_c01/boom here or in the main checkout");
        return;
    };
    let few = ["monitor_c01", "misc_pole_bamboo_a01", "accessory_eyeglasses_a01", "food_beverage_beerBottle_c01",
        "warehouse_fireAlarmLight_a01", "hardware_bracket_largeCorner_a01", "food_processed_boxed_cereal_a04", "bottle_laboratory_a01"];
    let names: Vec<String> = if std::env::var_os("BOOM_PARITY_ALL").is_some() {
        let mut v: Vec<String> = std::fs::read_dir(&data).unwrap().flatten()
            .filter(|e| e.path().join("boom/pieces.glb").is_file() && e.path().join("boom/physics.json").is_file())
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        v.sort();
        v
    } else {
        few.iter().map(|s| s.to_string()).filter(|n| data.join(n).join("boom/pieces.glb").is_file()).collect()
    };
    assert!(!names.is_empty());
    for n in &names {
        let dir = data.join(n).join("boom");
        let want: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("physics.json")).unwrap()).unwrap();
        let got = prepare::prepare(&dir.join("pieces.glb"), n).unwrap().data;
        let p = compare(n, &want, &got, 0.0);
        println!("parity {n}: {p:?}");
        assert_eq!(p.chunks, want["chunks"].as_array().unwrap().len());
        assert_eq!(p.closed_mismatch, 0, "{n}: closed flags");
        assert!(p.max_area_rel < 1e-5, "{n}: area {p:?}"); // pieces.glb stores float32
        assert!(p.max_volume_rel < 1e-5, "{n}: volume {p:?}");
        assert!(p.max_centroid < 2e-4, "{n}: centroid {p:?}");
        let wb: Vec<f64> = want["bbox"].as_array().unwrap().iter().flat_map(|c| c.as_array().unwrap().iter().map(|x| x.as_f64().unwrap())).collect();
        let gb: Vec<f64> = got.bbox.iter().flatten().copied().collect();
        assert!(wb.iter().zip(&gb).all(|(a, b)| (a - b).abs() < 2e-6), "{n}: bbox {wb:?} vs {gb:?}");
    }
}

#[test]
fn loading_existing_assets_is_unchanged_by_transforms() {
    // today's pieces.glb have identity transforms: the chunks' world geometry spans physics.json's bbox
    let Some(data) = data_dir() else {
        println!("skipped: no data/monitor_c01/boom");
        return;
    };
    for n in ["monitor_c01", "misc_pole_bamboo_a01"] {
        let a = Asset::load(&data.join(n)).unwrap();
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for c in a.chunks.values() {
            assert!(c.geom.uv.is_empty() && c.look.is_some());
            for k in 0..3 {
                lo[k] = lo[k].min(c.m.lo[k]);
                hi[k] = hi[k].max(c.m.hi[k]);
            }
        }
        let [wl, wh] = a.physics.bbox;
        assert!((0..3).all(|k| (lo[k] - wl[k]).abs() < 2e-6 && (hi[k] - wh[k]).abs() < 2e-6), "{n}: {lo:?} {hi:?} vs {:?}", a.physics.bbox);
        assert!(a.textures.is_empty());
    }
}

/// monitor_c01 re-exported through Blender (`python -m app.boom.blender monitor_c01 --export <glb>`): $BOOM_MONITOR_BLENDER_GLB,
/// else native/target/fixtures/monitor_c01_blender.glb.
fn blender_monitor() -> Option<PathBuf> {
    std::env::var_os("BOOM_MONITOR_BLENDER_GLB").map(PathBuf::from)
        .or_else(|| Some(manifest().join("../target/fixtures/monitor_c01_blender.glb")))
        .filter(|p| p.is_file())
}

#[test]
fn a_blender_re_export_of_monitor_has_the_same_chunks() {
    let (Some(data), Some(glb)) = (data_dir(), blender_monitor()) else {
        println!("skipped: needs data/monitor_c01 and a Blender re-export (BOOM_MONITOR_BLENDER_GLB or target/fixtures/monitor_c01_blender.glb)");
        return;
    };
    let orig = data.join("monitor_c01");
    let want: Value = serde_json::from_str(&std::fs::read_to_string(orig.join("boom/physics.json")).unwrap()).unwrap();
    // 1. the loader, on the original physics.json with Blender's pieces.glb: the same chunk geometry
    let dir = tmp("monitor_blender");
    std::fs::create_dir_all(dir.join("monitor_c01/boom")).unwrap();
    std::fs::copy(orig.join("boom/physics.json"), dir.join("monitor_c01/boom/physics.json")).unwrap();
    std::fs::copy(&glb, dir.join("monitor_c01/boom/pieces.glb")).unwrap();
    let (a, b) = (Asset::load(&orig).unwrap(), Asset::load(&dir.join("monitor_c01")).unwrap());
    assert_eq!(a.chunks.len(), b.chunks.len());
    for (n, ca) in &a.chunks {
        let cb = &b.chunks[n];
        let d: f32 = (0..3).map(|k| (ca.m.centroid[k] - cb.m.centroid[k]).abs()).fold(0.0, f32::max);
        assert!((ca.m.area - cb.m.area).abs() <= 1e-4 * ca.m.area + 1e-9 && d < 1e-4, "{n}: area {} vs {}, centroid off by {d}", ca.m.area, cb.m.area);
    }
    // 2. prepare on Blender's glb: chunk for chunk the original's (Blender drops a few degenerate triangles)
    let got = prepare::prepare(&glb, "monitor_c01").unwrap().data;
    let p = compare("monitor_c01 (Blender)", &want, &got, 1e-3);
    println!("blender round trip monitor_c01: {p:?}");
    assert_eq!(p.closed_mismatch, 0);
    // a chunk's centroid is the mean of its vertices (prepare.py), and Blender splits vertices along sharp edges:
    // it moves a little; the area-weighted centroids of part 1 do not
    let size = got.size_m.iter().copied().fold(0.0, f64::max);
    assert!(p.max_area_rel < 1e-4 && p.max_volume_rel < 1e-3 && p.max_centroid < 0.01 * size, "{p:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn glb_read_places_the_child_by_both_transforms() {
    let s = glb::read(&fixture()).unwrap();
    let wheel = s.nodes.iter().position(|n| n.name.as_deref() == Some("Wheel")).unwrap();
    let cart = s.nodes[wheel].parent.expect("Wheel has a parent");
    assert_eq!(s.nodes[cart].name.as_deref(), Some("Cart"));
    assert_eq!(s.chain(wheel), vec![wheel, cart]);
    let crate_ = s.nodes.iter().find(|n| n.name.as_deref() == Some("Crate")).unwrap();
    assert_eq!(crate_.extras["boom_kind"], "wood");
    assert_eq!(crate_.extras["boom_density"], 600);
    assert_eq!(s.textures.len(), 1);
    // normals stay unit length and face out of the (convex) wheel
    let g = &s.prims.iter().find(|p| p.node == wheel).unwrap().geom;
    let c: Vec<f32> = (0..3).map(|k| (0..g.vertex_count()).map(|i| g.vertex(i)[k]).sum::<f32>() / g.vertex_count() as f32).collect();
    for i in 0..g.vertex_count() {
        let (p, n) = (g.vertex(i), g.normal(i));
        assert!(((n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt() - 1.0).abs() < 1e-5);
        assert!((0..3).map(|k| (p[k] - c[k]) * n[k]).sum::<f32>() > 0.0, "outward normal at vertex {i}");
    }
}
