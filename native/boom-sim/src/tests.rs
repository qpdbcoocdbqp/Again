//! `boom-sim serve` driven through `Session` (no subprocess), on the assets in the repository's data/.
use super::*;

/// The repository's data/ if the test assets are there, else the main checkout's when this is a git worktree (`.git`
/// is then a file `gitdir: <main>/.git/worktrees/<name>`; data/ is not in git).
fn data_dir() -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut cands = vec![root.join("data")];
    if let Ok(s) = std::fs::read_to_string(root.join(".git"))
        && let Some(gitdir) = s.trim().strip_prefix("gitdir:")
        && let Some(main_git) = Path::new(gitdir.trim()).ancestors().find(|a| a.file_name().is_some_and(|n| n == ".git"))
    {
        cands.push(main_git.parent().unwrap().join("data"));
    }
    cands.into_iter().find(|d| d.join("monitor_c01/boom/physics.json").is_file() && d.join("misc_pole_bamboo_a01/boom/physics.json").is_file())
}

macro_rules! data_or_skip {
    () => {
        match data_dir() {
            Some(d) => d,
            None => {
                println!("skipped: data/monitor_c01/boom or data/misc_pole_bamboo_a01/boom is missing");
                return;
            }
        }
    };
}

fn ok(s: &mut Session, req: Value) -> Value {
    let r = s.handle(&req);
    assert!(r.get("error").is_none(), "{req} -> {r}");
    r
}

fn err(s: &mut Session, req: Value) -> String {
    let r = s.handle(&req);
    r["error"].as_str().unwrap_or_else(|| panic!("{req} should fail, got {r}")).to_string()
}

fn open_monitor(data: PathBuf) -> (Session, Value) {
    let mut s = Session::new(data);
    let r = ok(&mut s, json!({"cmd": "open", "settle": true,
        "scene": {"seed": 7, "objects": [{"id": "obj1", "asset": "monitor_c01", "pose": {"pos": [0.0, 0.0, 0.0]}}]}}));
    (s, r["state"].clone())
}

fn f3(v: &Value) -> [f32; 3] {
    [0, 1, 2].map(|i| v[i].as_f64().unwrap() as f32)
}

fn centre(state: &Value, id: &str) -> [f32; 3] {
    f3(&state["frames"][id]["centre"])
}

#[test]
fn open_reports_the_settled_scene() {
    let (_, st) = open_monitor(data_or_skip!());
    assert_eq!(st["objects"].as_array().unwrap().len(), 1);
    assert_eq!(st["objects"][0]["id"], "obj1");
    let bodies = st["bodies"].as_array().unwrap();
    assert!(!bodies.is_empty());
    assert_eq!(st["poses"].as_array().unwrap().len(), bodies.len());
    assert!(st["poses"].as_array().unwrap().iter().all(|p| p.as_array().unwrap().len() == 7));
    let ids: Vec<&str> = st["pieces"].as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
    assert!(ids.windows(2).all(|w| w[0] < w[1]), "pieces sorted by id");
    assert!(st["pieces"].as_array().unwrap().iter().all(|p| p["fragment"].is_null()));
    let fr = &st["frames"]["obj1"];
    assert!(fr["mount"].is_null() && fr["wall"].is_null());
    assert!(f3(&fr["box"][0])[1].abs() < 0.02, "stands on the floor: {fr}");
    assert_eq!(st["seed"], 7);
    // a rebuilt scene from the reported rest poses (what the Python side sends after a restart) opens without settling
    let mut s2 = Session::new(data_dir().unwrap());
    let r = ok(&mut s2, json!({"cmd": "open", "settle": false, "scene": {"seed": 7, "objects": st["objects"]}}));
    assert_eq!(r["state"]["objects"].as_array().unwrap().len(), 1);
}

#[test]
fn turn_turns_by_90_degrees_on_the_floor() {
    let (mut s, st) = open_monitor(data_or_skip!());
    let yaw0 = st["objects"][0]["pose"]["yaw"].as_f64().unwrap();
    let r = ok(&mut s, json!({"cmd": "op", "op": "turn", "object": "obj1"}));
    assert_eq!(r["selected"], "obj1");
    let p = &r["state"]["objects"][0]["pose"];
    let turned = (p["yaw"].as_f64().unwrap() - yaw0 - 90.0).rem_euclid(360.0);
    assert!(turned.min(360.0 - turned) < 1.0, "yaw {yaw0} -> {}", p["yaw"]);
    assert_eq!(p["pos"][1].as_f64().unwrap(), 0.0, "on the floor: {p}");
    assert!(p.get("mount").is_none_or(Value::is_null));
    assert!(f3(&r["state"]["frames"]["obj1"]["box"][0])[1].abs() < 0.02);
}

#[test]
fn add_then_drag_the_pole() {
    let (mut s, st) = open_monitor(data_or_skip!());
    let scene: Scene = serde_json::from_value(json!({"seed": 7, "objects": st["objects"]})).unwrap();
    let r = ok(&mut s, json!({"cmd": "op", "op": "add", "asset": "misc_pole_bamboo_a01"}));
    let id = next_id(&scene);
    assert_eq!(r["selected"], id.as_str());
    let st = &r["state"];
    assert_eq!(st["objects"].as_array().unwrap().len(), 2);
    assert_eq!(st["objects"][1]["id"], id.as_str());
    assert_eq!(st["objects"][1]["asset"], "misc_pole_bamboo_a01");

    // grab the pole at its centre and move the pointer 1 m in x, away from the monitor
    let (c, mon) = (centre(st, &id), centre(st, "obj1"));
    let sx = if c[0] >= mon[0] { 1.0 } else { -1.0 };
    let o = [c[0], c[1] + 3.0, c[2] + 3.0];
    let to = |p: [f32; 3]| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    ok(&mut s, json!({"cmd": "drag_start", "object": id, "ray": {"o": o, "d": to(c)}, "hit": c}));
    let target = [c[0] + sx, c[1], c[2]];
    let r = ok(&mut s, json!({"cmd": "drag_move", "ray": {"o": o, "d": to(target)}, "delta_px": [80.0, 0.0], "shift": false,
        "camera_right": [1.0, 0.0, 0.0]}));
    let pv = r["previews"].as_array().unwrap();
    assert_eq!(pv.len(), 1, "{r}");
    assert_eq!(pv[0]["object"], id.as_str());
    let (a, b) = (f3(&pv[0]["old_centre"]), f3(&pv[0]["new_centre"]));
    assert!((a[0] - c[0]).abs() < 1e-4 && (a[2] - c[2]).abs() < 1e-4, "old centre {a:?} vs {c:?}");
    assert!((b[0] - a[0] - sx).abs() < 1e-3 && (b[2] - a[2]).abs() < 1e-3 && (b[1] - a[1]).abs() < 0.05, "{a:?} -> {b:?}");
    assert_eq!(pv[0]["stacking"], false);

    let r = ok(&mut s, json!({"cmd": "drag_end", "commit": true}));
    assert_eq!(r["selected"], id.as_str());
    let now = centre(&r["state"], &id);
    assert!((now[0] - b[0]).abs() < 0.05 && (now[2] - b[2]).abs() < 0.05, "committed at {now:?}, previewed {b:?}");
    // the drag is over
    assert_eq!(ok(&mut s, json!({"cmd": "drag_end", "commit": true}))["cancelled"], true);
    assert!(err(&mut s, json!({"cmd": "drag_move", "ray": {"o": o, "d": to(target)}, "delta_px": [0.0, 0.0], "shift": false,
        "camera_right": [1.0, 0.0, 0.0]})).contains("No drag"));
}

#[test]
fn failures_leave_the_session_as_it_was() {
    let data = data_or_skip!();
    let mut fresh = Session::new(data.clone());
    assert_eq!(err(&mut fresh, json!({"cmd": "op", "op": "turn", "object": "obj1"})), NO_SCENE);

    let (mut s, st) = open_monitor(data);
    assert_eq!(err(&mut s, json!({"cmd": "op", "op": "remove", "object": "obj1"})), "The last object cannot be removed.");
    assert!(err(&mut s, json!({"cmd": "op", "op": "turn", "object": "nope"})).contains("unknown object"));
    assert!(err(&mut s, json!({"cmd": "op", "op": "add", "asset": "no_such_asset"})).contains("no_such_asset"));
    assert!(err(&mut s, json!({"cmd": "op", "op": "mount", "object": "obj1", "to": "roof"})).contains("roof"));
    assert!(err(&mut s, json!({"cmd": "detonate", "seed": 1, "out": "x",
        "charges": [{"object": "obj1", "chunk": "nope", "point": [0, 0, 0], "normal": [0, 1, 0], "type": "blast", "yield": 0.5}]}))
        .contains("unknown chunk"));
    let (r, quit) = s.line("this is not JSON");
    assert!(r["error"].as_str().unwrap().contains("bad JSON") && !quit);
    let (r, quit) = s.line(r#"{"cmd": "fly"}"#);
    assert!(r["error"].as_str().unwrap().contains("unknown command") && !quit);
    let (r, _) = s.line(r#"[1, 2]"#);
    assert!(r.get("error").is_some());
    // still the same scene; a mount to where it already is changes nothing and reports it
    let r = ok(&mut s, json!({"cmd": "op", "op": "mount", "object": "obj1", "to": "floor"}));
    assert_eq!(r["state"], st);
    let (r, quit) = s.line(r#"{"cmd": "quit"}"#);
    assert!(quit && r["ok"] == true);
}

#[test]
fn detonation_repeats_exactly_from_the_settled_scene() {
    let (mut s, st) = open_monitor(data_or_skip!());
    let ch = s.world.as_ref().unwrap().settled.charge_at("obj1", "c0", "blast", 0.5);
    let charges = json!([{"object": ch.object, "chunk": ch.chunk, "point": ch.point, "normal": ch.normal, "type": ch.kind,
        "yield": ch.yld}]);
    let base = std::env::temp_dir().join(format!("boom-sim-test-{}", std::process::id()));
    let run = |s: &mut Session, seed: u32, name: &str| {
        let out = base.join(name);
        let r = ok(s, json!({"cmd": "detonate", "seed": seed, "charges": charges, "out": out.to_str().unwrap()}));
        let steps = r["steps"].as_u64().unwrap();
        let result: Value = serde_json::from_slice(&std::fs::read(out.join("result.json")).unwrap()).unwrap();
        assert_eq!(result["steps"].as_u64(), Some(steps));
        assert_eq!(result["detonated"], true);
        let frames = std::fs::read(out.join("frames.bin")).unwrap();
        assert_eq!(frames.len() as u64, steps * result["bodies"].as_array().unwrap().len() as u64 * 7 * 4);
        // c0 is a closed chunk: its fragments are closed solids, their cap faces last
        let pieces = result["pieces"].as_array().unwrap();
        let caps: Vec<u64> = pieces.iter().filter(|p| p["chunk"] == "c0" && !p["fragment"].is_null())
            .map(|p| p["fragment"]["inner"].as_u64().unwrap()).collect();
        assert!(!caps.is_empty() && caps.iter().all(|&n| n > 0), "fragments of c0 have caps: {caps:?}");
        let mesh = [std::fs::read(out.join("fragments.bin")).unwrap(), std::fs::read(out.join("indices.bin")).unwrap()];
        (frames, mesh)
    };
    let a = run(&mut s, 1, "a");
    let b = run(&mut s, 1, "b");
    let c = run(&mut s, 2, "c");
    std::fs::remove_dir_all(&base).ok();
    assert!(a == b, "same seed and charges: identical frames.bin, fragments.bin and indices.bin");
    assert!(a.0 != c.0, "another seed: different frames.bin");
    // the settled scene is untouched
    let r = ok(&mut s, json!({"cmd": "op", "op": "mount", "object": "obj1", "to": "floor"}));
    assert_eq!(r["state"], st);
}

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

    let mut s = Session::new(data.clone());
    let r = ok(&mut s, json!({"cmd": "open", "settle": true,
        "scene": {"seed": 3, "objects": [{"id": "o1", "asset": "blender_scene", "pose": {"pos": [0.0, 0.0, 0.0]}}]}}));
    let bodies0 = r["state"]["bodies"].as_array().unwrap().len();
    assert_eq!(bodies0, 5);
    let crate_chunk = s.assets["blender_scene"].physics.chunks.iter()
        .find(|c| s.assets["blender_scene"].physics.parts[c.part].name == "Crate").unwrap().node.clone();
    let ch = s.world.as_ref().unwrap().settled.charge_at("o1", &crate_chunk, "blast", 1.0);
    let charges = json!([{"object": ch.object, "chunk": ch.chunk, "point": ch.point, "normal": ch.normal, "type": ch.kind, "yield": ch.yld}]);
    let out = data.join("_out");
    let r = ok(&mut s, json!({"cmd": "detonate", "seed": 1, "charges": charges, "out": out.to_str().unwrap()}));
    let result: Value = serde_json::from_slice(&std::fs::read(out.join("result.json")).unwrap()).unwrap();
    assert_eq!(result["detonated"], true);
    assert!(r["steps"].as_u64().unwrap() > 10);
    let bodies = result["bodies"].as_array().unwrap().len();
    println!("imported scene: {} steps, {bodies0} -> {bodies} bodies", r["steps"]);
    assert!(bodies > bodies0, "the blast broke something off: {bodies0} -> {bodies} bodies");
    std::fs::remove_dir_all(&data).ok();
}
