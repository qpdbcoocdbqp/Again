//! Headless engine: the same `boom_core::sim::Sim` and Move tool rules (`boom_core::moves`, as
//! native/boom-app/src/movetool.rs applies them) the native game runs, as a long-running process driven over stdin
//! (written for the former Blender version; its tests check recordings stay deterministic), plus the glb import.
//!
//!     boom-sim serve <data dir>       assets are read from <data dir>/<asset>/boom/{physics.json,pieces.glb}
//!     boom-sim import <file.glb> --name NAME [--data DIR]
//!         turn any glb (one exported from Blender, say) into the game data of asset NAME: writes
//!         DIR/NAME/boom/{physics.json,pieces.glb} and the import marker the asset library lists (see
//!         boom_core::prepare). DIR defaults to the repository's data/.
//!
//! Protocol: one JSON object per line on stdin, exactly one JSON reply line per request on stdout (flushed). EOF or
//! {"cmd":"quit"} (reply {"ok":true}) ends the session; blank lines are ignored. Any failure replies
//! {"error": "message"} and leaves the session as it was. Coordinates are the engine's Y-up world in metres,
//! quaternions [x, y, z, w].
//!
//!     {"cmd":"open","scene":{seed,objects,room?,skip_covered?},"settle":bool}      -> {"state": STATE}
//!         build the scene (settling it, or as it rests with "settle":false; default true) and keep it
//!     {"cmd":"op","op":"turn","object":id}                                        -> {"state", "selected": id}
//!     {"cmd":"op","op":"flip","object":id,"camera_right":[x,y,z]}
//!     {"cmd":"op","op":"reset","object":id,"pose":Pose3}                          (Pose3: the object's initial pose)
//!     {"cmd":"op","op":"mount","object":id,"to":"floor"|"ceiling"|"wall"}
//!     {"cmd":"op","op":"add","asset":name}                                        ("selected": the new id)
//!     {"cmd":"op","op":"remove","object":id}                                      ("selected": null)
//!         the Move tool's actions; the scene is rebuilt (settling exactly when the native game would)
//!     {"cmd":"drag_start","object":id,"ray":{"o":[..],"d":[..]},"hit":[x,y,z]}   -> {"ok": true}
//!     {"cmd":"drag_move","ray":{"o","d"},"delta_px":[dx,dy],"shift":bool,"camera_right":[x,y,z]}
//!         -> {"previews": [{"object": id, "dt": quat, "old_centre", "new_centre", "half", "stacking"}]}
//!         delta_px: cursor minus press position in pixels, y down. Draw every body of `object` turned by `dt` about
//!         `old_centre` and moved to `new_centre`; `half`: half extents of the box it will take; `stacking`: it
//!         lands on another object
//!     {"cmd":"drag_end","commit":bool}      -> with commit and a planned move {"state", "selected"}, else {"cancelled": true}
//!     {"cmd":"detonate","seed":n,"charges":[Charge..],"out":dir}                 -> {"ok": true, "steps": n}
//!         run the explosion from (a copy of) the settled scene, which stays as it was: the same seed and charges
//!         give the same files. Without charges the single step written is the settled poses.
//!
//! STATE: {"objects": [Object] (rest poses), "bodies": [{key, object, path, pieces, mass, com}] (alive bodies in frame
//! order), "poses": [[x,y,z,qx,qy,qz,qw]] (one per body), "pieces": [{id, object, chunk, part, kind, mass,
//! fragment: null}] (by id), "frames": {object id: {centre, q, box: [lo, hi], mount, wall: null|"x+"|"x-"|"z+"|"z-"}},
//! "settle_steps", "seed"}.
//!
//! detonate writes to <out>:
//!     result.json     objects, bodies (in frame order), pieces, final centre of mass and mass of every body, blasts
//!     frames.bin      f32 LE, steps x bodies x 7 (x y z qx qy qz qw, Y-up): one pose per body per step (DT apart)
//!     fragments.bin   f32 LE positions then normals of every fragment (pieces a chunk broke into), see `fragment`;
//!                     a fragment's last `inner` triangles are cap faces, the inside a cut bared (fracture.rs)
//!     indices.bin     u32 LE triangle indices of the fragments
use boom_core::asset::Asset;
use boom_core::moves::{centre_of, half_of, next_id, orientation, pose_at, stable_orientation, Frame, Move, Mover, Wall, MAX_OBJECTS};
use boom_core::sim::{Charge, Mount, Object, Phase, Piece, Pose3, Scene, Sim, DT};
use boom_core::{Rotation, Vector};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};
use std::io::{BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

const ROT_RAD_PER_PX: f32 = 0.01; // movetool.rs
const NO_SCENE: &str = "No scene is open.";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("serve") if args.len() == 3 => serve(PathBuf::from(&args[2])),
        Some("import") => match import_args(&args[2..]).and_then(|(src, name, data)| import(&src, &name, &data)) {
            Ok(line) => println!("{line}"),
            Err(e) => {
                eprintln!("boom-sim import: {e}");
                std::process::exit(1);
            }
        },
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(1);
        }
    }
}

const USAGE: &str = "usage: boom-sim serve <data dir>\n       boom-sim import <file.glb> --name NAME [--data DIR]";

/// The repository's data/ (the native game's and the Python side's).
fn default_data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

/// `<file.glb> --name NAME [--data DIR]` in any order -> (file, name, data dir).
fn import_args(args: &[String]) -> Result<(PathBuf, String, PathBuf), String> {
    let (mut src, mut name, mut data) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--name" => name = Some(it.next().ok_or("--name needs a value")?.clone()),
            "--data" => data = Some(PathBuf::from(it.next().ok_or("--data needs a value")?)),
            f if !f.starts_with("--") && src.is_none() => src = Some(PathBuf::from(f)),
            other => return Err(format!("unexpected argument {other:?}\n{USAGE}")),
        }
    }
    let src = src.ok_or_else(|| format!("no glb file given\n{USAGE}"))?;
    let name = name.ok_or_else(|| format!("--name is required\n{USAGE}"))?;
    Ok((src, name, data.unwrap_or_else(default_data)))
}

/// Import `src` as asset `name` under `data`; the summary line.
fn import(src: &Path, name: &str, data: &Path) -> Result<String, String> {
    if !src.is_file() {
        return Err(format!("{} is not a file", src.display()));
    }
    let d = boom_core::prepare::import(src, data, name)?;
    Ok(format!("{} -> {}", boom_core::prepare::summary(&d), data.join(name).join("boom").display()))
}

fn serve(data: PathBuf) {
    let mut session = Session::new(data);
    let mut input = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    let mut buf = vec![];
    loop {
        buf.clear();
        match input.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let (reply, quit) = match std::str::from_utf8(&buf) {
            Ok(line) if line.trim().is_empty() => continue,
            Ok(line) => session.line(line),
            Err(e) => (json!({"error": format!("bad request: {e}")}), false),
        };
        if writeln!(out, "{reply}").and_then(|()| out.flush()).is_err() || quit {
            break;
        }
    }
}

/// The scene the engine holds: its objects at their rest poses, and the settled world built from it.
struct World {
    scene: Scene,
    settled: Sim,
}

/// A drag in progress (movetool.rs `Drag`; the cursor is sent as its offset from the press).
struct Drag {
    object: String,
    plane_y: f32,
    start: Option<Vector>,
    frame: Frame,
    plan: Option<Move>,
    /// A wall-hung object: its wall and where it was grabbed, in the wall's own axes (across, up).
    wall: Option<(Wall, f32, f32)>,
}

struct Session {
    data: PathBuf,
    assets: HashMap<String, Asset>,
    world: Option<World>,
    drag: Option<Drag>,
}

impl Session {
    fn new(data: PathBuf) -> Session {
        Session { data, assets: HashMap::new(), world: None, drag: None }
    }

    /// One request line: the reply and whether the session ends.
    fn line(&mut self, line: &str) -> (Value, bool) {
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => return (json!({"error": format!("bad JSON: {e}")}), false),
        };
        let quit = req.get("cmd").and_then(Value::as_str) == Some("quit");
        (self.handle(&req), quit)
    }

    /// The reply to `req`. Every command changes the session only once nothing can fail any more; an engine panic
    /// (which the checks below should prevent) is answered as an error too.
    fn handle(&mut self, req: &Value) -> Value {
        match catch_unwind(AssertUnwindSafe(|| self.dispatch(req))) {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => json!({"error": e}),
            Err(p) => {
                let why = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                json!({"error": format!("engine panic: {}", why.unwrap_or_default())})
            }
        }
    }

    fn dispatch(&mut self, req: &Value) -> Result<Value, String> {
        let cmd = req.get("cmd").and_then(Value::as_str).ok_or("request without a \"cmd\" string")?;
        match cmd {
            "quit" => Ok(json!({"ok": true})),
            "open" => self.open(req),
            "op" => self.op(req),
            "drag_start" => self.drag_start(req),
            "drag_move" => self.drag_move(req),
            "drag_end" => self.drag_end(req),
            "detonate" => self.detonate(req),
            _ => Err(format!("unknown command {cmd:?}")),
        }
    }

    fn world(&self) -> Result<&World, String> {
        self.world.as_ref().ok_or_else(|| NO_SCENE.to_string())
    }

    fn load_assets(&mut self, scene: &Scene) -> Result<(), String> {
        for o in &scene.objects {
            self.load_asset(&o.asset)?;
        }
        Ok(())
    }

    fn load_asset(&mut self, asset: &str) -> Result<(), String> {
        if !self.assets.contains_key(asset) {
            let a = Asset::load(&self.data.join(asset))?;
            self.assets.insert(asset.to_string(), a);
        }
        Ok(())
    }

    /// The world for `scene`, settled (`Sim::new`) or as it rests (`Sim::new_at_rest`), with the poses its objects
    /// rest in written into the scene (movetool.rs `normalise`).
    fn build(&mut self, mut scene: Scene, settle: bool) -> Result<World, String> {
        self.load_assets(&scene)?;
        let settled = if settle { Sim::new(&scene, &self.assets) } else { Sim::new_at_rest(&scene, &self.assets) };
        let poses = Mover { sim: &settled, scene: &scene, assets: &self.assets }.rest_poses();
        for (o, p) in scene.objects.iter_mut().zip(poses) {
            o.pose = p;
        }
        Ok(World { scene, settled })
    }

    /// movetool.rs `rebuild_scene`: replace the world by `scene` (keeping the seed); settle only when `settle`.
    fn rebuild(&mut self, mut scene: Scene, settle: bool) -> Result<(), String> {
        scene.seed = self.world()?.settled.seed();
        let w = self.build(scene, settle)?;
        self.world = Some(w);
        self.drag = None;
        Ok(())
    }

    fn open(&mut self, req: &Value) -> Result<Value, String> {
        let scene: Scene = serde_json::from_value(field(req, "scene")?.clone()).map_err(|e| format!("scene: {e}"))?;
        let settle = match req.get("settle") {
            None | Some(Value::Null) => true,
            Some(v) => v.as_bool().ok_or("\"settle\" must be true or false")?,
        };
        for (i, o) in scene.objects.iter().enumerate() {
            if scene.objects[..i].iter().any(|p| p.id == o.id) {
                return Err(format!("scene: duplicate object id {:?}", o.id));
            }
        }
        let w = self.build(scene, settle)?;
        self.world = Some(w);
        self.drag = None;
        Ok(json!({"state": self.state()?}))
    }

    /// The Move tool's actions (movetool.rs turn, flip, reset_pose, mount_selected, add_object, remove_selected).
    fn op(&mut self, req: &Value) -> Result<Value, String> {
        self.world()?;
        let op = str_field(req, "op")?;
        if op == "add" {
            let asset = str_field(req, "asset")?;
            if self.world()?.scene.objects.len() >= MAX_OBJECTS {
                return Err(format!("At most {MAX_OBJECTS} objects in a scene."));
            }
            self.load_asset(asset)?;
            let w = self.world()?;
            let m = Mover { sim: &w.settled, scene: &w.scene, assets: &self.assets };
            let pos = m.free_spot(&self.assets[asset].physics.bbox).ok_or_else(|| format!("No free floor space left in the room for {asset}."))?;
            let id = next_id(&w.scene);
            let mut scene = w.scene.clone();
            scene.objects.push(Object { id: id.clone(), asset: asset.to_string(), pose: Pose3 { pos, mount: None, yaw: 0.0, rot: None } });
            self.rebuild(scene, true)?; // the new object drops
            return Ok(json!({"state": self.state()?, "selected": id}));
        }
        let (id, oi) = self.object(req)?;
        let w = self.world()?;
        let m = Mover { sim: &w.settled, scene: &w.scene, assets: &self.assets };
        let (scene, settle, selected) = match op {
            "turn" => {
                let mv = turn_by(&m, oi, Rotation::from_axis_angle(m.turn_axis(oi), FRAC_PI_2));
                commit(&m, mv, false, &id)
            }
            "flip" => {
                let d = if w.scene.objects[oi].pose.mount == Some(Mount::Wall) {
                    Rotation::from_axis_angle(Vector::Y, PI) // the other side faces the room
                } else {
                    let r = vec3(field(req, "camera_right")?, "camera_right")?;
                    Rotation::from_axis_angle(Vector::new(r.x, 0.0, r.z).normalize_or(Vector::X), FRAC_PI_2)
                };
                commit(&m, turn_by(&m, oi, d), false, &id)
            }
            "reset" => {
                let initial: Pose3 = serde_json::from_value(field(req, "pose")?.clone()).map_err(|e| format!("pose: {e}"))?;
                let pose = if initial.mount.is_some() {
                    m.landed(oi, initial)
                } else {
                    let q = stable_orientation(&self.assets[&w.settled.objects[oi].1].physics.bbox, orientation(&initial));
                    m.landed(oi, pose_at(initial.pos, q))
                };
                let settle = (pose.mount.is_none() && pose.pos[1] > 0.0) || !m.riders_of(oi).is_empty();
                commit(&m, Move { poses: vec![(oi, pose)], drops: false }, settle, &id)
            }
            "mount" => {
                let to = match str_field(req, "to")? {
                    "floor" => None,
                    "ceiling" => Some(Mount::Ceiling),
                    "wall" => Some(Mount::Wall),
                    t => return Err(format!("mount: unknown place {t:?} (floor, ceiling or wall)")),
                };
                if w.scene.objects[oi].pose.mount == to {
                    return Ok(json!({"state": self.state()?, "selected": id}));
                }
                let pose = m.mounted_pose(oi, to)?;
                // back on the floor an upright object may fall over; what lay on it stays behind and drops
                let settle = to.is_none() || !m.riders_of(oi).is_empty();
                commit(&m, Move { poses: vec![(oi, pose)], drops: false }, settle, &id)
            }
            "remove" => {
                if w.scene.objects.len() == 1 {
                    return Err("The last object cannot be removed.".into());
                }
                let settle = !m.riders_of(oi).is_empty(); // what lay on it falls
                let mut scene = w.scene.clone();
                scene.objects.retain(|o| o.id != id);
                (scene, settle, None)
            }
            _ => return Err(format!("unknown op {op:?}")),
        };
        self.rebuild(scene, settle)?;
        Ok(json!({"state": self.state()?, "selected": selected}))
    }

    /// The object named by `req["object"]` and its index.
    fn object(&self, req: &Value) -> Result<(String, usize), String> {
        let id = str_field(req, "object")?;
        let w = self.world()?;
        let oi = w.settled.objects.iter().position(|o| o.0 == id).ok_or_else(|| format!("unknown object {id:?}"))?;
        Ok((id.to_string(), oi))
    }

    /// The press branch of movetool.rs `move_tool`.
    fn drag_start(&mut self, req: &Value) -> Result<Value, String> {
        let (object, oi) = self.object(req)?;
        let (o, d) = ray(req)?;
        let hit = vec3(field(req, "hit")?, "hit")?;
        let w = self.world()?;
        let m = Mover { sim: &w.settled, scene: &w.scene, assets: &self.assets };
        let frame = m.frame_of(oi);
        let start = plane_point((o, d), hit.y);
        let wall = (w.scene.objects[oi].pose.mount == Some(Mount::Wall)).then(|| {
            let wl = m.wall_of(frame.centre);
            let at = m.wall_hit(o, d, wl).map_or(hit, |h| h.1);
            let off = frame.centre - at;
            (wl, off.dot(wl.right()), off.y)
        });
        self.drag = Some(Drag { object, plane_y: hit.y, start, frame, plan: None, wall });
        Ok(json!({"ok": true}))
    }

    /// movetool.rs `drag_plan`.
    fn drag_move(&mut self, req: &Value) -> Result<Value, String> {
        let (o, dir) = ray(req)?;
        let delta = field(req, "delta_px")?;
        let delta = match delta.as_array().map(|a| a.iter().map(Value::as_f64).collect::<Vec<_>>()).as_deref() {
            Some([Some(x), Some(y)]) => (*x as f32, *y as f32),
            _ => return Err("\"delta_px\" must be [dx, dy]".into()),
        };
        let shift = field(req, "shift")?.as_bool().ok_or("\"shift\" must be true or false")?;
        let cam_right = vec3(field(req, "camera_right")?, "camera_right")?;
        let w = self.world()?;
        let d = self.drag.as_ref().ok_or("No drag in progress.")?;
        let oi = w.settled.objects.iter().position(|x| x.0 == d.object).ok_or("The dragged object is gone.")?;
        let m = Mover { sim: &w.settled, scene: &w.scene, assets: &self.assets };
        let (mut dq, mut target, mut wall) = (Rotation::IDENTITY, d.frame.centre, d.wall.map(|w| w.0));
        let hung = w.scene.objects[oi].pose.mount.is_some();
        if shift {
            // turn about the vertical axis (a hung object: its wall's normal); on the floor vertical motion also tips
            // about the camera's right axis
            dq = Rotation::from_axis_angle(m.turn_axis(oi), delta.0 * ROT_RAD_PER_PX);
            if !hung {
                let r = cam_right;
                dq *= Rotation::from_axis_angle(Vector::new(r.x, 0.0, r.z).normalize_or(Vector::X), delta.1 * ROT_RAD_PER_PX);
            }
        } else if let Some((wl, u, up)) = d.wall {
            // the grabbed point stays under the pointer, in the wall's own axes
            if let Some((hw, p)) = m.wall_hit(o, dir, wl) {
                wall = Some(hw);
                target = p + hw.right() * u;
                target.y = p.y + up;
            }
        } else if let Some(p) = plane_point((o, dir), d.plane_y)
            && let Some(s) = d.start {
                let off = p - s;
                target += Vector::new(off.x, 0.0, off.z);
            }
        let tipping = shift && !hung && delta.1 != 0.0;
        let mv = m.plan_stack(oi, dq, target, wall);
        let previews: Vec<Value> = mv.poses.iter().map(|(k, pose)| {
            let from = m.frame_of(*k);
            let bbox = &self.assets[&w.settled.objects[*k].1].physics.bbox;
            let (mut q, mut centre) = (orientation(pose), centre_of(bbox, pose));
            if *k == oi && tipping {
                // while dragging, show the tilt as asked; release still snaps to the nearest stable face
                q = (dq * from.q).normalize();
                centre.y = centre.y.max(half_of(bbox, q)[1]);
            }
            let dt = q * from.q.inverse();
            json!({"object": w.settled.objects[*k].0, "dt": [dt.x, dt.y, dt.z, dt.w], "old_centre": v3(from.centre),
                   "new_centre": v3(centre), "half": half_of(bbox, q), "stacking": pose.pos[1] > 0.0 && pose.mount.is_none()})
        }).collect();
        self.drag.as_mut().expect("checked above").plan = Some(mv);
        Ok(json!({"previews": previews}))
    }

    /// The release branch of movetool.rs `move_tool`: commit the planned move, or drop the drag.
    fn drag_end(&mut self, req: &Value) -> Result<Value, String> {
        let want = field(req, "commit")?.as_bool().ok_or("\"commit\" must be true or false")?;
        let Some(d) = self.drag.take() else { return Ok(json!({"cancelled": true})) };
        let (true, Some(mv)) = (want, d.plan.clone()) else { return Ok(json!({"cancelled": true})) };
        let w = self.world()?;
        let m = Mover { sim: &w.settled, scene: &w.scene, assets: &self.assets };
        let (scene, settle, selected) = commit(&m, mv, false, &d.object);
        if let Err(e) = self.rebuild(scene, settle) {
            self.drag = Some(d);
            return Err(e);
        }
        Ok(json!({"state": self.state()?, "selected": selected}))
    }

    fn detonate(&mut self, req: &Value) -> Result<Value, String> {
        let seed = field(req, "seed")?.as_u64().and_then(|s| u32::try_from(s).ok()).ok_or("\"seed\" must be a whole number 0..2^32")?;
        let charges: Vec<Charge> = serde_json::from_value(field(req, "charges")?.clone()).map_err(|e| format!("charges: {e}"))?;
        let out = PathBuf::from(str_field(req, "out")?);
        let w = self.world()?;
        for ch in &charges {
            let id = format!("{}/{}", ch.object, ch.chunk);
            if !w.settled.pieces.values().any(|p| p.id == id) {
                return Err(format!("charge on unknown chunk {id}"));
            }
        }
        let mut sim = w.settled.snapshot();
        sim.reseed(seed);
        let blasts: Vec<Value> = charges.iter().map(|ch| {
            let id = format!("{}/{}", ch.object, ch.chunk);
            let pc = sim.pieces.values().find(|p| p.id == id).expect("checked above");
            let pose = sim.world.bodies[sim.bodies[pc.body].rb].position();
            let p = pose.transform_point(Vector::new(ch.point[0], ch.point[1], ch.point[2]));
            json!({"p": [p.x, p.y, p.z], "yield": ch.yld, "type": ch.kind})
        }).collect();
        if charges.is_empty() {
            record_now(&mut sim);
        } else {
            sim.detonate(&charges);
            while sim.phase == Phase::Live {
                sim.tick();
            }
        }
        let scene = Scene { seed, charges, ..w.scene.clone() };
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        write(&out, &sim, &scene, &self.assets, blasts)?;
        Ok(json!({"ok": true, "steps": sim.frames.len()}))
    }

    /// STATE (see the top of this file).
    fn state(&self) -> Result<Value, String> {
        let w = self.world()?;
        let sim = &w.settled;
        let m = Mover { sim, scene: &w.scene, assets: &self.assets };
        let order: Vec<usize> = sim.order.iter().copied().filter(|&i| sim.bodies[i].alive).collect();
        let poses: Vec<[f32; 7]> = order.iter().map(|&i| body_pose(sim, i)).collect();
        let mut pieces: Vec<&Piece> = sim.pieces.values().collect();
        pieces.sort_by(|a, b| a.id.cmp(&b.id));
        let pieces: Vec<Value> = pieces.iter().map(|p| json!({"id": p.id, "object": sim.objects[p.object].0, "chunk": p.chunk,
            "part": p.part, "kind": p.kind, "mass": p.mass, "fragment": null})).collect();
        let mut frames = Map::new();
        for (oi, o) in w.scene.objects.iter().enumerate() {
            let f = m.frame_of(oi);
            let b = m.world_box(oi);
            let wall = (o.pose.mount == Some(Mount::Wall)).then(|| {
                let wl = m.wall_of(f.centre);
                format!("{}{}", if wl.axis == 0 { "x" } else { "z" }, if wl.sign > 0.0 { "+" } else { "-" })
            });
            frames.insert(o.id.clone(), json!({"centre": v3(f.centre), "q": [f.q.x, f.q.y, f.q.z, f.q.w],
                "box": [v3(b.lo), v3(b.hi)], "mount": o.pose.mount, "wall": wall}));
        }
        Ok(json!({
            "objects": w.scene.objects,
            "bodies": order.iter().map(|&i| body_json(sim, &self.assets, i)).collect::<Vec<_>>(),
            "poses": poses, "pieces": pieces, "frames": frames,
            "settle_steps": sim.settle_steps, "seed": sim.seed(),
        }))
    }
}

/// movetool.rs `turn_by`: turn object `oi` by `d` about its centre.
fn turn_by(m: &Mover, oi: usize, d: Rotation) -> Move {
    m.plan_stack(oi, d, m.frame_of(oi).centre, None)
}

/// movetool.rs `commit_with`: the scene after `mv`, whether rebuilding it must settle, and the selection (`id`).
fn commit(m: &Mover, mv: Move, settle: bool, id: &str) -> (Scene, bool, Option<String>) {
    let poses = m.apply_move(&mv);
    let mut scene = m.scene.clone();
    for (o, p) in scene.objects.iter_mut().zip(poses) {
        o.pose = p;
    }
    (scene, settle || mv.drops, Some(id.to_string()))
}

/// Where the ray crosses the horizontal plane at height `y` (movetool.rs).
fn plane_point((o, d): (Vector, Vector), y: f32) -> Option<Vector> {
    if d.y.abs() < 1e-6 {
        return None;
    }
    let t = (y - o.y) / d.y;
    (t > 0.0).then(|| o + d * t)
}

fn v3(v: Vector) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn field<'a>(req: &'a Value, k: &str) -> Result<&'a Value, String> {
    req.get(k).filter(|v| !v.is_null()).ok_or_else(|| format!("missing \"{k}\""))
}

fn str_field<'a>(req: &'a Value, k: &str) -> Result<&'a str, String> {
    field(req, k)?.as_str().ok_or_else(|| format!("\"{k}\" must be a string"))
}

fn vec3(v: &Value, what: &str) -> Result<Vector, String> {
    match v.as_array().map(|a| a.iter().map(Value::as_f64).collect::<Vec<_>>()).as_deref() {
        Some([Some(x), Some(y), Some(z)]) => Ok(Vector::new(*x as f32, *y as f32, *z as f32)),
        _ => Err(format!("\"{what}\" must be [x, y, z]")),
    }
}

fn ray(req: &Value) -> Result<(Vector, Vector), String> {
    let r = field(req, "ray")?;
    Ok((vec3(field(r, "o")?, "ray.o")?, vec3(field(r, "d")?, "ray.d")?))
}

fn body_pose(sim: &Sim, i: usize) -> [f32; 7] {
    let b = &sim.world.bodies[sim.bodies[i].rb];
    let (t, q) = (b.translation(), b.rotation());
    [t.x, t.y, t.z, q.x, q.y, q.z, q.w]
}

/// Body `i` of `sim` as result.json and STATE list it.
fn body_json(sim: &Sim, assets: &HashMap<String, Asset>, i: usize) -> Value {
    let w = &sim.bodies[i];
    let mut ids: Vec<&Piece> = w.pieces.iter().map(|h| &sim.pieces[h]).collect();
    ids.sort_by(|a, b| a.id.cmp(&b.id));
    let ph = &assets[&sim.objects[w.object].1].physics;
    let path = ph.chunks.iter().find(|c| c.node == ids[0].chunk).map(|c| ph.bodies[c.body].path.clone()).unwrap_or_default();
    let com = sim.world.bodies[w.rb].center_of_mass();
    json!({"key": ids[0].id, "object": sim.objects[w.object].0, "path": path,
           "pieces": ids.iter().map(|p| &p.id).collect::<Vec<_>>(), "mass": ids.iter().map(|p| p.mass).sum::<f32>(),
           "com": [com.x, com.y, com.z]})
}

/// The settled poses as the only frame (detonate() records the first frame itself).
fn record_now(sim: &mut Sim) {
    let f = sim.order.iter().map(|&i| body_pose(sim, i)).collect();
    sim.frames.push(f);
}

fn write(out: &Path, sim: &Sim, scene: &Scene, assets: &HashMap<String, Asset>, blasts: Vec<Value>) -> Result<(), String> {
    let object_id = |oi: usize| sim.objects[oi].0.clone();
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
            let inner = p.geom.inner.iter().filter(|&&b| b).count();
            json!({"pos": pos, "vertices": n, "idx": idx, "indices": p.geom.idx.len(), "inner": inner})
        };
        json!({"id": p.id, "object": object_id(p.object), "chunk": p.chunk, "part": p.part, "kind": p.kind,
               "mass": p.mass, "fragment": fragment})
    }).collect();
    let bodies: Vec<Value> = sim.order.iter().map(|&i| body_json(sim, assets, i)).collect();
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

fn save(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests;
