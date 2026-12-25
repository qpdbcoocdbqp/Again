//! Boom, native: an empty room (or a scene from a JSON file), settled, blown up and replayed (phase 1 of the desktop version).
//!
//! Run from native/: cargo run --release -p boom-app [-- scene.json]   (default: an empty room; add objects from the Library)
//! Control panel at the bottom. Top row: Detonate, Replay / Pause, Again (same seed), New seed, Aim
//! and a replay bar (click or drag to seek). Second row (charges): Surface / Inside, Blast / Shaped, yield - / +, Undo, Clear.
//! Keys: Space detonate / replay, R again, N new seed, Backspace aim, I surface / inside, T blast / shaped,
//! Ctrl+Z undo, Delete clear (Move tool: remove the object).
//! Row 1 also has the Charge / Move tools (keys C / M) and the Library window (L: search the catalog, download,
//! add to the scene, delete). Move tool (row 2 shows its buttons): drag an object to slide it (onto another one to
//! stack it), Shift+drag to turn / tip it, Flip, Turn, Reset pose, Remove (Delete); on release the object is placed at once (tipping it, or a new object, still settles).
//! Mouse: left drag orbit, right drag pan, wheel zoom (drags that start on the panel do not move the camera).
//! While aiming a left click puts a charge on the object under the pointer (or removes the charge it hits); a right
//! click removes the charge under the pointer. A dot shows where the charge would go.
//! BOOM_SHOTS=<dir>: self-test, saves aim / live / done / replay screenshots there and exits.
//! BOOM_BENCH=1, BOOM_FX_SHOTS=<dir>: frame times and screenshots of a detonation (see bench.rs). BOOM_NOVSYNC=1: no vsync.
use bevy::asset::RenderAssetUsages;
use bevy::diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin};
use bevy::input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll};
use bevy::mesh::Indices;
use bevy::prelude::*;
use bevy::render::render_resource::PrimitiveTopology;
use bevy::render::renderer::RenderAdapterInfo;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::ui::RelativeCursorPosition;
use bevy::window::{CursorIcon, PresentMode, PrimaryWindow, SystemCursorIcon};
mod bench;
mod bottom;
mod fx;
mod import;
mod libui;
mod look;
mod materials;
mod movetool;
mod sound;
mod weather;
use bevy::render::settings::{PowerPreference, RenderCreation, WgpuSettings};
use bevy::render::RenderPlugin;
use bevy::winit::{UpdateMode, WinitSettings};
use boom_core::asset::Asset;
use boom_core::pick::ray_sphere;
use boom_core::sim::{Charge, Mount, Phase, Pose3, Scene, Sim, DT};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

// Hybrid-GPU laptops run the program on the discrete GPU (exported by build.rs).
#[allow(non_upper_case_globals, reason = "names fixed by the NVIDIA / AMD drivers")]
#[unsafe(no_mangle)]
#[used]
pub static NvOptimusEnablement: u32 = 1;
#[allow(non_upper_case_globals, reason = "names fixed by the NVIDIA / AMD drivers")]
#[unsafe(no_mangle)]
#[used]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

const STEP_BUDGET_MS: f64 = 12.0; // physics time per frame while the explosion plays (one step always runs)
const MAX_CHARGES: usize = 8; // sandbox rules of the web version
const MAX_YIELD: f32 = 2.0;
const YIELD_STEP: f32 = 0.05;
const MARKER_R: f32 = 0.04; // pick radius of a placed charge
const CLICK_PX: f32 = 5.0; // a press that moves further than this is a drag, not a click
/// Playback speeds of the explosion and its replay (the Speed button steps through them).
const SPEEDS: [f32; 4] = [0.25, 0.5, 1.0, 2.0];
/// A click or hover that misses everything looks this far around (pixels, rings of SNAP_DIRS rays, nearest first), so
/// a click beside a thin object (the bamboo pole) still lands on it.
const SNAP_PX: [f32; 3] = [4.0, 8.0, 12.0];
const SNAP_DIRS: usize = 8;

/// The speed after `s` in SPEEDS (back to the slowest after the fastest).
fn next_speed(s: f32) -> f32 {
    SPEEDS.iter().copied().find(|&v| v > s + 1e-3).unwrap_or(SPEEDS[0])
}
const HOVER_EVERY: f64 = 0.08; // seconds between hover picks (a pick walks every triangle the ray's boxes touch)
const PANEL_BG: Color = Color::srgba(0.08, 0.09, 0.11, 0.88);
const BUTTON_BG: Color = Color::srgb(0.26, 0.28, 0.33);
const BUTTON_HOVER: Color = Color::srgb(0.32, 0.35, 0.40);
const BUTTON_PRESS: Color = Color::srgb(0.40, 0.55, 0.85);
const BUTTON_ON: Color = Color::srgb(0.25, 0.42, 0.70); // the scene that is open
const BUTTON_OFF: Color = Color::srgb(0.12, 0.13, 0.15); // not available now
const TEXT_ON: Color = Color::srgb(0.93, 0.94, 0.96);
const TEXT_OFF: Color = Color::srgb(0.40, 0.42, 0.46);
const NOTE: Color = Color::srgb(1.0, 0.80, 0.45); // a message to the player

/// Everything the player can do, from a key or a panel button.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    Detonate,
    Replay, // start, pause or resume the replay
    Again,  // the same explosion again (same seed)
    NewSeed,
    Aim, // back to the settled scene
    Tool(Tool),
    Flip,
    Turn,
    ResetPose,
    Remove,
    Mount(Option<Mount>), // where the selected object is: floor (None), ceiling or wall
    Library, // open / close the library window (handled where the Library resource is)
    Help,    // the key list and debug numbers
    InnerColliders, // colliders hidden inside their body take part in contacts or not
    Placement(Placement),
    Kind(Kind),
    Yield(i32), // steps of YIELD_STEP
    Undo,
    Clear,
    Sky,     // the next sky (clear, rain, snow, storm, hail, fog, sand, heat)
    Wind,    // the next wind strength
    WindDir, // turn the wind 45 degrees
    Speed,   // the next playback speed (SPEEDS)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tool {
    Charge,
    Move,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Placement {
    Surface,
    Inside,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Blast,
    Shaped,
}

impl Kind {
    fn name(self) -> &'static str {
        match self { Kind::Blast => "blast", Kind::Shaped => "shaped" }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Aim,
    Live,
    Done,
}

#[derive(Resource)]
struct Game {
    data: PathBuf,
    scene_path: PathBuf,
    scene: Scene,
    tool: Tool,
    selected: Option<String>, // object id, Move tool
    initial: HashMap<String, Pose3>, // poses the objects started with (Reset pose)
    drag: Option<movetool::Drag>,
    preview: Vec<movetool::Preview>, // how the dragged object (and what lies on it) is drawn
    cam_right: Vec3, // horizontal unit vector to the camera's right (Flip tips the object about it)
    charges: Vec<Charge>,
    placement: Placement,
    kind: Kind,
    yld: f32,
    hover: Option<([f32; 3], bool)>, // where a click would put a charge (world point), inside or not
    hover_aim: Option<(usize, [f32; 3])>, // the object under the hover point (scene index) and the surface normal (world)
    speed: f32, // how fast the explosion and its replay run (1 = real time)
    note: String, // last thing the player should know (rejected click)
    dirty: bool, // the player changed the scene (charges, objects): opening another scene needs a confirmation
    pending: Option<movetool::Pending>, // slow work waiting to run
    history: Vec<movetool::Snapshot>, // Undo in the Move tool
    help: bool,
    panel_h: f32, // height of the bottom panel in logical pixels
    hot: Option<usize>, // the charge whose list entry the pointer is on
    hover_obj: bool, // Move tool: the pointer is over an object
    assets: HashMap<String, Asset>,
    settled: Sim,
    sim: Sim,
    mode: Mode,
    acc: f64,
    replay: Option<Replay>,
    step_ms: f64, // physics time per step, smoothed
    rebuild: bool,
    refocus: bool, // a new scene was opened: frame it with the camera
    needs_settle: bool, // the next rebuild must settle (a new object drops)
    materials: materials::Cache,
    meshes: HashMap<String, Handle<Mesh>>,
    blasts: Vec<fx::Blast>, // the charges of the last detonation, as they went off (for the effects)
}

struct Replay {
    t: f64,
    playing: bool,
}

#[derive(Component)]
struct BodyVis(usize); // position in sim.order

#[derive(Component)]
struct Hud;

#[derive(Resource)]
struct Orbit {
    target: Vec3,
    yaw: f32,
    pitch: f32,
    dist: f32,
}

fn load_scene(path: &Path) -> Result<Scene, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

impl Game {
    /// The start: an empty room.
    fn empty(data: PathBuf) -> Game {
        Game::build(data, PathBuf::new(), Scene { seed: 42, charges: vec![], objects: vec![], room: None, skip_covered: false, weather: Default::default() })
    }

    fn open(data: PathBuf, scene_path: PathBuf) -> Game {
        // a scene that cannot be read starts the empty room instead, saying why
        let mut scene = match load_scene(&scene_path) {
            Ok(s) => s,
            Err(e) => {
                error!("{e}");
                let mut g = Game::empty(data);
                g.note = format!("Could not open the scene: {e}");
                return g;
            }
        };
        scene.skip_covered |= std::env::var_os("BOOM_SKIP_COVERED").is_some(); // for measuring
        Game::build(data, scene_path, scene)
    }

    fn build(data: PathBuf, scene_path: PathBuf, mut scene: Scene) -> Game {
        // objects whose asset cannot be loaded (not downloaded, or broken) are left out, with their charges
        let mut assets = HashMap::new();
        let mut missing: Vec<String> = vec![];
        for o in &scene.objects {
            if !assets.contains_key(&o.asset) && !missing.contains(&o.asset) {
                match Asset::load(&data.join(&o.asset)) {
                    Ok(a) => { assets.insert(o.asset.clone(), a); }
                    Err(e) => { error!("{}: {e}", o.asset); missing.push(o.asset.clone()); }
                }
            }
        }
        let left_out: HashSet<String> = scene.objects.iter().filter(|o| missing.contains(&o.asset)).map(|o| o.id.clone()).collect();
        scene.objects.retain(|o| !left_out.contains(&o.id));
        scene.charges.retain(|c| !left_out.contains(&c.object));
        let t = Instant::now();
        let settled = Sim::new(&scene, &assets);
        info!("{}: settled in {} steps, {:.0} ms", scene_path.display(), settled.settle_steps, t.elapsed().as_secs_f64() * 1e3);
        let sim = settled.snapshot();
        let charges = scene.charges.clone();
        let initial = scene.objects.iter().map(|o| (o.id.clone(), o.pose.clone())).collect();
        let selected = (scene.objects.len() == 1).then(|| scene.objects[0].id.clone());
        let mut game = Game { data, scene_path, scene, tool: Tool::Charge, selected, initial, drag: None, preview: vec![], cam_right: Vec3::X, charges, placement: Placement::Surface, kind: Kind::Blast, yld: 0.5, hover: None, hover_aim: None, speed: 1.0,
            note: String::new(), dirty: false, pending: None, history: vec![], help: false, panel_h: 92.0, hot: None,
            hover_obj: false, assets, settled, sim, mode: Mode::Aim, acc: 0.0, replay: None, step_ms: 0.0, rebuild: true,
            refocus: true, needs_settle: false, materials: Default::default(), meshes: HashMap::new(), blasts: vec![] };
        game.normalise();
        if !missing.is_empty() {
            game.note = format!("Left out {} object(s): asset not found or broken: {} (download it from the Library)", left_out.len(), missing.join(", "));
        }
        game
    }

    /// A charge on the second object's first chunk (the first object if there is only one): the self-test's.
    fn default_charge(&self) -> Charge {
        let o = &self.scene.objects[1.min(self.scene.objects.len().saturating_sub(1))];
        self.sim.charge_at(&o.id, "c0", "blast", 0.5)
    }

    fn place(&mut self, c: Charge) {
        if self.charges.len() >= MAX_CHARGES {
            self.note = format!("At most {MAX_CHARGES} charges: remove one first (click it, or Undo).");
        } else {
            self.note.clear();
            self.charges.push(c);
            self.dirty = true;
        }
    }

    fn remove(&mut self, i: usize) {
        if self.mode == Mode::Aim && i < self.charges.len() {
            self.charges.remove(i);
            self.hot = None;
            self.note.clear();
            self.dirty = true;
        }
    }

    /// Why a click on the scene does nothing now, if it does not.
    fn not_aiming(&mut self) -> bool {
        match self.mode {
            Mode::Aim => false,
            Mode::Live => { self.note = "The explosion is running: wait for it to end.".into(); true }
            Mode::Done => { self.note = "The explosion is over: press Reset (Backspace) to place charges again.".into(); true }
        }
    }

    /// World position of charge `i` while aiming.
    fn marker_pos(&self, i: usize) -> Option<[f32; 3]> {
        self.sim.charge_world(&self.charges[i])
    }

    /// The charge under the ray: an inside one wins over anything, a surface one only if it is not behind the surface
    /// at `shell` (distance of the first hit). Returns its index.
    fn marker_hit(&self, o: [f32; 3], d: [f32; 3], shell: Option<f32>) -> Option<usize> {
        let mut best: Option<(bool, f32, usize)> = None;
        for (i, c) in self.charges.iter().enumerate() {
            let Some(p) = self.marker_pos(i) else { continue };
            let Some(t) = ray_sphere(o, d, p, MARKER_R) else { continue };
            if !c.inside && shell.is_some_and(|s| t > s + MARKER_R) {
                continue;
            }
            let cand = (c.inside, t, i);
            if best.is_none_or(|b| (cand.0, -cand.1) > (b.0, -b.1)) {
                best = Some(cand);
            }
        }
        best.map(|b| b.2)
    }

    /// Left click at the ray: remove the charge it hits, else put a new one on the surface (or inside) it meets.
    fn click(&mut self, o: [f32; 3], d: [f32; 3]) {
        if self.not_aiming() {
            return;
        }
        let inside = self.placement == Placement::Inside;
        let hit = if inside { self.sim.pick_inside(o, d) } else { self.sim.pick(o, d) };
        let shell = self.sim.pick(o, d).map(|h| h.dist);
        if let Some(i) = self.marker_hit(o, d, shell) {
            self.remove(i);
        } else if let Some(h) = hit {
            self.place(h.charge(self.kind.name(), self.yld));
        }
    }

    fn right_click(&mut self, o: [f32; 3], d: [f32; 3]) {
        if self.mode == Mode::Aim {
            let shell = self.sim.pick(o, d).map(|h| h.dist);
            if let Some(i) = self.marker_hit(o, d, shell) {
                self.remove(i);
            }
        }
    }

    fn hover_at(&mut self, o: [f32; 3], d: [f32; 3]) {
        self.hover = None;
        if self.mode != Mode::Aim {
            return;
        }
        let inside = self.placement == Placement::Inside;
        let hit = if inside { self.sim.pick_inside(o, d) } else { self.sim.pick(o, d) };
        let shell = self.sim.pick(o, d).map(|h| h.dist);
        self.hover_aim = None;
        if self.marker_hit(o, d, shell).is_none() {
            self.hover = hit.as_ref().map(|h| (h.world, inside));
            self.hover_aim = hit.and_then(|h| {
                let oi = self.scene.objects.iter().position(|ob| ob.id == h.object)?;
                let r = self.sim.world.bodies[self.sim.bodies[h.body].rb].rotation();
                let rot = Quat::from_xyzw(r.x, r.y, r.z, r.w); // rapier's glam is not bevy's
                Some((oi, (rot * Vec3::from_array(h.normal)).to_array()))
            });
        }
    }

    /// Whether a click along the ray would do something: hit a charge marker or a surface.
    fn aims_at_something(&self, o: [f32; 3], d: [f32; 3]) -> bool {
        let shell = self.sim.pick(o, d).map(|h| h.dist);
        shell.is_some() || self.marker_hit(o, d, None).is_some()
            || (self.placement == Placement::Inside && self.sim.pick_inside(o, d).is_some())
    }

    fn detonate(&mut self, seed: u32) {
        self.sim = self.settled.snapshot();
        self.sim.weather = self.scene.weather; // its wind blows during the explosion
        // fragment ids (`chunk.i`) come again in every explosion with other shapes (another seed or other charges):
        // drop the fragment meshes of the last one, or rebuild would draw them for the new fragments
        self.meshes.retain(|k, _| !k.contains('.'));
        if seed != self.sim.seed() {
            self.sim.reseed(seed);
        }
        let ch = self.charges.clone();
        self.blasts = ch.iter().filter_map(|c| self.blast(c)).collect();
        self.sim.detonate(&ch);
        self.mode = Mode::Live;
        self.acc = 0.0;
        self.replay = None;
        self.rebuild = true;
    }

    /// Charge `c` as it goes off (before the detonation): where it is and which way it points, in the world.
    fn blast(&self, c: &Charge) -> Option<fx::Blast> {
        let p = self.sim.charge_world(c)?;
        let id = format!("{}/{}", c.object, c.chunk);
        let pc = self.sim.pieces.values().find(|pc| pc.id == id)?;
        let rot = Quat::from_array(self.sim.world.bodies[self.sim.bodies[pc.body].rb].rotation().to_array());
        let dir = (rot * -Vec3::from_array(c.normal)).normalize_or(Vec3::NEG_Y);
        Some(fx::Blast { p: Vec3::from_array(p), dir, yld: c.yld, shaped: c.kind == "shaped" })
    }

    /// Whether `a` does something now (panel buttons are greyed out otherwise).
    fn can(&self, a: Action) -> bool {
        if self.pending.is_some() {
            return false;
        }
        match a {
            Action::Detonate => self.mode == Mode::Aim && !self.charges.is_empty(),
            Action::Replay => self.mode == Mode::Done,
            Action::Again => self.mode != Mode::Aim,
            Action::NewSeed => self.mode != Mode::Live,
            Action::Aim => self.mode != Mode::Aim,
            Action::Placement(_) | Action::Kind(_) | Action::Yield(_) => self.mode == Mode::Aim,
            Action::Undo if self.tool == Tool::Move => self.mode == Mode::Aim && !self.history.is_empty(),
            Action::Undo | Action::Clear => self.mode == Mode::Aim && !self.charges.is_empty(),
            Action::Tool(_) | Action::Library | Action::Help => true,
            Action::InnerColliders => self.mode != Mode::Live,
            Action::Flip => self.mode == Mode::Aim && self.selection().is_some_and(|(_, oi)| self.scene.objects[oi].pose.mount != Some(Mount::Ceiling)),
            Action::Turn | Action::ResetPose => self.mode == Mode::Aim && self.selection().is_some(),
            Action::Remove => self.mode == Mode::Aim && self.selected.is_some(),
            Action::Mount(_) => self.mode == Mode::Aim && self.selection().is_some(),
            Action::Sky | Action::Wind | Action::WindDir => self.mode != Mode::Live,
            Action::Speed => true,
        }
    }

    /// Whether `a` is the option in force (its button is drawn highlighted).
    fn selected(&self, a: Action) -> bool {
        match a {
            Action::Placement(p) => self.placement == p,
            Action::Kind(k) => self.kind == k,
            Action::Tool(t) => self.tool == t,
            Action::InnerColliders => !self.scene.skip_covered,
            Action::Mount(to) => self.selection().is_some_and(|(_, oi)| self.scene.objects[oi].pose.mount == to),
            _ => false,
        }
    }

    fn act(&mut self, a: Action) {
        if !self.can(a) {
            return;
        }
        if !matches!(a, Action::Help | Action::Library) {
            self.note.clear();
        }
        match a {
            Action::Detonate | Action::Again => { let s = self.sim.seed(); self.detonate(s) }
            Action::NewSeed => { let s = self.sim.seed().wrapping_add(1); self.detonate(s) }
            Action::Aim => self.reset(),
            Action::Replay => {
                let last = self.last_frame();
                match &mut self.replay {
                    Some(r) if r.playing => r.playing = false,
                    Some(r) if r.t / (DT as f64) < last => r.playing = true,
                    _ => self.replay = Some(Replay { t: 0.0, playing: true }),
                }
            }
            Action::Tool(t) => { self.tool = t; self.hover = None; }
            Action::Flip => self.flip(),
            Action::Turn => self.turn(),
            Action::ResetPose => self.reset_pose(),
            Action::Remove => self.remove_selected(),
            Action::Mount(to) => self.mount_selected(to),
            Action::Library => {}
            Action::Help => self.help = !self.help,
            Action::InnerColliders => self.toggle_inner_colliders(),
            Action::Placement(p) => self.placement = p,
            Action::Kind(k) => self.kind = k,
            Action::Yield(n) => self.yld = (self.yld + n as f32 * YIELD_STEP).clamp(YIELD_STEP, MAX_YIELD),
            Action::Undo if self.tool == Tool::Move => self.undo_move(),
            Action::Undo => { let n = self.charges.len(); self.remove(n - 1) }
            Action::Clear => { self.charges.clear(); self.hot = None; self.dirty = true; }
            Action::Sky => self.scene.weather.sky = weather::next_sky(self.scene.weather.sky),
            Action::Wind => self.scene.weather.wind_mps = weather::next_wind(self.scene.weather.wind_mps),
            Action::WindDir => self.scene.weather.wind_dir_deg = (self.scene.weather.wind_dir_deg + 45.0).rem_euclid(360.0),
            Action::Speed => self.speed = next_speed(self.speed),
        }
    }

    fn last_frame(&self) -> f64 {
        self.sim.frames.len().saturating_sub(1) as f64
    }

    /// Replay position (0..1) and its time in seconds; the end of the explosion when no replay runs.
    fn progress(&self) -> (f64, f64) {
        let total = self.last_frame() * DT as f64;
        match (self.mode, &self.replay) {
            (Mode::Done, Some(r)) if total > 0.0 => (r.t / total, r.t),
            (Mode::Done, None) => (1.0, total),
            _ => (0.0, 0.0),
        }
    }

    fn reset(&mut self) {
        self.note.clear();
        let seed = self.sim.seed();
        self.sim = self.settled.snapshot();
        self.sim.reseed(seed);
        self.mode = Mode::Aim;
        self.replay = None;
        self.rebuild = true;
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let data = std::env::var_os("BOOM_DATA").map(PathBuf::from).unwrap_or_else(|| root.join("../data"));
    let scene = std::env::args().nth(1).map(PathBuf::from);
    let library = libui::Library::new(data.clone(), data.parent().map(PathBuf::from).unwrap_or_default());
    let game = match scene {
        Some(path) => Game::open(data, path),
        None => Game::empty(data),
    };
    let mut app = App::new();
    // the self-tests count frames, so they keep the default (every refresh of the display)
    let self_test = |vars: &[&str]| vars.iter().any(|v| std::env::var_os(v).is_some());
    if !self_test(&["BOOM_SHOTS", "BOOM_DRIVE", "BOOM_UNCAPPED", "BOOM_BENCH", "BOOM_FX_SHOTS"]) {
        app.add_systems(Last, frame_rate);
    }
    if std::env::var_os("BOOM_PERF").is_some() {
        app.add_systems(Last, perf);
    }
    // the window opens under the others, games and self-tests alike
    app.add_observer(bottom::on_window_made);
    if std::env::var_os("BOOM_BENCH").is_some() {
        app.add_systems(Last, bench::bench);
    }
    if std::env::var_os("BOOM_FX_SHOTS").is_some() {
        app.add_systems(Last, bench::fx_shots);
    }
    // the frame-time self-tests measure what the GPU can do, not the display's refresh
    let present_mode = if self_test(&["BOOM_NOVSYNC", "BOOM_BENCH"]) { PresentMode::AutoNoVsync } else { PresentMode::default() };
    if let Some(dir) = std::env::var_os("BOOM_SHOTS") {
        std::fs::create_dir_all(&dir).expect("BOOM_SHOTS: cannot create the screenshot folder");
        app.insert_resource(Shots { dir: PathBuf::from(dir), frame: 0, stage: 0, at: 0 }).add_systems(Last, shots);
    }
    app
        .add_plugins((
            DefaultPlugins
                .set(RenderPlugin {
                    // ask for the discrete GPU explicitly (also wgpu's default here; WGPU_POWER_PREF overrides it)
                    render_creation: RenderCreation::Automatic(Box::new(WgpuSettings {
                        power_preference: PowerPreference::HighPerformance,
                        ..default()
                    })),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window { title: "Boom (native)".into(), resolution: std::env::var("BOOM_WINDOW").ok().and_then(|v| { let (w, h) = v.split_once('x')?; Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)) })
                        .unwrap_or((1366, 768)).into(), present_mode,
                        // open without taking the focus; `bottom` sends it under the other windows as it appears
                        focused: false, ..default() }),
                    ..default()
                }),
            FrameTimeDiagnosticsPlugin::default(),
        ))
        .insert_resource(ClearColor(look::BACKDROP))
        .insert_resource(game)
        .insert_resource(library)
        .add_plugins(import::ImportPlugin) // after the Game resource: drop a .glb on the window, Library > Import glb...
        .add_plugins(sound::SoundPlugin)
        .add_plugins(weather::WeatherPlugin)
        .add_systems(Startup, setup)
        .add_systems(PreUpdate, drive.after(bevy::input::InputSystems).run_if(|| std::env::var_os("BOOM_DRIVE").is_some()))
        .add_systems(Update, (
            (run_pending, libui::typing, libui::wheel_and_outside, keys, panel_buttons, libui::actions, libui::watch_jobs, step, rebuild, sync_bodies, movetool::move_tool, orbit, pointer).chain(),
            (chip_hover, yield_bar, panel_style, tool_rows, replay_bar, hud, look::room, look::fit_shadows, fx::shake_camera, fx::update, fx::update_extras, draw_markers, dots, panel_layout, busy_overlay, cursor_icon, weather_labels, speed_label).chain(),
            (chips, libui::view, libui::style, libui::button_label).chain(),
        ).chain())
        .run();
}

/// Camera framing a scene: around the objects' centre, far enough to see them all.
fn framing(scene: &Scene) -> Orbit {
    let n = scene.objects.len().max(1) as f32;
    let c = scene.objects.iter().fold(Vec3::ZERO, |s, o| s + Vec3::from(o.pose.pos)) / n;
    let span = scene.objects.iter().map(|o| (Vec3::from(o.pose.pos) - c).length()).fold(0.0, f32::max);
    Orbit { target: c + Vec3::Y * 0.4, yaw: 0.6, pitch: 0.35, dist: if scene.objects.is_empty() { 9.0 } else { (span * 2.0 + 3.0).max(3.0) } }
}

fn setup(mut commands: Commands, game: Res<Game>, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>) {
    // dots for the charges inside an object and the hover point: UI circles placed over the projected point, so they
    // show through the shell (gizmos cannot: a negative depth bias hides them in this Bevy)
    for slot in 0..=MAX_CHARGES {
        commands.spawn((Dot(slot), Node { position_type: PositionType::Absolute, display: Display::None, border_radius: BorderRadius::MAX, ..default() },
            BackgroundColor(Color::NONE)));
    }
    commands.insert_resource(framing(&game.scene));
    commands.insert_resource(Press::default());
    look::spawn_camera(&mut commands, &mut images);
    look::spawn_lights(&mut commands, look::room_size(&game));
    fx::spawn(&mut commands, &mut meshes, &mut materials, &mut images); // the room itself: look::room
    fx::spawn_extras(&mut commands, &mut meshes, &mut materials, &mut images);
    commands.spawn((Text::new(""), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(TEXT_ON), Hud,
        BackgroundColor(Color::srgba(0.08, 0.09, 0.11, 0.62)),
        Node { position_type: PositionType::Absolute, top: px(8), left: px(8), padding: UiRect::axes(px(10), px(6)), max_width: percent(94),
            border_radius: BorderRadius::all(px(6)), ..default() }));
    commands.spawn((BusyRoot, BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.35)),
        Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), justify_content: JustifyContent::Center,
            align_items: AlignItems::Center, display: Display::None, ..default() },
        children![(BusyText, Text::new(""), TextFont { font_size: FontSize::Px(26.0), ..default() }, TextColor(TEXT_ON))]));
    spawn_panel(&mut commands);
    libui::spawn(&mut commands);
}

#[derive(Component)]
struct UiAction(Action);

#[derive(Component)]
struct ReplayLabel; // the Replay / Pause / Play button's text

#[derive(Component)]
struct ReplayBar; // click or drag to seek

#[derive(Component)]
struct ReplayFill;

#[derive(Component)]
struct ReplayTime;

#[derive(Component)]
struct YieldLabel;

/// The text of the Speed button.
#[derive(Component)]
struct SpeedLabel;

/// The text of the sky (false) or the wind (true) button.
#[derive(Component)]
struct WeatherLabel(bool);

#[derive(Component)]
struct YieldBar; // click or drag to set the yield

#[derive(Component)]
struct YieldFill;

#[derive(Component)]
struct ToolRow(Tool); // the second panel row of a tool: shown while that tool is in use

#[derive(Component)]
struct MoveInfo;

#[derive(Component)]
struct ChargeList; // the charges placed (one chip each), or the last message

#[derive(Component)]
struct ChipAction(usize);

#[derive(Component)]
struct PanelRoot;

#[derive(Component)]
struct ReplayBox; // the replay bar and its time: only once the explosion is over

#[derive(Component)]
struct BusyRoot;

#[derive(Component)]
struct BusyText;

fn button(a: Action, label: &str, min_width: f32) -> impl Bundle {
    (
        Button,
        UiAction(a),
        Node {
            min_width: px(min_width),
            height: px(34),
            padding: UiRect::horizontal(px(12)),
            flex_shrink: 0.0,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border_radius: BorderRadius::all(px(6)),
            ..default()
        },
        BackgroundColor(BUTTON_BG),
        children![(Text::new(label), TextFont { font_size: FontSize::Px(15.0), ..default() }, TextColor(TEXT_ON))],
    )
}

/// A button whose text carries `marker`, for a system that keeps the text up to date.
fn labelled_button(a: Action, min_width: f32, marker: impl Component) -> impl Bundle {
    (
        Button,
        UiAction(a),
        Node { min_width: px(min_width), height: px(34), padding: UiRect::horizontal(px(12)), flex_shrink: 0.0, justify_content: JustifyContent::Center,
            align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
        BackgroundColor(BUTTON_BG),
        children![(Text::new(""), TextFont { font_size: FontSize::Px(15.0), ..default() }, TextColor(TEXT_ON), marker)],
    )
}

/// The Speed button says the playback speed.
fn speed_label(game: Res<Game>, mut q: Query<&mut Text, With<SpeedLabel>>) {
    let s = format!("Speed {}x [S]", game.speed);
    for mut t in &mut q {
        if t.0 != s {
            t.0 = s.clone();
        }
    }
}

/// The sky and wind buttons say what is in force.
fn weather_labels(game: Res<Game>, mut q: Query<(&mut Text, &WeatherLabel)>) {
    let w = &game.scene.weather;
    for (mut t, l) in &mut q {
        let s = if l.0 { format!("{} [G]", weather::wind_label(w)) } else { format!("Sky: {} [W]", weather::sky_label(w.sky)) };
        if t.0 != s {
            t.0 = s;
        }
    }
}

fn small_text(width: Val) -> impl Bundle {
    (Text::new(""), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(TEXT_ON), Node { min_width: width, ..default() })
}

fn spawn_panel(commands: &mut Commands) {
    let gap = || Node { width: px(10), flex_shrink: 0.0, ..default() };
    // rows wrap onto a second line when the window is narrow instead of squeezing the buttons
    let row = || Node { flex_direction: FlexDirection::Row, flex_wrap: FlexWrap::Wrap, align_items: AlignItems::Center, column_gap: px(8), row_gap: px(4),
        min_height: px(36), ..default() };
    commands.spawn((
        PanelRoot,
        Node {
            position_type: PositionType::Absolute,
            left: px(0),
            right: px(0),
            bottom: px(0),
            flex_direction: FlexDirection::Column,
            row_gap: px(4),
            padding: UiRect::axes(px(12), px(6)),
            ..default()
        },
        BackgroundColor(PANEL_BG),
        Interaction::default(), // the panel itself counts as UI: a drag starting on it leaves the camera alone
        children![
            (
                row(),
                children![
                    button(Action::Detonate, "Detonate [Space]", 120.0),
                    (
                        Button,
                        UiAction(Action::Replay),
                        Node { min_width: px(84), height: px(34), padding: UiRect::horizontal(px(12)), flex_shrink: 0.0, justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
                        BackgroundColor(BUTTON_BG),
                        children![(Text::new("Replay"), TextFont { font_size: FontSize::Px(15.0), ..default() }, TextColor(TEXT_ON), ReplayLabel)],
                    ),
                    labelled_button(Action::Speed, 96.0, SpeedLabel),
                    button(Action::Again, "Again [R]", 80.0),
                    button(Action::NewSeed, "New seed [N]", 100.0),
                    button(Action::Aim, "Reset [Bksp]", 100.0),
                    gap(),
                    button(Action::Tool(Tool::Charge), "Charge [C]", 90.0),
                    button(Action::Tool(Tool::Move), "Move [M]", 80.0),
                    (
                        Button,
                        UiAction(Action::Library),
                        Node { min_width: px(96), height: px(34), padding: UiRect::horizontal(px(12)), flex_shrink: 0.0, justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
                        BackgroundColor(BUTTON_BG),
                        children![(Text::new("Library [L]"), TextFont { font_size: FontSize::Px(15.0), ..default() }, TextColor(TEXT_ON), libui::LibButtonLabel)],
                    ),
                    gap(),
                    button(Action::InnerColliders, "Inner colliders [K]", 90.0),
                    button(Action::Help, "? [F1]", 40.0),
                    (
                        ReplayBox,
                        Node { flex_grow: 1.0, min_width: px(260), align_items: AlignItems::Center, column_gap: px(8), display: Display::None, ..default() },
                        children![
                            (
                                Button,
                                ReplayBar,
                                RelativeCursorPosition::default(),
                                Node { flex_grow: 1.0, height: px(12), border_radius: BorderRadius::all(px(6)), overflow: Overflow::clip(), ..default() },
                                BackgroundColor(Color::srgb(0.18, 0.19, 0.22)),
                                children![(ReplayFill, Node { width: percent(0), height: percent(100), ..default() }, BackgroundColor(BUTTON_PRESS))],
                            ),
                            (ReplayTime, small_text(px(120))),
                        ]
                    ),
                ]
            ),
            (
                row(),
                ToolRow(Tool::Move),
                children![
                    button(Action::Mount(None), "Floor", 56.0),
                    button(Action::Mount(Some(Mount::Ceiling)), "Ceiling", 72.0),
                    button(Action::Mount(Some(Mount::Wall)), "Wall", 56.0),
                    gap(),
                    button(Action::Flip, "Flip", 56.0),
                    button(Action::Turn, "Turn", 56.0),
                    button(Action::ResetPose, "Reset pose", 100.0),
                    button(Action::Undo, "Undo [Ctrl+Z]", 100.0),
                    button(Action::Remove, "Remove", 74.0),
                    gap(),
                    (MoveInfo, Text::new(""), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(TEXT_ON), Node { flex_grow: 1.0, min_width: px(260), ..default() }),
                ]
            ),
            (
                row(),
                ToolRow(Tool::Charge),
                children![
                    button(Action::Placement(Placement::Surface), "Surface", 76.0),
                    button(Action::Placement(Placement::Inside), "Inside [I]", 76.0),
                    gap(),
                    button(Action::Kind(Kind::Blast), "Blast", 62.0),
                    button(Action::Kind(Kind::Shaped), "Shaped [T]", 70.0),
                    gap(),
                    (YieldLabel, small_text(px(92))),
                    button(Action::Yield(-1), "-", 34.0),
                    (
                        Button,
                        YieldBar,
                        RelativeCursorPosition::default(),
                        Node { width: px(150), height: px(14), flex_shrink: 0.0, border_radius: BorderRadius::all(px(7)), overflow: Overflow::clip(), ..default() },
                        BackgroundColor(Color::srgb(0.18, 0.19, 0.22)),
                        children![(YieldFill, Node { width: percent(0), height: percent(100), ..default() }, BackgroundColor(Color::srgb(1.0, 0.57, 0.0)))],
                    ),
                    button(Action::Yield(1), "+", 34.0),
                    gap(),
                    button(Action::Undo, "Undo [Ctrl+Z]", 100.0),
                    button(Action::Clear, "Clear [Del]", 90.0),
                    gap(),
                    (ChargeList, Node { flex_grow: 1.0, min_width: px(260), flex_wrap: FlexWrap::Wrap, align_items: AlignItems::Center, column_gap: px(6), row_gap: px(4), ..default() }),
                ]
            ),
            (
                row(),
                children![
                    labelled_button(Action::Sky, 150.0, WeatherLabel(false)),
                    labelled_button(Action::Wind, 230.0, WeatherLabel(true)),
                    button(Action::WindDir, "Turn wind [H]", 110.0),
                ]
            ),
        ],
    ));
}

/// Panel buttons: act on a press (Shift makes the yield buttons step five times as far).
fn panel_buttons(q: Query<(&Interaction, &UiAction), Changed<Interaction>>, mut game: ResMut<Game>, mut lib: ResMut<libui::Library>, keys: Res<ButtonInput<KeyCode>>) {
    let pressed: Vec<Action> = q.iter().filter(|(i, _)| **i == Interaction::Pressed).map(|(_, a)| a.0).collect();
    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    for a in pressed {
        match a {
            Action::Library => lib.open = !lib.open,
            Action::Yield(n) if shift => game.act(Action::Yield(n * 5)),
            _ => game.act(a),
        }
    }
}

/// Show the second row of the tool in use, and say what the Move tool has selected.
fn tool_rows(game: Res<Game>, mut rows: Query<(&ToolRow, &mut Node)>, mut info: Query<&mut Text, With<MoveInfo>>) {
    for (r, mut n) in &mut rows {
        n.display = if r.0 == game.tool { Display::Flex } else { Display::None };
    }
    let msg = if !game.note.is_empty() { game.note.clone() } else if game.mode != Mode::Aim {
        "Press Reset (Backspace) to move objects again.".into()
    } else {
        match &game.selected {
            Some(id) if game.scene.objects.iter().any(|o| &o.id == id && o.pose.mount.is_some()) =>
                format!("{id} is hung: drag to slide it along the wall / ceiling, Shift+drag or Turn to spin it. A strong blast tears it off. Floor puts it back down."),
            Some(id) => format!("{id}: drag to slide (onto another object to stack), Shift+drag to turn / tip. Flip tips it 90 deg, Turn spins it 90 deg."),
            None => "Click an object to select it, then drag it. Floor / Ceiling / Wall hang the selected one. Click empty floor to deselect.".into(),
        }
    };
    for mut t in &mut info {
        if t.0 != msg {
            t.0 = msg.clone();
        }
    }
}

/// Button colours (greyed out when the action does nothing now, highlighted for the open scene) and the replay label.
#[allow(clippy::type_complexity, reason = "the Text queries must be disjoint, which takes the With/Without filters")]
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn panel_style(game: Res<Game>, mut buttons: Query<(&UiAction, &Interaction, &mut BackgroundColor, &Children)>,
    mut texts: Query<&mut TextColor>, mut label: Query<&mut Text, With<ReplayLabel>>,
    mut yield_label: Query<&mut Text, (With<YieldLabel>, Without<ReplayLabel>)>) {
    for (a, i, mut bg, children) in &mut buttons {
        let on = game.can(a.0);
        let current = game.selected(a.0);
        bg.0 = match (current, on, i) {
            (true, _, _) => BUTTON_ON,
            (_, false, _) => BUTTON_OFF,
            (_, true, Interaction::Pressed) => BUTTON_PRESS,
            (_, true, Interaction::Hovered) => BUTTON_HOVER,
            (_, true, Interaction::None) => BUTTON_BG,
        };
        for c in children {
            if let Ok(mut t) = texts.get_mut(*c) {
                t.0 = if on || current { TEXT_ON } else { TEXT_OFF };
            }
        }
    }
    let text = match &game.replay {
        Some(r) if r.playing => "Pause",
        Some(r) if r.t / (DT as f64) < game.last_frame() => "Play",
        _ => "Replay",
    };
    for mut t in &mut label {
        if t.0 != text {
            t.0 = text.into();
        }
    }
    for mut t in &mut yield_label {
        t.0 = format!("yield {:.2}", game.yld);
    }
}

/// Replay bar: shows the position; pressing or dragging on it seeks (and pauses) once the explosion is over.
fn replay_bar(mut game: ResMut<Game>, bar: Query<(&Interaction, &RelativeCursorPosition), With<ReplayBar>>,
    mut fill: Query<&mut Node, (With<ReplayFill>, Without<ReplayBox>)>, mut time: Query<&mut Text, With<ReplayTime>>,
    mut boxes: Query<&mut Node, With<ReplayBox>>) {
    for mut n in &mut boxes {
        n.display = if game.mode == Mode::Done { Display::Flex } else { Display::None };
    }
    for (i, rel) in &bar {
        if let (Interaction::Pressed, Mode::Done, Some(n)) = (*i, game.mode, rel.normalized) {
            let total = game.last_frame() * DT as f64;
            let t = ((n.x + 0.5).clamp(0.0, 1.0) as f64) * total;
            game.replay = Some(Replay { t, playing: false });
        }
    }
    let (f, t) = game.progress();
    for mut n in &mut fill {
        n.width = percent((f * 100.0) as f32);
    }
    let total = game.last_frame() * DT as f64;
    for mut txt in &mut time {
        txt.0 = if game.mode == Mode::Done { format!("{t:.2} / {total:.2} s") } else { String::new() };
    }
}

fn keys(input: Res<ButtonInput<KeyCode>>, mut game: ResMut<Game>, mut lib: ResMut<libui::Library>) {
    if input.just_pressed(KeyCode::KeyL) && !lib.open {
        lib.open = true;
        return;
    }
    if lib.open {
        return; // the keyboard goes to the search box
    }
    let mut acts = vec![];
    if input.just_pressed(KeyCode::F1) {
        acts.push(Action::Help);
    }
    let big = input.pressed(KeyCode::ShiftLeft) || input.pressed(KeyCode::ShiftRight);
    if input.just_pressed(KeyCode::BracketLeft) {
        acts.push(Action::Yield(if big { -5 } else { -1 }));
    }
    if input.just_pressed(KeyCode::BracketRight) {
        acts.push(Action::Yield(if big { 5 } else { 1 }));
    }
    if input.just_pressed(KeyCode::KeyC) {
        acts.push(Action::Tool(Tool::Charge));
    }
    if input.just_pressed(KeyCode::KeyM) {
        acts.push(Action::Tool(Tool::Move));
    }
    if input.just_pressed(KeyCode::Space) {
        acts.push(if game.mode == Mode::Aim { Action::Detonate } else { Action::Replay });
    }
    let ctrl = input.pressed(KeyCode::ControlLeft) || input.pressed(KeyCode::ControlRight);
    if ctrl && input.just_pressed(KeyCode::KeyZ) {
        acts.push(Action::Undo);
    }
    if !ctrl && input.just_pressed(KeyCode::KeyI) {
        acts.push(Action::Placement(if game.placement == Placement::Inside { Placement::Surface } else { Placement::Inside }));
    }
    if !ctrl && input.just_pressed(KeyCode::KeyT) {
        acts.push(Action::Kind(if game.kind == Kind::Shaped { Kind::Blast } else { Kind::Shaped }));
    }
    if input.just_pressed(KeyCode::Delete) {
        acts.push(if game.tool == Tool::Move { Action::Remove } else { Action::Clear });
    }
    for (k, a) in [(KeyCode::KeyR, Action::Again), (KeyCode::KeyN, Action::NewSeed), (KeyCode::Backspace, Action::Aim),
        (KeyCode::KeyK, Action::InnerColliders), (KeyCode::KeyW, Action::Sky), (KeyCode::KeyG, Action::Wind), (KeyCode::KeyH, Action::WindDir), (KeyCode::KeyS, Action::Speed)]
    {
        if input.just_pressed(k) {
            acts.push(a);
        }
    }
    for a in acts {
        game.act(a);
    }
}

fn step(time: Res<Time>, mut game: ResMut<Game>) {
    let dt = time.delta_secs_f64().min(0.1) * game.speed as f64;
    match game.mode {
        Mode::Live => {
            game.acc += dt;
            let t0 = Instant::now();
            let mut n = 0;
            while game.acc >= DT as f64 && n < 12 && game.sim.phase == Phase::Live
                && (n == 0 || t0.elapsed().as_secs_f64() * 1e3 < STEP_BUDGET_MS)
            {
                game.sim.tick();
                game.acc -= DT as f64;
                n += 1;
            }
            if n > 0 {
                let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
                game.step_ms = if game.step_ms == 0.0 { ms } else { 0.9 * game.step_ms + 0.1 * ms };
            }
            if game.acc >= DT as f64 {
                game.acc = 0.0; // the machine cannot keep up: slow down rather than spiral
            }
            if game.sim.phase == Phase::Done {
                game.mode = Mode::Done;
            }
        }
        Mode::Done => {
            let last = game.last_frame();
            if let Some(r) = game.replay.as_mut().filter(|r| r.playing) {
                r.t += dt;
                if r.t / DT as f64 >= last {
                    r.t = last * DT as f64;
                    r.playing = false;
                }
            }
        }
        Mode::Aim => {}
    }
}

/// The mesh of triangles `tris` of `g` (all its vertices, only those triangles).
fn geom_mesh(g: &boom_core::geom::Geom, tris: std::ops::Range<usize>) -> Mesh {
    let pos: Vec<[f32; 3]> = g.pos.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    let nrm: Vec<[f32; 3]> = g.nrm.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(g.idx[3 * tris.start..3 * tris.end].to_vec()));
    if g.has_uv() && g.uv.len() == 2 * g.vertex_count() {
        let uv: Vec<[f32; 2]> = g.uv.chunks_exact(2).map(|t| [t[0], t[1]]).collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    }
    mesh
}

/// (Re)spawn one entity per body in `order`, with a child mesh per piece (after building and after detonation).
fn rebuild(mut commands: Commands, mut game: ResMut<Game>, old: Query<Entity, With<BodyVis>>, mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>, mut images: ResMut<Assets<Image>>) {
    if !game.rebuild {
        return;
    }
    game.rebuild = false;
    for e in &old {
        commands.entity(e).despawn();
    }
    let g = &mut *game;
    for (k, &bi) in g.sim.order.iter().enumerate() {
        let w = &g.sim.bodies[bi];
        let mut children = vec![];
        for h in &w.pieces {
            let pc = &g.sim.pieces[h];
            let asset = &g.sim.objects[pc.object].1;
            // original chunks share one mesh per asset; fragments get their own
            let key = if pc.id.contains('.') { pc.id.clone() } else { format!("{asset}/{}", pc.chunk) };
            // a fragment of a closed chunk ends in its cap faces, drawn with the chunk's interior material
            let tris = pc.geom.idx.len() / 3;
            let outer = pc.geom.inner.iter().position(|&b| b).unwrap_or(tris);
            if outer > 0 {
                let mesh = g.meshes.entry(key.clone()).or_insert_with(|| meshes.add(geom_mesh(&pc.geom, 0..outer))).clone();
                // the chunk's look (fragments too: they keep its UVs), else the part's material
                let mat = g.materials.piece(&g.data, asset, &g.assets[asset], &pc.chunk, pc.part, &mut materials, &mut images);
                children.push(commands.spawn((Mesh3d(mesh), MeshMaterial3d(mat))).id());
            }
            if outer < tris {
                let mesh = g.meshes.entry(format!("{key}#inner")).or_insert_with(|| meshes.add(geom_mesh(&pc.geom, outer..tris))).clone();
                let mat = g.materials.interior(&g.data, asset, &g.assets[asset], &pc.chunk, pc.part, &mut materials, &mut images);
                children.push(commands.spawn((Mesh3d(mesh), MeshMaterial3d(mat))).id());
            }
        }
        commands.spawn((BodyVis(k), Transform::default(), Visibility::default())).add_children(&children);
    }
}

fn sync_bodies(game: Res<Game>, mut q: Query<(&BodyVis, &mut Transform)>) {
    let frame = match (&game.replay, game.mode) {
        (Some(r), Mode::Done) => game.sim.frames.get(((r.t / DT as f64) as usize).min(game.sim.frames.len() - 1)),
        _ => None,
    };
    for (b, mut t) in &mut q {
        let (p, r) = match frame {
            Some(f) => { let x = f[b.0]; (Vec3::new(x[0], x[1], x[2]), Quat::from_xyzw(x[3], x[4], x[5], x[6])) }
            None => {
                let Some(&bi) = game.sim.order.get(b.0) else { continue };
                // Rapier and Bevy use different glam versions: convert through arrays
                let rb = &game.sim.world.bodies[game.sim.bodies[bi].rb];
                (Vec3::from_array(rb.translation().to_array()), Quat::from_array(rb.rotation().to_array()))
            }
        };
        t.translation = p;
        t.rotation = r;
        if let Some(&bi) = game.sim.order.get(b.0)
            && let Some(pv) = game.preview.iter().find(|pv| pv.object == game.sim.bodies[bi].object) {
                t.translation = pv.new_centre + pv.dt * (p - pv.old_centre);
                t.rotation = pv.dt * r;
            }
    }
}

#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn orbit(mut orbit: ResMut<Orbit>, mut game: ResMut<Game>, buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>, scroll: Res<AccumulatedMouseScroll>, ui: Query<&Interaction>,
    mut dragging: Local<bool>, mut cam: Query<&mut Transform, With<Camera3d>>) {
    if game.refocus {
        game.refocus = false;
        *orbit = framing(&game.scene);
    }
    let over_ui = ui.iter().any(|i| *i != Interaction::None);
    let any = [MouseButton::Left, MouseButton::Right, MouseButton::Middle];
    if buttons.any_just_pressed(any) && !buttons.any_pressed(any.into_iter().filter(|b| !buttons.just_pressed(*b))) {
        *dragging = !over_ui && game.drag.is_none(); // a drag belongs to the camera only if it started over the scene, not on a grabbed object
    }
    if !buttons.any_pressed(any) {
        *dragging = false;
    }
    let d = if *dragging { motion.delta } else { Vec2::ZERO };
    if buttons.pressed(MouseButton::Left) {
        orbit.yaw -= d.x * 0.005;
        orbit.pitch = (orbit.pitch + d.y * 0.005).clamp(-0.1, 1.5);
    }
    let rot = Quat::from_euler(EulerRot::YXZ, orbit.yaw, -orbit.pitch, 0.0);
    let right = rot * Vec3::X;
    game.cam_right = Vec3::new(right.x, 0.0, right.z).try_normalize().unwrap_or(Vec3::X);
    if buttons.pressed(MouseButton::Right) || buttons.pressed(MouseButton::Middle) {
        let s = orbit.dist * 0.0015;
        let pan = rot * Vec3::new(-d.x * s, d.y * s, 0.0);
        orbit.target += pan;
    }
    if scroll.delta.y != 0.0 && !over_ui {
        orbit.dist = (orbit.dist * (1.0 - scroll.delta.y * 0.1)).clamp(0.5, 40.0);
    }
    for mut t in &mut cam {
        t.translation = orbit.target + rot * Vec3::new(0.0, 0.0, orbit.dist);
        t.look_at(orbit.target, Vec3::Y);
    }
}

/// A UI circle: slot `i` < MAX_CHARGES shows charge i when it is inside the object, slot MAX_CHARGES the hover point.
#[derive(Component)]
struct Dot(usize);

/// A mouse press that may turn out to be a click: where it started and whether it began on the panel.
#[derive(Resource, Default)]
struct Press {
    at: Option<(MouseButton, Vec2, bool)>,
    hover_at: f64,
    /// BOOM_SHOTS: a pointer that stands in for the real one (the window opens under the others, away from the mouse)
    test_cursor: Option<Vec2>,
}

/// Charge placement: a click (press and release within CLICK_PX, not started on the panel) places or removes a charge;
/// the hover dot follows the pointer while aiming.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn pointer(lib: Res<libui::Library>, mut game: ResMut<Game>, mut press: ResMut<Press>, buttons: Res<ButtonInput<MouseButton>>, time: Res<Time>,
    windows: Query<&Window, With<PrimaryWindow>>, cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>, ui: Query<&Interaction>) {
    let (Ok(window), Ok((camera, cam_t))) = (windows.single(), cam.single()) else { return };
    if game.tool != Tool::Charge || lib.open || game.pending.is_some() {
        game.hover = None;
        press.at = None;
        return;
    }
    let cursor = press.test_cursor.or(window.cursor_position());
    let over_ui = ui.iter().any(|i| *i != Interaction::None);
    let ray = |c: Vec2| camera.viewport_to_world(cam_t, c).ok().map(|r| (r.origin.to_array(), r.direction.as_vec3().to_array()));
    // a point that misses everything moves to the nearest point a few pixels away that hits a surface
    let snap = |game: &Game, c: Vec2| -> Vec2 {
        if ray(c).is_none_or(|(o, d)| game.aims_at_something(o, d)) {
            return c;
        }
        for r in SNAP_PX {
            let best = (0..SNAP_DIRS).filter_map(|k| {
                let a = k as f32 / SNAP_DIRS as f32 * std::f32::consts::TAU;
                let p = c + Vec2::new(a.cos(), a.sin()) * r;
                let (o, d) = ray(p)?;
                game.sim.pick(o, d).map(|h| (h.dist, p))
            }).min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, p)) = best {
                return p;
            }
        }
        c
    };
    for b in [MouseButton::Left, MouseButton::Right] {
        if buttons.just_pressed(b) {
            press.at = cursor.map(|c| (b, c, over_ui));
        }
        if buttons.just_released(b) {
            let started = press.at.take();
            let (Some((pb, from, on_ui)), Some(c)) = (started, cursor) else { continue };
            if pb != b || on_ui || from.distance(c) > CLICK_PX {
                continue;
            }
            let c = if b == MouseButton::Left { snap(&game, c) } else { c };
            if let Some((o, d)) = ray(c) {
                if b == MouseButton::Left { game.click(o, d) } else { game.right_click(o, d) }
            }
        }
    }
    let now = time.elapsed_secs_f64();
    let idle = !buttons.any_pressed([MouseButton::Left, MouseButton::Right, MouseButton::Middle]);
    match cursor {
        Some(c) if idle && !over_ui && game.mode == Mode::Aim => {
            if now - press.hover_at >= HOVER_EVERY {
                if let Some((o, d)) = ray(snap(&game, c)) {
                    game.hover_at(o, d);
                }
                press.hover_at = now;
            }
        }
        _ => { game.hover = None; game.hover_aim = None; }
    }
}

/// Charges while aiming, the hover point and the Move tool's selection and drop box. A surface charge is a ring with a
/// stalk along its normal (gizmos, hidden behind other objects; a shaped one has an arrowhead pointing into the
/// object); an inside charge and the inside hover point are UI dots (see `dots`). Blast charges are yellow, shaped ones
/// red; the one whose list entry the pointer is on is drawn larger.
fn draw_markers(game: Res<Game>, mut gizmos: Gizmos) {
    if game.mode != Mode::Aim {
        return;
    }
    if game.tool == Tool::Move {
        if let Some(pv) = game.preview.first() {
            // where the dragged object will land: green on the floor, cyan on top of another object
            let colour = if pv.stacking { Color::srgb(0.1, 0.85, 0.9) } else { Color::srgb(0.2, 0.85, 0.3) };
            gizmos.cube(Transform::from_translation(pv.new_centre).with_scale(pv.half * 2.0), colour);
        } else if let Some(oi) = game.selected.as_ref().and_then(|id| game.object_index(id)) {
            let b = boom_core::moves::Mover { sim: &game.sim, scene: &game.scene, assets: &game.assets }.world_box(oi);
            let (c, s) = (b.centre(), b.hi - b.lo);
            gizmos.cube(Transform::from_translation(Vec3::new(c.x, c.y, c.z)).with_scale(Vec3::new(s.x, s.y, s.z)), Color::srgb(0.18, 0.44, 0.93));
        }
    }
    for (i, c) in game.charges.iter().enumerate().filter(|(_, c)| !c.inside) {
        let Some(p) = game.marker_pos(i) else { continue };
        let p = Vec3::from_array(p);
        let k = if game.hot == Some(i) { 1.7 } else { 1.0 };
        let colour = charge_colour(c);
        gizmos.sphere(Isometry3d::from_translation(p), 0.03 * k, colour);
        let body = game.sim.pieces.values().find(|pc| pc.id == format!("{}/{}", c.object, c.chunk)).map(|pc| pc.body);
        if let Some(bi) = body {
            let rot = Quat::from_array(game.sim.world.bodies[game.sim.bodies[bi].rb].rotation().to_array());
            let n = (rot * Vec3::from_array(c.normal)).normalize_or_zero();
            gizmos.line(p, p + n * 0.1 * k, colour);
            if c.kind == "shaped" {
                // arrowhead on the surface, pointing in
                let side = n.any_orthonormal_vector() * 0.03 * k;
                let tip = p + n * 0.045 * k;
                gizmos.line(p, tip + side, colour);
                gizmos.line(p, tip - side, colour);
            }
        }
    }
    if let Some((w, false)) = game.hover {
        gizmos.sphere(Isometry3d::from_translation(Vec3::from_array(w)), 0.025, Color::WHITE);
    }
    // the object a click would charge, outlined, and the charge's reach at the current yield (glass breaks within it):
    // a sphere for a blast charge, the 30 degree cone into the surface for a shaped one
    if let (Some((w, _)), Some((oi, n))) = (game.hover, game.hover_aim)
        && game.charges.len() < MAX_CHARGES
    {
        {
            let b = boom_core::moves::Mover { sim: &game.sim, scene: &game.scene, assets: &game.assets }.world_box(oi);
            let (lo, hi) = (Vec3::from(b.lo.to_array()), Vec3::from(b.hi.to_array()));
            gizmos.cube(Transform::from_translation((lo + hi) * 0.5).with_scale(hi - lo), Color::srgba(1.0, 1.0, 1.0, 0.25));
            let p = Vec3::from_array(w);
            let reach_colour = Color::srgba(1.0, 0.85, 0.4, 0.35);
            if game.kind == Kind::Shaped {
                let axis = -Vec3::from_array(n).normalize_or(Vec3::NEG_Y);
                let len = boom_core::sim::reach(game.yld, true);
                let r = len * 30f32.to_radians().tan();
                let end = p + axis * len;
                let rot = Quat::from_rotation_arc(Vec3::Z, axis);
                gizmos.circle(Isometry3d::new(end, rot), r, reach_colour);
                for k in 0..8 {
                    let a = k as f32 / 8.0 * std::f32::consts::TAU;
                    gizmos.line(p, end + rot * Vec3::new(a.cos() * r, a.sin() * r, 0.0), reach_colour);
                }
            } else {
                gizmos.sphere(Isometry3d::from_translation(p), boom_core::sim::reach(game.yld, false), reach_colour);
            }
        }
    }
}

fn charge_colour(c: &Charge) -> Color {
    if c.kind == "shaped" { Color::srgb(1.0, 0.18, 0.12) } else { Color::srgb(1.0, 0.82, 0.1) }
}

/// Place the UI dots over the projected points of the inside charges and of an inside hover point.
fn dots(game: Res<Game>, windows: Query<&Window, With<PrimaryWindow>>, cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>,
    mut q: Query<(&Dot, &mut Node, &mut BackgroundColor)>) {
    let (Ok(window), Ok((camera, t))) = (windows.single(), cam.single()) else { return };
    for (dot, mut node, mut bg) in &mut q {
        let spot = if game.mode != Mode::Aim {
            None
        } else if dot.0 < MAX_CHARGES {
            let k = if game.hot == Some(dot.0) { 1.6 } else { 1.0 };
            game.charges.get(dot.0).filter(|c| c.inside).and_then(|c| game.marker_pos(dot.0).map(|p| (Vec3::from_array(p), 0.035 * k, charge_colour(c).with_alpha(0.9))))
        } else {
            game.hover.filter(|h| h.1).map(|h| (Vec3::from_array(h.0), 0.025, Color::srgba(1.0, 0.72, 0.3, 0.7)))
        };
        // the pixel radius: how far a point one radius to the side of the centre lands from it
        let at = spot.and_then(|(p, r, c)| {
            let a = camera.world_to_viewport(t, p).ok()?;
            let b = camera.world_to_viewport(t, p + t.right() * r).ok()?;
            Some((a, a.distance(b).max(4.0), c))
        });
        match at.filter(|(a, _, _)| a.y < window.height() - game.panel_h) {
            Some((a, r, c)) => {
                node.display = Display::Flex;
                node.left = px(a.x - r);
                node.top = px(a.y - r);
                node.width = px(2.0 * r);
                node.height = px(2.0 * r);
                bg.0 = c;
            }
            None => node.display = Display::None,
        }
    }
}

/// The panel's height (it grows when its rows wrap), for what must stay clear of it.
fn panel_layout(mut game: ResMut<Game>, q: Query<&ComputedNode, With<PanelRoot>>) {
    if let Ok(c) = q.single() {
        let h = c.size().y * c.inverse_scale_factor();
        if (h - game.panel_h).abs() > 0.5 {
            game.panel_h = h;
        }
    }
}

/// Slow work (see `Pending`) runs a frame after the window has said so.
fn run_pending(mut game: ResMut<Game>) {
    if game.pending_ready() {
        game.flush();
    }
}

fn busy_overlay(game: Res<Game>, imp: Res<import::Importer>, mut root: Query<&mut Node, With<BusyRoot>>, mut text: Query<&mut Text, With<BusyText>>) {
    let label = game.pending.as_ref().map(|p| p.label.to_string()).or_else(|| imp.label());
    for mut n in &mut root {
        n.display = if label.is_some() { Display::Flex } else { Display::None };
    }
    for mut t in &mut text {
        t.0 = label.clone().unwrap_or_default();
    }
}

/// The pointer shows what a click or drag would do.
fn cursor_icon(game: Res<Game>, windows: Query<Entity, With<PrimaryWindow>>, mut commands: Commands, mut last: Local<Option<SystemCursorIcon>>) {
    let want = if game.pending.is_some() {
        SystemCursorIcon::Wait
    } else if game.drag.as_ref().is_some_and(|d| d.moved()) {
        SystemCursorIcon::Grabbing
    } else if game.tool == Tool::Move && game.mode == Mode::Aim && game.hover_obj {
        SystemCursorIcon::Grab
    } else if game.tool == Tool::Charge && game.hover.is_some() {
        SystemCursorIcon::Crosshair
    } else {
        SystemCursorIcon::Default
    };
    if *last != Some(want) {
        *last = Some(want);
        for w in &windows {
            commands.entity(w).insert(CursorIcon::from(want));
        }
    }
}

/// The charge list: one chip per charge (click removes it, hovering highlights its marker), or a hint / the last message.
fn chips(mut commands: Commands, game: Res<Game>, list: Query<Entity, With<ChargeList>>, mut signature: Local<String>) {
    let sig = format!("{:?}|{}|{:?}|{:?}", game.charges.iter().map(|c| (&c.kind, (c.yld * 100.0) as i32, c.inside)).collect::<Vec<_>>(), game.note, game.mode, game.pending.is_some());
    if sig == *signature {
        return;
    }
    *signature = sig;
    let Ok(list) = list.single() else { return };
    commands.entity(list).despawn_children();
    let font = || TextFont { font_size: FontSize::Px(14.0), ..default() };
    commands.entity(list).with_children(|p| {
        if !game.note.is_empty() {
            p.spawn((Text::new(game.note.clone()), font(), TextColor(NOTE)));
        } else if game.charges.is_empty() {
            p.spawn((Text::new("No charge yet: click an object to place one, then Detonate."), font(), TextColor(TEXT_ON)));
        } else {
            for (i, c) in game.charges.iter().enumerate() {
                let kind = if c.kind == "shaped" { "Shaped" } else { "Blast" };
                let label = format!("{} {kind} {:.2} {}  x", i + 1, c.yld, if c.inside { "inside" } else { "surface" });
                let colour = charge_colour(c).to_srgba();
                p.spawn((
                    Button,
                    ChipAction(i),
                    Node { height: px(28), padding: UiRect::horizontal(px(10)), align_items: AlignItems::Center, border_radius: BorderRadius::all(px(14)), ..default() },
                    BackgroundColor(Color::srgb(colour.red * 0.4, colour.green * 0.4, colour.blue * 0.4)),
                    children![(Text::new(label), font(), TextColor(TEXT_ON))],
                ));
            }
        }
    });
}

/// Hovering a chip highlights its marker; clicking removes the charge.
fn chip_hover(mut game: ResMut<Game>, chips: Query<(&Interaction, &ChipAction)>, pressed: Query<(&Interaction, &ChipAction), Changed<Interaction>>) {
    let hot = chips.iter().find(|(i, _)| **i != Interaction::None).map(|(_, c)| c.0);
    if game.hot != hot {
        game.hot = hot;
    }
    if let Some((_, c)) = pressed.iter().find(|(i, _)| **i == Interaction::Pressed) {
        game.remove(c.0);
    }
}

/// Click or drag on the yield bar sets the yield.
fn yield_bar(mut game: ResMut<Game>, bar: Query<(&Interaction, &RelativeCursorPosition), With<YieldBar>>, mut fill: Query<&mut Node, With<YieldFill>>) {
    for (i, rel) in &bar {
        if let (Interaction::Pressed, Some(n), true) = (*i, rel.normalized, game.can(Action::Yield(0))) {
            let v = ((n.x + 0.5).clamp(0.0, 1.0) * MAX_YIELD / YIELD_STEP).round() * YIELD_STEP;
            game.yld = v.clamp(YIELD_STEP, MAX_YIELD);
        }
    }
    for mut n in &mut fill {
        n.width = percent(game.yld / MAX_YIELD * 100.0);
    }
}

fn hud(game: Res<Game>, adapter: Option<Res<RenderAdapterInfo>>, diag: Res<DiagnosticsStore>, mut q: Query<&mut Text, With<Hud>>) {
    let name = match game.scene_path.file_stem().and_then(|s| s.to_str()) {
        Some(n) => n.to_string(),
        None if game.scene.objects.is_empty() => "Empty room (add objects from the Library)".to_string(),
        None => "Room".to_string(),
    };
    let state = match (game.mode, &game.replay) {
        (Mode::Aim, _) => "aiming: place charges, then Detonate".to_string(),
        (Mode::Live, _) => "exploding...".to_string(),
        (Mode::Done, Some(r)) => format!("replay {:.2} s{}", r.t, if r.playing { "" } else { " (paused)" }),
        (Mode::Done, None) => "done: Replay, Again, New seed or Reset".to_string(),
    };
    let mut text = format!("{name}   seed {}   {state}   [F1: help]", game.sim.seed());
    if game.mode == Mode::Done {
        let st = game.sim.stats();
        let a = &st.all;
        text.push_str(&format!("\nscore {}   {} pieces ({:.1} effective)   spread {:.2} m   farthest {:.2} m   peak {:.0} J   {:.2} s",
            a.score, a.pieces, a.effective_pieces, a.spread_rms_m, a.max_distance_m, st.peak_kinetic_j, st.seconds));
        if st.objects.len() > 1 {
            for (id, o) in &st.objects {
                text.push_str(&format!("\n  {id}: score {}   {} pieces   spread {:.2} m", o.score, o.pieces, o.spread_rms_m));
            }
        }
    }
    if game.help {
        let gpu = adapter.map(|a| format!("{} ({:?})", a.name, a.backend)).unwrap_or_else(|| "?".into());
        let fps = diag.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.0);
        let limit = if game.settled.settle_steps >= boom_core::sim::MAX_SETTLE_STEPS { " (hit its step limit: something is still moving)" } else { "" };
        text.push_str(&format!(
            "\n\nSpace detonate / replay    R again (same seed)    N new seed    Backspace reset to before the explosion\n\
             C charge tool    M move tool    L library    Del remove object (Move tool)    K inner colliders on / off    F1 this help\n\
             Charge tool: click an object to place a charge, click a charge (or its list entry) to remove it, right click too.\n\
             I surface / inside    T blast / shaped    [ ] yield (Shift: bigger steps)    Ctrl+Z undo    Del clear\n\
             Move tool: drag an object, Shift+drag turns / tips it, Esc or click the floor deselects, Ctrl+Z undoes a move.\n\
             S playback speed (0.25x / 0.5x / 1x / 2x)\n\
             Weather: W sky (clear, rain, snow, storm, hail, fog, sandstorm, heat haze)    G wind strength    H turn the wind\n\
             Camera: left drag orbit, right drag pan, wheel zoom.\n\n\
             {gpu}   {fps:.0} fps   {} bodies   physics {:.2} ms/step   settled in {} steps{limit}",
            game.sim.alive_bodies(), game.step_ms, game.settled.settle_steps
        ));
    }
    for mut t in &mut q {
        if t.0 != text {
            t.0 = text.clone();
        }
    }
}

const BUSY_FPS: f64 = 60.0; // frames per second while the player does something
const IDLE_WAIT: std::time::Duration = std::time::Duration::from_millis(250); // longest sleep when nothing happens
const AWAKE_AFTER_INPUT: f64 = 0.5; // s of full rate after the last input

/// The explosion runs uncapped (every display refresh); replay, drag, rebuild, the library and any input at BUSY_FPS;
/// otherwise sleep until the next input. Not tied to window focus.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn frame_rate(time: Res<Time<Real>>, game: Res<Game>, lib: Res<libui::Library>, keys: Res<ButtonInput<KeyCode>>, mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>, scroll: Res<AccumulatedMouseScroll>, mut moved: MessageReader<CursorMoved>,
    mut resized: MessageReader<bevy::window::WindowResized>, mut awake_until: Local<f64>, mut winit: ResMut<WinitSettings>) {
    let now = time.elapsed_secs_f64();
    let input = moved.read().count() + resized.read().count() > 0 || keys.get_pressed().next().is_some() || mouse.get_pressed().next().is_some()
        || keys.get_just_released().next().is_some() || mouse.get_just_released().next().is_some() || motion.delta != Vec2::ZERO || scroll.delta != Vec2::ZERO;
    if input {
        *awake_until = now + AWAKE_AFTER_INPUT;
    }
    let busy = now < *awake_until || now < 1.0 || game.mode == Mode::Live || game.replay.as_ref().is_some_and(|r| r.playing)
        || game.pending.is_some() || game.drag.is_some() || lib.open || lib.active() > 0;
    // while busy, events wait for the next tick (a fast mouse would otherwise push the rate far past BUSY_FPS)
    let mode = if game.mode == Mode::Live {
        // never capped: a CPU that naps between frames drops its clocks, and a physics step took 4x as long at 60 fps
        UpdateMode::Continuous
    } else if busy {
        UpdateMode::Reactive { wait: std::time::Duration::from_secs_f64(1.0 / BUSY_FPS), react_to_device_events: false, react_to_user_events: false, react_to_window_events: false }
    } else {
        UpdateMode::reactive_low_power(IDLE_WAIT)
    };
    if winit.focused_mode != mode || winit.unfocused_mode != mode {
        winit.focused_mode = mode;
        winit.unfocused_mode = mode;
    }
}

/// Self-test BOOM_PERF=1 (give a scene): idle for 25 s (frames are counted from 5 s to 25 s, for sampling CPU / GPU
/// from outside), then remove an object (timing the rebuild) and blow the rest up and log how fast the explosion ran against real time.
#[derive(Default)]
struct Perf {
    idle_frames: u32,
    live: Option<(Instant, u32)>,
    done: bool,
}

fn perf(time: Res<Time<Real>>, mut game: ResMut<Game>, mut p: Local<Perf>, mut exit: MessageWriter<AppExit>) {
    let t = time.elapsed_secs_f64();
    if (5.0..25.0).contains(&t) {
        p.idle_frames += 1;
    }
    if t >= 25.0 && p.live.is_none() {
        info!("perf idle: {:.1} fps", p.idle_frames as f64 / 20.0);
        // a rebuild that has to settle, straight out of idle: take the first object away
        game.selected = Some(game.scene.objects[0].id.clone());
        game.remove_selected();
        game.flush();
        let c = game.default_charge();
        game.charges.push(c);
        game.act(Action::Detonate);
        p.live = Some((Instant::now(), 0));
    } else if !p.done && let Some((from, frames)) = p.live.as_mut() {
        *frames += 1;
        if game.mode == Mode::Done {
            let (wall, sim) = (from.elapsed().as_secs_f64(), game.sim.frames.len() as f64 * DT as f64);
            info!("perf explosion: {sim:.2} s simulated in {wall:.2} s ({:.0}% of real time), {:.0} fps, {:.2} ms/step", sim / wall * 100.0, *frames as f64 / wall, game.step_ms);
            p.done = true;
            exit.write(AppExit::Success);
        }
    }
}

#[derive(Resource)]
struct Shots {
    dir: PathBuf,
    frame: u32,
    stage: u32,
    at: u32, // frame the current stage started
}

/// Self-test: aim, detonate, wait for the end, replay; a screenshot at each stage, then exit.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn shots(mut commands: Commands, mut s: ResMut<Shots>, mut game: ResMut<Game>, diag: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>, cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>, mut lib: ResMut<libui::Library>,
    mut press: ResMut<Press>) {
    s.frame += 1;
    let since = s.frame - s.at;
    if game.scene.objects.is_empty() {
        // the start is an empty room: take its picture and stop (the rest needs a scene: give one)
        if s.frame == 30 {
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(s.dir.join("empty.png")));
        }
        if s.frame == 40 {
            info!("self-test: empty room only; give a scene to test the rest");
            exit.write(AppExit::Success);
        }
        return;
    }
    if s.stage == 0 && since >= 90 && game.charges.is_empty() {
        // two clicks through the camera at the first object (a surface charge, then an inside one), like a player's
        if let Ok((camera, t)) = cam.single() {
            for p in [Placement::Surface, Placement::Inside] {
                game.placement = p;
                let o = Vec3::from(game.scene.objects[0].pose.pos) + Vec3::Y * 0.1;
                let Ok(at) = camera.world_to_viewport(t, o) else { continue };
                if let Ok(r) = camera.viewport_to_world(t, at + Vec2::new(p as i32 as f32 * 60.0, 0.0)) {
                    game.click(r.origin.to_array(), r.direction.as_vec3().to_array());
                }
            }
            game.placement = Placement::Surface;
            // then rest the pointer on the object, above the charges: the aim picture shows the outline and the reach
            // a click there would have
            let o = Vec3::from(game.scene.objects[0].pose.pos) + Vec3::Y * 0.3;
            press.test_cursor = camera.world_to_viewport(t, o).ok();
        }
        s.at = s.frame; // wait for the hover to update before the aim picture
        info!("self-test clicks placed {} charges: {:?}", game.charges.len(), game.charges.iter().map(|c| (c.object.clone(), c.chunk.clone(), c.inside)).collect::<Vec<_>>());
        if game.charges.is_empty() {
            let c = game.default_charge();
            game.charges.push(c);
        }
        return; // the charges show in the next frame; the aim screenshot is taken then
    }
    let (bodies, step_ms, recorded) = (game.sim.alive_bodies(), game.step_ms, game.sim.frames.len());
    let mut shot = |name: &str| {
        let fps = diag.get(&FrameTimeDiagnosticsPlugin::FPS).and_then(|d| d.smoothed()).unwrap_or(0.0);
        info!("shot {name}: frame {}, {fps:.0} fps, {} bodies, {:.2} ms/step, {} frames recorded", s.frame,
            bodies, step_ms, recorded);
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(s.dir.join(format!("{name}.png"))));
    };
    match s.stage {
        0 if since >= 90 => {
            info!("self-test hover: {} (pointer {:?}, dot {:?})", if game.hover_aim.is_some() { "outline and reach shown" } else { "none" }, press.test_cursor, game.hover);
            press.test_cursor = None;
            shot("aim");
            game.act(Action::Detonate);
        }
        1 if since >= 20 => shot("live"),
        2 if game.mode == Mode::Done || since >= 3000 => { shot("done"); game.act(Action::Replay); }
        3 if since >= 25 => { shot("replay"); game.act(Action::Replay); }
        4 if since >= 10 => shot("paused"),
        5 if since >= 60 => {
            // Move tool through its actions: slide, flip, reset, add a downloaded asset, remove it again
            let n = game.scene.objects.len();
            game.act(Action::Tool(Tool::Move));
            game.selected = Some(game.scene.objects[0].id.clone());
            let c0 = game.mover_centre(0);
            game.move_by(0.5, 0.3);
            game.flush();
            let c1 = game.mover_centre(0);
            game.flip();
            game.flush();
            let c2 = game.mover_centre(0);
            info!("selftest move: centre {c0:?} -> {c1:?} (slid) -> {c2:?} (flipped), mode {:?}", game.mode);
            game.reset_pose();
            game.flush();
            let c3 = game.mover_centre(0);
            info!("selftest reset: centre {c3:?}");
            let added = game.add_object("warehouse_pallet_a01");
            game.flush();
            info!("selftest add: {added:?}, objects {} -> {}", n, game.scene.objects.len());
            if let Ok(id) = &added {
                game.selected = Some(id.clone());
                shot("added");
                game.remove_selected();
                game.flush();
                info!("selftest remove: objects {}", game.scene.objects.len());
                game.selected = Some(game.scene.objects[0].id.clone());
                game.move_by(-0.6, 0.0);
                game.flush();
            }
        }
        6 if since >= 30 => shot("move"),
        7 if since >= 5 => {
            // hang the first object from the ceiling, then on a wall (pictures in the next two stages)
            game.selected = Some(game.scene.objects[0].id.clone());
            game.mount_selected(Some(Mount::Ceiling));
            game.flush();
            info!("selftest ceiling: pos {:?}, mount {:?}", game.scene.objects[0].pose.pos, game.scene.objects[0].pose.mount);
        }
        8 if since >= 30 => shot("mount_ceiling"),
        9 if since >= 5 => {
            game.mount_selected(Some(Mount::Wall));
            game.flush();
            info!("selftest wall: pos {:?}, mount {:?}", game.scene.objects[0].pose.pos, game.scene.objects[0].pose.mount);
        }
        10 if since >= 30 => shot("mount_wall"),
        11 if since >= 5 => {
            game.mount_selected(None);
            game.flush();
            info!("selftest floor again: pos {:?}, mount {:?}", game.scene.objects[0].pose.pos, game.scene.objects[0].pose.mount);
        }
        12 if since >= 5 => {
            game.act(Action::InnerColliders);
            info!("selftest inner colliders off: {} skipped, note {:?}", game.sim.covered_colliders(), game.note);
        }
        13 if since >= 30 => shot("inner_off"),
        14 if since >= 10 => {
            // BOOM_SELFTEST_DOWNLOAD=<catalog name>: download it through the library window, then delete it again
            match std::env::var("BOOM_SELFTEST_DOWNLOAD") {
                Ok(name) => lib.selftest_start(&name),
                Err(_) => { exit.write(AppExit::Success); s.stage = 99; return; }
            }
        }
        15 if !lib.busy() || since >= 3000 => shot("library"),
        16 if since >= 5 => {
            if let Ok(name) = std::env::var("BOOM_SELFTEST_DOWNLOAD") {
                lib.selftest_finish(&name);
            }
        }
        17 if since >= 20 => { shot("library_after"); }
        18 if since >= 10 => { exit.write(AppExit::Success); }
        _ => return,
    }
    s.stage += 1;
    s.at = s.frame;
}

/// Self-test BOOM_DRIVE=<dir>: the real mouse path of the Move tool. Moves the (synthetic) cursor onto the first object,
/// presses the left button, drags 150 px, takes a screenshot of the preview, releases, and logs where the object went
/// and whether the camera stayed put. Run with a scene with several objects.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn drive(mut commands: Commands, mut game: ResMut<Game>, mut buttons: ResMut<ButtonInput<MouseButton>>, mut keys: ResMut<ButtonInput<KeyCode>>, mut windows: Query<&mut Window, With<PrimaryWindow>>,
    cam: Query<(&Camera, &GlobalTransform), With<Camera3d>>, orbit: Res<Orbit>, mut frame: Local<u32>, mut saved: Local<Option<([f32; 3], f32)>>,
    mut grab: Local<Vec2>, mut before: Local<Vec<[f32; 3]>>, mut exit: MessageWriter<AppExit>) {
    *frame += 1;
    let (Ok(mut window), Ok((camera, t))) = (windows.single_mut(), cam.single()) else { return };
    let scale = window.scale_factor() as f64;
    let at = |game: &Game| {
        let c = game.mover_centre(0);
        camera.world_to_viewport(t, Vec3::from(c)).ok()
    };
    match *frame {
        150 => { game.act(Action::Tool(Tool::Move)); }
        152 => {
            // BOOM_DRIVE_MOUNT=wall|ceiling: hang the object first, to drag it along the wall / ceiling
            let to = match std::env::var("BOOM_DRIVE_MOUNT").as_deref() { Ok("wall") => Some(Mount::Wall), Ok("ceiling") => Some(Mount::Ceiling), _ => return };
            game.selected = Some(game.scene.objects[0].id.clone());
            game.mount_selected(to);
            game.flush();
        }
        155 => {
            let Some(mut p) = at(&game) else { return };
            // a pile hides the object's centre: take the nearest screen point where a click picks the first object
            let first = game.scene.objects[0].id.clone();
            let mut offsets: Vec<Vec2> = (-30..=30).flat_map(|i| (-30..=30).map(move |j| Vec2::new(i as f32, j as f32) * 6.0)).collect();
            offsets.sort_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
            if let Some(q) = offsets.iter().map(|o| p + *o).find(|q| camera.viewport_to_world(t, *q).ok()
                .is_some_and(|r| game.sim.pick(r.origin.to_array(), r.direction.as_vec3().to_array()).is_some_and(|h| h.object == first))) {
                p = q;
            }
            *grab = p;
            *before = (0..game.scene.objects.len()).map(|k| game.mover_centre(k)).collect();
            *saved = Some((game.mover_centre(0), orbit.yaw));
            window.set_physical_cursor_position(Some(bevy::math::DVec2::new(p.x as f64 * scale, p.y as f64 * scale)));
        }
        160 => buttons.press(MouseButton::Left),
        165 => {
            let p = *grab;
            // BOOM_DRIVE_TILT=<px>: Shift+drag that many px downwards (tips the object) instead of sliding it 150 px
            let to = match std::env::var("BOOM_DRIVE_TILT").ok().and_then(|v| v.parse::<f64>().ok()) {
                Some(px) => { keys.press(KeyCode::ShiftLeft); (p.x as f64, p.y as f64 + px) }
                None => (p.x as f64 + 150.0, p.y as f64),
            };
            window.set_physical_cursor_position(Some(bevy::math::DVec2::new(to.0 * scale, to.1 * scale)));
        }
        180 => {
            if let Some(dir) = std::env::var_os("BOOM_DRIVE") {
                commands.spawn(Screenshot::primary_window()).observe(save_to_disk(PathBuf::from(dir).join("drag.png")));
            }
        }
        190 => buttons.release(MouseButton::Left),
        260 => {
            let (c0, yaw0) = saved.unwrap_or_default();
            let c1 = game.mover_centre(0);
            info!("drive: selected {:?}, centre {c0:?} -> {c1:?}, moved {:.2} m, camera yaw {yaw0} -> {}, mode {:?}",
                game.selected, ((c1[0] - c0[0]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt(), orbit.yaw, game.mode);
            for (k, a) in before.iter().enumerate() {
                let b = game.mover_centre(k);
                info!("drive: {} moved by ({:.2}, {:.2}, {:.2})", game.scene.objects[k].id, b[0] - a[0], b[1] - a[1], b[2] - a[2]);
            }
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
