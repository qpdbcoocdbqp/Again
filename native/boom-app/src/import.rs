//! Bringing a glb made in Blender (or any glTF) into the running game: drop a `.glb` / `.gltf` file on the window, or
//! press "Import glb..." in the Library (a native file dialog). The file goes through `boom_core::prepare::import` on a
//! worker thread into `data/<name>/boom/`, the name coming from the file stem (`stem_name`, `pick_name`). Then the
//! asset is added to the scene as the Library's Add does (`Game::add_object`), or, when the scene already holds that
//! asset, every object of it is rebuilt with the new data (its cached asset, meshes and materials are dropped first).
//! Progress shows in the busy overlay, the result or the error in the message line.
use super::libui::Library;
use super::{Game, Mode, BUTTON_BG, BUTTON_HOVER, BUTTON_PRESS, TEXT_ON};
use bevy::prelude::*;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy::window::{FileDragAndDrop, PrimaryWindow};
use boom_core::asset::Asset;
use boom_core::library::{self, IMPORT_MARKER};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::Mutex;

/// Longest asset name made from a file stem.
const MAX_NAME: usize = 48;
/// Name of a file whose stem has nothing usable in it.
const FALLBACK: &str = "imported";

pub struct ImportPlugin;

impl Plugin for ImportPlugin {
    fn build(&self, app: &mut App) {
        let data = app.world().get_resource::<Game>().expect("add ImportPlugin after the Game resource").data.clone();
        app.insert_resource(Importer::new(data))
            .add_systems(Update, (update.after(super::libui::watch_jobs).before(super::step), button));
        if std::env::var_os("BOOM_DROP").is_some() {
            app.add_systems(Update, drop_hook.before(update));
        }
    }
}

/// Whether `path` is a file the importer reads (by its extension).
pub fn is_gltf(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf"))
}

/// Asset name from a file's stem, in `library::safe_name` form: lower case (the folders of data/ are told apart without
/// case on Windows), every run of other characters one `_`, no `_` / `-` at either end, at most MAX_NAME characters.
pub fn stem_name(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut out = String::new();
    for c in stem.chars() {
        let c = c.to_ascii_lowercase();
        let c = if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' };
        if !(c == '_' && out.ends_with('_')) {
            out.push(c);
        }
    }
    let mut out: String = out.trim_matches(['_', '-']).chars().take(MAX_NAME).collect();
    out.truncate(out.trim_end_matches(['_', '-']).len());
    if out.is_empty() { FALLBACK.into() } else { out }
}

/// A Windows device name, which cannot be a folder (`prepare::import` refuses it).
fn reserved(name: &str) -> bool {
    ["CON", "PRN", "AUX", "NUL"].iter().any(|r| name.eq_ignore_ascii_case(r))
        || (name.len() == 4 && ["COM", "LPT"].iter().any(|r| name[..3].eq_ignore_ascii_case(r)) && name.as_bytes()[3].is_ascii_digit())
}

/// Whether `data/<name>` may be written by an import: nothing there (or an empty folder), or an earlier import, which
/// is replaced. A downloaded SimReady asset, or any other folder, is never touched.
pub fn importable(data: &Path, name: &str) -> bool {
    let dir = data.join(name);
    library::safe_name(name) && !reserved(name)
        && (!dir.exists() || dir.join(IMPORT_MARKER).exists() || std::fs::read_dir(&dir).is_ok_and(|mut d| d.next().is_none()))
}

/// The name an import of `base` goes to: `base` itself when `importable` (so importing the same file again replaces
/// it), else the first importable of `base_2`, `base_3`, ...
pub fn pick_name(data: &Path, base: &str) -> String {
    if importable(data, base) {
        return base.to_string();
    }
    (2..).map(|n| format!("{base}_{n}")).find(|n| importable(data, n)).expect("some numbered name is free")
}

/// Short description of the imported data, for the message line.
fn short(d: &boom_core::prepare::Data) -> String {
    format!("{} chunks, {} bodies, {} kg", d.chunks.len(), d.bodies.len(), d.mass_kg)
}

/// What a finished import thread sends: (summary for the log, short description) or the error.
type Outcome = Result<(String, String), String>;

enum Stage {
    Idle,
    /// The worker thread prepares `file` into data/`name`.
    Running { file: String, name: String, rx: Mutex<Receiver<Outcome>> }, // Mutex: a resource must be Sync
    /// Imported: add it to the scene (or refresh its objects) once the game can; `shown`: the overlay has been up a frame.
    Apply { file: String, name: String, what: String, shown: bool },
    /// The result, for the message line once the queued rebuild has run (a rebuild clears the line).
    Announce(String),
}

#[derive(Resource)]
pub struct Importer {
    data: PathBuf,
    queue: VecDeque<PathBuf>,
    stage: Stage,
    /// The file dialog is open (on its own thread): the files picked, if any.
    dialog: Option<Mutex<Receiver<Option<Vec<PathBuf>>>>>,
    /// A file is dragged over the window.
    hovered: Option<PathBuf>,
}

impl Importer {
    pub fn new(data: PathBuf) -> Importer {
        Importer { data, queue: VecDeque::new(), stage: Stage::Idle, dialog: None, hovered: None }
    }

    /// Whether an import is queued or under way.
    pub fn busy(&self) -> bool {
        !matches!(self.stage, Stage::Idle) || !self.queue.is_empty()
    }

    /// The busy overlay's text, while there is something to say.
    pub fn label(&self) -> Option<String> {
        let file = |p: &Path| p.file_name().map_or_else(String::new, |f| f.to_string_lossy().into_owned());
        match &self.stage {
            Stage::Running { file, name, .. } => Some(format!("Importing {file} as {name}...")),
            Stage::Apply { name, .. } => Some(format!("Adding {name}...")),
            Stage::Idle | Stage::Announce(_) => match &self.hovered {
                Some(p) if is_gltf(p) => Some(format!("Drop to import {}", file(p))),
                Some(p) => Some(format!("{}: only .glb / .gltf files can be imported", file(p))),
                None => None,
            },
        }
    }

    /// Open the native file dialog (on its own thread, so the game keeps drawing); the files picked are imported.
    pub fn open_dialog(&mut self) {
        if self.dialog.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new().name("boom-import-dialog".into()).spawn(move || {
            let files = rfd::FileDialog::new().set_title("Import glb").add_filter("glTF (Blender: File > Export > glTF 2.0)", &["glb", "gltf"]).pick_files();
            let _ = tx.send(files);
        });
        if spawned.is_ok() {
            self.dialog = Some(Mutex::new(rx));
        }
    }

    /// Start the next queued import if none runs.
    fn start_next(&mut self) {
        if !matches!(self.stage, Stage::Idle | Stage::Announce(_)) {
            return;
        }
        let Some(src) = self.queue.pop_front() else { return };
        let file = src.file_name().map_or_else(|| src.display().to_string(), |f| f.to_string_lossy().into_owned());
        let name = pick_name(&self.data, &stem_name(&src));
        let (tx, rx) = mpsc::channel();
        let data = self.data.clone();
        let job = name.clone();
        info!("import: {} -> {}", src.display(), data.join(&name).display());
        let spawned = std::thread::Builder::new().name("boom-import".into()).spawn(move || {
            let r = if src.is_file() {
                boom_core::prepare::import(&src, &data, &job).map(|d| (boom_core::prepare::summary(&d), short(&d)))
            } else {
                Err(format!("{} is not a file", src.display()))
            };
            let _ = tx.send(r);
        });
        self.stage = match spawned {
            Ok(_) => Stage::Running { file, name, rx: Mutex::new(rx) },
            Err(e) => Stage::Announce(format!("Import of {file} failed: cannot start the worker: {e}")),
        };
    }
}

/// Forget what the game holds of asset `name` (its data, chunk meshes and part materials), so that it is read again
/// from disk. Fragment meshes go too: they are made anew by the next explosion.
pub fn invalidate(game: &mut Game, name: &str) {
    game.assets.remove(name);
    let prefix = format!("{name}/");
    game.meshes.retain(|k, _| !k.starts_with(&prefix) && !k.contains('.'));
    game.materials.forget(name);
}

/// Put freshly imported asset `name` into the scene: the objects of it there are rebuilt from the new data, else one
/// is added as the Library's Add does. Returns the message for the player.
fn apply(game: &mut Game, lib: &mut Library, file: &str, name: &str, what: &str) -> String {
    let imported = format!("Imported {file} as {name} ({what})");
    if game.mode == Mode::Live {
        // as Add: nothing changes under a running explosion
        lib.imported(format!("{imported}."), true);
        return format!("{imported}; not in the scene: wait for the explosion to end, then add it from the Library.");
    }
    let n = game.scene.objects.iter().filter(|o| o.asset == name).count();
    if n == 0 {
        invalidate(game, name);
        return match game.add_object(name) {
            Ok(id) => {
                lib.open = false;
                let m = format!("{imported} and added it as {id}.");
                lib.imported(m.clone(), false);
                m
            }
            Err(e) => {
                lib.imported(format!("{imported}."), true);
                format!("{imported}, in the Library; not added: {e}")
            }
        };
    }
    // a re-import of an asset in the scene: read the new data first, so that a bad file leaves the scene as it was
    let fresh = match Asset::load(&game.data.join(name)) {
        Ok(a) => a,
        Err(e) => return format!("{imported}, but it cannot be loaded: {e}"),
    };
    if game.mode == Mode::Done {
        game.reset();
    }
    invalidate(game, name);
    game.assets.insert(name.to_string(), fresh);
    game.needs_settle = true; // its size may have changed: let everything settle again
    game.dirty = true;
    let m = match game.rebuild_scene() {
        Ok(()) => format!("{imported}: refreshed {n} object{} in the scene.", if n == 1 { "" } else { "s" }),
        Err(e) => format!("{imported}, but the scene could not be rebuilt: {e}"),
    };
    lib.imported(m.clone(), false);
    m
}

/// Dropped files and the dialog's picks are queued and imported one after another; a finished import is added to the
/// scene; the overlay follows (see `Importer::label`).
fn update(mut imp: ResMut<Importer>, mut game: ResMut<Game>, mut lib: ResMut<Library>, mut drops: MessageReader<FileDragAndDrop>) {
    for e in drops.read() {
        match e {
            FileDragAndDrop::HoveredFile { path_buf, .. } => imp.hovered = Some(path_buf.clone()),
            FileDragAndDrop::HoveredFileCanceled { .. } => imp.hovered = None,
            FileDragAndDrop::DroppedFile { path_buf, .. } => {
                imp.hovered = None;
                if is_gltf(path_buf) {
                    imp.queue.push_back(path_buf.clone());
                } else {
                    game.note = format!("{}: only .glb / .gltf files can be imported.", path_buf.display());
                }
            }
        }
    }
    if let Some(rx) = &imp.dialog {
        let got = rx.lock().expect("not poisoned").try_recv();
        match got {
            Ok(files) => { imp.queue.extend(files.unwrap_or_default()); imp.dialog = None; }
            Err(TryRecvError::Disconnected) => imp.dialog = None,
            Err(TryRecvError::Empty) => {}
        }
    }
    imp.start_next();
    let stage = std::mem::replace(&mut imp.stage, Stage::Idle);
    imp.stage = match stage {
        Stage::Running { file, name, mut rx } => match rx.get_mut().expect("not poisoned").try_recv() {
            Ok(Ok((summary, what))) => {
                info!("import: {summary}");
                Stage::Apply { file, name, what, shown: false }
            }
            Ok(Err(e)) => Stage::Announce(format!("Import of {file} failed: {e}")),
            Err(TryRecvError::Disconnected) => Stage::Announce(format!("Import of {file} failed: the worker stopped.")),
            Err(TryRecvError::Empty) => Stage::Running { file, name, rx },
        },
        // the overlay is up for a frame first (a refresh settles the scene here and then); other work goes first
        Stage::Apply { file, name, what, shown } if !shown || game.pending.is_some() => Stage::Apply { file, name, what, shown: true },
        Stage::Apply { file, name, what, .. } => Stage::Announce(apply(&mut game, &mut lib, &file, &name, &what)),
        Stage::Announce(m) if game.pending.is_none() => {
            info!("import: {m}");
            game.note = m;
            Stage::Idle
        }
        s => s,
    };
}

#[derive(Component)]
pub struct ImportButton;

/// The Library's "Import glb..." button.
pub fn import_button() -> impl Bundle {
    (
        Button,
        ImportButton,
        Node { min_width: px(120), flex_shrink: 0.0, height: px(30), padding: UiRect::horizontal(px(10)), justify_content: JustifyContent::Center,
            align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
        BackgroundColor(BUTTON_BG),
        children![(Text::new("Import glb..."), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(TEXT_ON))],
    )
}

/// The Import button: opens the file dialog; its colours.
fn button(mut imp: ResMut<Importer>, mut q: Query<(Ref<Interaction>, &mut BackgroundColor), With<ImportButton>>) {
    for (i, mut bg) in &mut q {
        if i.is_changed() && *i == Interaction::Pressed {
            imp.open_dialog();
        }
        bg.0 = match (*i, imp.dialog.is_some()) {
            (Interaction::Pressed, _) | (_, true) => BUTTON_PRESS,
            (Interaction::Hovered, _) => BUTTON_HOVER,
            _ => BUTTON_BG,
        };
    }
}

/// Self-test BOOM_DROP=<file>[;<file>...] (run with BOOM_UNCAPPED=1): drags each file over the window and drops it, as
/// the OS does (FileDragAndDrop messages), one after another once the previous import has ended. BOOM_DROP_ADD=<asset>
/// adds that asset first. BOOM_DROP_SHOTS=<dir> saves start.png, hover.png, drop<i>.png and library.png. Then exits.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
fn drop_hook(mut commands: Commands, mut game: ResMut<Game>, mut lib: ResMut<Library>, imp: Res<Importer>, mut out: MessageWriter<FileDragAndDrop>,
    windows: Query<Entity, With<PrimaryWindow>>, mut exit: MessageWriter<AppExit>, mut frame: Local<u32>, mut at: Local<u32>, mut step: Local<usize>) {
    *frame += 1;
    let files: Vec<PathBuf> = std::env::var("BOOM_DROP").unwrap_or_default().split(';').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
    let shots = std::env::var_os("BOOM_DROP_SHOTS").map(PathBuf::from);
    let Ok(window) = windows.single() else { return };
    let mut shot = |name: &str| {
        if let Some(dir) = &shots {
            commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(format!("{name}.png"))));
        }
    };
    let since = *frame - *at;
    let idle = !imp.busy() && game.pending.is_none();
    // steps: 0 add, 1 start shot, then per file: hover, hover shot, drop, wait, shot; then the library
    let per = 5;
    let k = step.saturating_sub(2);
    let (i, phase) = (k / per, k % per);
    let next = match *step {
        0 if *frame >= 20 => {
            if let Ok(a) = std::env::var("BOOM_DROP_ADD") {
                info!("drop hook: add {a}: {:?}", game.add_object(&a));
            }
            true
        }
        1 if since >= 90 && idle => { shot("start"); true }
        _ if *step >= 2 && i < files.len() => match phase {
            0 if since >= 10 => { out.write(FileDragAndDrop::HoveredFile { window, path_buf: files[i].clone() }); true }
            1 if since >= 5 => { if i == 0 { shot("hover"); } true }
            2 if since >= 5 => { out.write(FileDragAndDrop::DroppedFile { window, path_buf: files[i].clone() }); true }
            3 if since >= 2 && idle => {
                let objects: Vec<_> = game.scene.objects.iter().map(|o| (o.id.clone(), o.asset.clone())).collect();
                let mut assets: Vec<_> = game.assets.keys().cloned().collect();
                assets.sort();
                info!("drop hook: after {}: note {:?}; objects {objects:?}; cached assets {assets:?}; {} meshes, {} materials",
                    files[i].display(), game.note, game.meshes.len(), game.materials.count());
                true
            }
            4 if since >= 40 => { shot(&format!("drop{i}")); true }
            _ => false,
        },
        _ if *step >= 2 + per * files.len() => match *step - 2 - per * files.len() {
            0 if since >= 10 => { lib.open = true; lib.imported(String::new(), true); true }
            1 if since >= 20 => { shot("library"); true }
            2 if since >= 10 => { exit.write(AppExit::Success); true }
            _ => false,
        },
        _ => false,
    };
    if next {
        *step += 1;
        *at = *frame;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("boom_import_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn names_come_from_the_file_stem() {
        let n = |p: &str| stem_name(Path::new(p));
        assert_eq!(n("C:/models/scene.glb"), "scene");
        assert_eq!(n("/x/My Chair (v2).final.glb"), "my_chair_v2_final");
        assert_eq!(n("desk-lamp_A01.gltf"), "desk-lamp_a01");
        assert_eq!(n("__tisch über__.glb"), "tisch_ber");
        assert_eq!(n("---.glb"), FALLBACK);
        assert_eq!(n("日本.glb"), FALLBACK);
        assert_eq!(n(&format!("{}.glb", "a".repeat(80))).len(), MAX_NAME);
        assert_eq!(n(&format!("{}_b.glb", "a".repeat(MAX_NAME - 1))), "a".repeat(MAX_NAME - 1), "no '_' left at the cut");
        for p in ["My Chair (v2).glb", "日本.glb", "a b c.gltf"] {
            assert!(library::safe_name(&n(p)), "{p}");
        }
        assert!(is_gltf(Path::new("a.GLB")) && is_gltf(Path::new("a.gltf")) && !is_gltf(Path::new("a.blend")) && !is_gltf(Path::new("glb")));
    }

    #[test]
    fn clashes_replace_imports_and_number_the_rest() {
        let data = tmp("clash");
        assert_eq!(pick_name(&data, "scene"), "scene", "free");
        // an earlier import of the same name is replaced
        std::fs::create_dir_all(data.join("scene/.metadata")).unwrap();
        std::fs::write(data.join("scene").join(IMPORT_MARKER), "{}").unwrap();
        assert_eq!(pick_name(&data, "scene"), "scene");
        // a downloaded SimReady asset is never overwritten: a numbered name, the first one that is free or an import
        let sim = data.join("monitor_c01/.metadata");
        std::fs::create_dir_all(&sim).unwrap();
        std::fs::write(sim.join("com.nvidia.simready.root_usds.json"), "[]").unwrap();
        assert_eq!(pick_name(&data, "monitor_c01"), "monitor_c01_2");
        std::fs::create_dir_all(data.join("monitor_c01_2/other")).unwrap();
        assert_eq!(pick_name(&data, "monitor_c01"), "monitor_c01_3", "any other folder is not touched either");
        std::fs::create_dir_all(data.join("monitor_c01_3/.metadata")).unwrap();
        std::fs::write(data.join("monitor_c01_3").join(IMPORT_MARKER), "{}").unwrap();
        assert_eq!(pick_name(&data, "monitor_c01"), "monitor_c01_3", "dropping the same file again replaces its import");
        // an empty folder may be used; a device name may not
        std::fs::create_dir_all(data.join("empty")).unwrap();
        assert_eq!(pick_name(&data, "empty"), "empty");
        assert_eq!(pick_name(&data, "con"), "con_2");
        assert_eq!(pick_name(&data, "com1"), "com1_2");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn an_import_lands_where_pick_name_says_and_replaces_itself() {
        let data = tmp("real");
        let glb = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../boom-core/tests/fixtures/scene.glb");
        let name = pick_name(&data, &stem_name(&glb));
        let d = boom_core::prepare::import(&glb, &data, &name).unwrap();
        assert_eq!((name.as_str(), library::local_state(&data, &name)), ("scene", library::Local::Ready));
        assert!(!d.chunks.is_empty());
        assert_eq!(pick_name(&data, &stem_name(&glb)), "scene", "the second drop replaces the first");
        boom_core::prepare::import(&glb, &data, "scene").unwrap();
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_scene_with_a_missing_asset_or_file_opens_without_it() {
        let dir = tmp("missing");
        let path = dir.join("s.json");
        std::fs::write(&path, r#"{"seed": 1, "objects": [{"id": "a", "asset": "not_here", "pose": {"pos": [0, 0, 0]}}],
            "charges": [{"object": "a", "chunk": "c0", "point": [0, 0, 0], "normal": [0, 1, 0], "type": "blast", "yield": 1}]}"#).unwrap();
        let game = Game::open(dir.clone(), path);
        assert!(game.scene.objects.is_empty() && game.charges.is_empty());
        assert!(game.note.contains("not_here"), "{}", game.note);
        let game = Game::open(dir.clone(), dir.join("nothing.json"));
        assert!(game.scene.objects.is_empty() && game.note.starts_with("Could not open the scene"), "{}", game.note);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_detonation_drops_the_fragment_meshes_of_the_last_one() {
        let mut game = Game::empty(tmp("frag"));
        for k in ["scene/c0", "scene/c1.0", "scene/c1.0#inner", "o/c2.3.1"] {
            game.meshes.insert(k.into(), Handle::default());
        }
        game.charges.clear();
        game.detonate(game.sim.seed().wrapping_add(1));
        assert_eq!(game.meshes.keys().cloned().collect::<Vec<_>>(), ["scene/c0"]);
        let _ = std::fs::remove_dir_all(&game.data);
    }

    #[test]
    fn invalidate_drops_the_asset_its_meshes_materials_and_fragments() {
        let mut game = Game::empty(tmp("cache"));
        for k in ["scene/c0", "scene/c1", "scene_2/c0", "monitor_c01/c0", "obj1/c0.3"] {
            game.meshes.insert(k.into(), Handle::default());
        }
        for (name, part) in [("scene", 0), ("scene", 1), ("monitor_c01", 0)] {
            game.materials.insert_for_test(name, part);
        }
        invalidate(&mut game, "scene");
        let mut left: Vec<_> = game.meshes.keys().cloned().collect();
        left.sort();
        assert_eq!(left, ["monitor_c01/c0", "scene_2/c0"]);
        assert_eq!(game.materials.assets(), ["monitor_c01"]);
        let _ = std::fs::remove_dir_all(&game.data);
    }
}
