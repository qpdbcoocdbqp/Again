//! The library window (library.js): search the catalog, download assets, add them to the scene, delete them.
//! `L` or the Library button opens it; while it is open the keyboard goes to the search box (Esc closes it).
//! Downloads run as background jobs (boom_core::library), so the game keeps running while one is in progress.
use super::{Game, BUTTON_BG, BUTTON_HOVER, BUTTON_ON, BUTTON_PRESS, PANEL_BG, TEXT_ON, TEXT_OFF};
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::mouse::MouseWheel;
use bevy::ui::RelativeCursorPosition;
use bevy::input::ButtonState;
use bevy::prelude::*;
use boom_core::library::{self, human, Jobs, Kind, Local, State, PAGE};
use std::path::PathBuf;

struct LibRow {
    name: String,
    size: String,
    local: Local,
}

#[derive(Resource)]
pub struct Library {
    pub open: bool,
    query: String,
    page: usize,
    only_downloaded: bool,
    jobs: Jobs,
    data: PathBuf,
    db: PathBuf,
    rows: Vec<LibRow>,
    total: usize,
    synced: bool,
    note: String,
    confirm: Option<String>, // the asset whose Delete was pressed once
    finished: usize,         // jobs that had ended at the last refresh
    dirty: bool,             // rows or labels changed: rebuild the list
    signature: String,       // what the jobs looked like at the last refresh
}

impl Library {
    pub fn new(data: PathBuf, root: PathBuf) -> Library {
        let db = library::catalog_path(&data);
        let mut l = Library { open: false, query: String::new(), page: 0, only_downloaded: false, jobs: Jobs::new(root, library::python()), data, db,
            rows: vec![], total: 0, synced: true, note: String::new(), confirm: None, finished: 0, dirty: true, signature: String::new() };
        l.refresh_rows();
        l
    }

    /// Number of jobs that are waiting or running.
    pub fn active(&self) -> usize {
        self.jobs.snapshot().iter().filter(|j| j.active()).count()
    }

    fn refresh_rows(&mut self) {
        let q = self.query.to_lowercase();
        if self.only_downloaded {
            let all: Vec<_> = library::local_assets(&self.data).into_iter().filter(|(n, _)| n.to_lowercase().contains(&q)).collect();
            self.total = all.len();
            self.synced = true;
            self.page = self.page.min(self.total.saturating_sub(1) / PAGE);
            self.rows = all.into_iter().skip(self.page * PAGE).take(PAGE)
                .map(|(name, local)| LibRow { size: human(library::disk_bytes(&self.data.join(&name))), name, local }).collect();
        } else {
            match library::query(&self.db, &self.query, PAGE, self.page * PAGE) {
                Ok(Some((total, rows))) => {
                    self.synced = true;
                    self.total = total;
                    self.page = self.page.min(total.saturating_sub(1) / PAGE);
                    self.rows = rows.into_iter().map(|r| LibRow { local: library::local_state(&self.data, &r.name), size: human(r.download_bytes), name: r.name }).collect();
                }
                Ok(None) => { self.synced = false; self.total = 0; self.rows.clear(); }
                Err(e) => { self.note = e; self.total = 0; self.rows.clear(); }
            }
        }
        self.dirty = true;
    }

    /// Self-test: open the window searching for `name`, and queue its download.
    pub fn selftest_start(&mut self, name: &str) {
        self.open = true;
        self.query = name.to_string();
        self.page = 0;
        self.jobs.submit(Kind::Download(name.to_string()));
        self.refresh_rows();
    }

    pub fn busy(&self) -> bool {
        self.jobs.busy()
    }

    /// An import (import.rs) ended: say so here and list what is on disk now (`list`: in Downloaded only, where imports are).
    pub fn imported(&mut self, note: String, list: bool) {
        self.note = note;
        if list {
            self.only_downloaded = true;
            self.page = 0;
        }
        self.refresh_rows();
    }

    /// Self-test: log how the download ended and what is on disk, then delete the asset again.
    pub fn selftest_finish(&mut self, name: &str) {
        let job = self.jobs.latest(&Kind::Download(name.to_string()));
        info!("selftest download: {:?}, on disk {:?}", job.map(|j| j.state), library::local_state(&self.data, name));
        info!("selftest delete: {:?}", library::delete_asset(&self.data, name));
        self.refresh_rows();
    }

    fn pages(&self) -> usize {
        self.total.div_ceil(PAGE).max(1)
    }

    /// What the row of `name` says: a running job, else what is on disk.
    fn status(&self, r: &LibRow) -> (String, bool) {
        if let Some(j) = self.jobs.latest(&Kind::Download(r.name.clone())) {
            let short = |m: &str| m.chars().take(48).collect::<String>();
            match &j.state {
                State::Queued => return ("queued".into(), true),
                State::Downloading => return (format!("downloading{}", j.percent.map_or(String::new(), |p| format!(" {p}%"))), true),
                State::Preparing => return ("building game data".into(), true),
                State::Error(m) if matches!(r.local, Local::Absent | Local::Partial) => return (format!("error: {}", short(m)), false),
                _ => {}
            }
        }
        (match r.local { Local::Ready => "ready", Local::Partial => "incomplete", Local::Absent => "" }.into(), false)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Cmd {
    Close,
    Sync,
    Only,
    Prev,
    Next,
    Download(String),
    Add(String),
    Delete(String),
}

#[derive(Component)]
pub struct LibRoot;
#[derive(Component)]
pub struct LibPanel;
#[derive(Component)]
pub struct LibAction(Cmd);
#[derive(Component)]
pub struct LibSearch;
#[derive(Component)]
pub struct LibStatus;
#[derive(Component)]
pub struct LibList;
#[derive(Component)]
pub struct LibPage;
#[derive(Component)]
pub struct LibOnlyLabel;
#[derive(Component)]
pub struct LibButtonLabel;

fn text(s: impl Into<String>, size: f32) -> impl Bundle {
    (Text::new(s), TextFont { font_size: FontSize::Px(size), ..default() }, TextColor(TEXT_ON))
}

fn button(cmd: Cmd, label: &str, width: f32) -> impl Bundle {
    (
        Button,
        LibAction(cmd),
        Node { min_width: px(width), flex_shrink: 0.0, height: px(30), padding: UiRect::horizontal(px(10)), justify_content: JustifyContent::Center, align_items: AlignItems::Center,
            border_radius: BorderRadius::all(px(6)), ..default() },
        BackgroundColor(BUTTON_BG),
        children![text(label, 14.0)],
    )
}

pub fn spawn(commands: &mut Commands) {
    commands.spawn((
        LibRoot,
        Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), padding: UiRect::bottom(px(92)),
            justify_content: JustifyContent::Center, align_items: AlignItems::Center, display: Display::None, ..default() },
        children![(
            Interaction::default(), // over the window: the scene behind does not get the clicks
            RelativeCursorPosition::default(),
            LibPanel,
            Node { width: px(980), max_width: percent(96), max_height: percent(100), overflow: Overflow::clip_y(), flex_wrap: FlexWrap::NoWrap, flex_direction: FlexDirection::Column, row_gap: px(8), padding: UiRect::all(px(14)),
                border_radius: BorderRadius::all(px(10)), ..default() },
            BackgroundColor(PANEL_BG.with_alpha(0.97)),
            children![
                (Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(8), height: px(34), ..default() },
                    children![
                        text("Library", 18.0),
                        (Node { flex_grow: 1.0, min_width: px(120), height: px(30), padding: UiRect::horizontal(px(10)), align_items: AlignItems::Center,
                            border: UiRect::all(px(1)), border_radius: BorderRadius::all(px(6)), ..default() },
                            BorderColor::all(Color::srgb(0.45, 0.5, 0.6)), BackgroundColor(Color::srgb(0.08, 0.09, 0.11)),
                            children![(LibSearch, text("", 15.0))]),
                        (Button, LibAction(Cmd::Only),
                            Node { min_width: px(190), flex_shrink: 0.0, height: px(30), padding: UiRect::horizontal(px(10)), justify_content: JustifyContent::Center, align_items: AlignItems::Center,
                                border_radius: BorderRadius::all(px(6)), ..default() },
                            BackgroundColor(BUTTON_BG), children![(LibOnlyLabel, text("Downloaded only", 14.0))]),
                        crate::import::import_button(),
                        button(Cmd::Sync, "Sync catalog", 120.0),
                        button(Cmd::Close, "Close", 70.0),
                    ]),
                (LibStatus, text("", 14.0)),
                (Node { flex_direction: FlexDirection::Row, column_gap: px(8), ..default() },
                    children![(text("Asset", 12.0), Node { width: px(340), ..default() }), (text("Download size", 12.0), Node { width: px(100), ..default() }), text("State", 12.0)]),
                (LibList, Node { flex_direction: FlexDirection::Column, row_gap: px(4), min_height: px(0), flex_shrink: 1.0, overflow: Overflow::clip_y(), ..default() }),
                (Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(8), height: px(34), ..default() },
                    children![button(Cmd::Prev, "Prev [PgUp]", 70.0), button(Cmd::Next, "Next [PgDn]", 70.0), (LibPage, text("", 14.0))]),
            ]
        )],
    ));
}

/// The Library button's label: a count while jobs run.
pub fn button_label(lib: Res<Library>, mut q: Query<&mut Text, With<LibButtonLabel>>) {
    let s = match lib.active() { 0 => "Library [L]".to_string(), n => format!("Library ({n} running) [L]") };
    for mut t in &mut q {
        if t.0 != s {
            t.0 = s.clone();
        }
    }
}

/// Typing goes to the search box; Esc closes. Resets to the first page when the text changes.
pub fn typing(mut lib: ResMut<Library>, mut events: MessageReader<KeyboardInput>) {
    if !lib.open {
        events.clear();
        return;
    }
    let before = lib.query.clone();
    for e in events.read() {
        if e.state != ButtonState::Pressed {
            continue;
        }
        match &e.logical_key {
            Key::Escape => lib.open = false,
            Key::PageUp => { lib.page = lib.page.saturating_sub(1); lib.refresh_rows(); }
            Key::PageDown => { lib.page = (lib.page + 1).min(lib.pages() - 1); lib.refresh_rows(); }
            Key::Backspace => { lib.query.pop(); }
            Key::Space => lib.query.push(' '),
            Key::Character(s) if s.chars().all(|c| c.is_ascii_graphic()) && lib.query.len() < 40 => lib.query.push_str(s),
            _ => {}
        }
    }
    if lib.query != before {
        lib.page = 0;
        lib.confirm = None;
        lib.refresh_rows();
    }
}

/// The wheel pages the list; a click outside the window closes it.
pub fn wheel_and_outside(mut lib: ResMut<Library>, mut wheel: MessageReader<MouseWheel>, buttons: Res<ButtonInput<MouseButton>>, panel: Query<&RelativeCursorPosition, With<LibPanel>>,
    game: Res<Game>, windows: Query<&Window, With<bevy::window::PrimaryWindow>>) {
    if !lib.open {
        wheel.clear();
        return;
    }
    let over = panel.iter().any(|r| r.cursor_over());
    for w in wheel.read() {
        if over && w.y != 0.0 {
            lib.page = if w.y < 0.0 { (lib.page + 1).min(lib.pages() - 1) } else { lib.page.saturating_sub(1) };
            lib.refresh_rows();
        }
    }
    // a click on the scene (not on the bottom panel, whose Library button toggles the window itself) closes it
    let on_scene = windows.single().ok().and_then(|w| w.cursor_position().map(|c| c.y < w.height() - game.panel_h)).unwrap_or(false);
    if buttons.just_pressed(MouseButton::Left) && !over && on_scene {
        lib.open = false;
    }
}

/// Button presses of the window.
pub fn actions(mut lib: ResMut<Library>, mut game: ResMut<Game>, q: Query<(&Interaction, &LibAction), Changed<Interaction>>) {
    let pressed: Vec<Cmd> = q.iter().filter(|(i, _)| **i == Interaction::Pressed).map(|(_, a)| a.0.clone()).collect();
    for cmd in pressed {
        if !matches!(cmd, Cmd::Delete(_)) {
            lib.confirm = None;
        }
        match cmd {
            Cmd::Close => lib.open = false,
            Cmd::Sync => { lib.jobs.submit(Kind::Sync); lib.note.clear(); }
            Cmd::Only => { lib.only_downloaded = !lib.only_downloaded; lib.page = 0; lib.refresh_rows(); }
            Cmd::Prev => { lib.page = lib.page.saturating_sub(1); lib.refresh_rows(); }
            Cmd::Next => { lib.page = (lib.page + 1).min(lib.pages() - 1); lib.refresh_rows(); }
            Cmd::Download(n) => { lib.jobs.submit(Kind::Download(n)); lib.note.clear(); lib.dirty = true; }
            Cmd::Add(n) => {
                lib.note = match game.add_object(&n) {
                    Ok(id) => { lib.open = false; format!("Added {n} as {id}.") }
                    Err(e) => e,
                };
                game.note = lib.note.clone();
                lib.dirty = true;
            }
            Cmd::Delete(n) => {
                if game.scene.objects.iter().any(|o| o.asset == n) {
                    lib.note = format!("{n} is in the scene: remove its objects first.");
                } else if lib.confirm.as_deref() != Some(&n) {
                    lib.confirm = Some(n);
                } else {
                    lib.confirm = None;
                    lib.note = match library::delete_asset(&lib.data, &n) {
                        Ok(()) => { game.assets.remove(&n); format!("Deleted {n}.") }
                        Err(e) => e,
                    };
                    lib.refresh_rows();
                }
                lib.dirty = true;
            }
        }
    }
}

/// Notice job progress (a changed job list rebuilds the rows: statuses and buttons), and when one ends, what is on disk.
pub fn watch_jobs(mut lib: ResMut<Library>, mut game: ResMut<Game>) {
    let sig = format!("{:?}", lib.jobs.snapshot().iter().map(|j| (&j.kind, &j.state, j.percent)).collect::<Vec<_>>());
    if sig != lib.signature {
        let done: Vec<_> = lib.jobs.snapshot().into_iter().filter(|j| !j.active()).collect();
        let ended = done.len() > lib.finished;
        if ended && !lib.open
            && let Some(j) = done.last() {
                game.note = match (&j.kind, &j.state) {
                    (Kind::Download(n), State::Done(_)) => format!("Downloaded {n}: open the Library (L) to add it."),
                    (Kind::Download(n), State::Error(m)) => format!("Download of {n} failed: {m}"),
                    (_, State::Done(m)) => m.clone(),
                    (_, State::Error(m)) => format!("Library job failed: {m}"),
                    _ => String::new(),
                };
            }
        lib.finished = done.len();
        lib.signature = sig;
        if ended || lib.open {
            lib.refresh_rows();
        }
        lib.dirty = true;
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity, reason = "a Bevy system: the Text queries must be disjoint, which takes the With/Without filters")]
pub fn view(mut commands: Commands, mut lib: ResMut<Library>, game: Res<Game>, mut root: Query<&mut Node, With<LibRoot>>, list: Query<Entity, With<LibList>>,
    mut search: Query<&mut Text, (With<LibSearch>, Without<LibStatus>, Without<LibPage>, Without<LibOnlyLabel>)>,
    mut status: Query<&mut Text, (With<LibStatus>, Without<LibSearch>, Without<LibPage>, Without<LibOnlyLabel>)>,
    mut page: Query<&mut Text, (With<LibPage>, Without<LibSearch>, Without<LibStatus>, Without<LibOnlyLabel>)>,
    mut only: Query<&mut Text, (With<LibOnlyLabel>, Without<LibSearch>, Without<LibStatus>, Without<LibPage>)>, time: Res<Time>) {
    for mut n in &mut root {
        n.display = if lib.open { Display::Flex } else { Display::None };
        n.padding = UiRect::new(px(0), px(0), px(8), px(game.panel_h + 8.0));
    }
    if !lib.open {
        return;
    }
    let cursor = if ((time.elapsed_secs() * 2.0) as u32).is_multiple_of(2) { "_" } else { " " };
    for mut t in &mut search {
        t.0 = if lib.query.is_empty() { format!("{cursor}type to search, e.g. chair") } else { format!("{}{cursor}", lib.query) };
    }
    let sync = lib.jobs.latest(&Kind::Sync);
    let line = match (&sync, lib.note.is_empty()) {
        (Some(j), _) if j.active() => "Syncing the catalog from Hugging Face (about 2 minutes)...".to_string(),
        (_, false) => lib.note.clone(),
        (Some(j), true) => match &j.state { State::Done(m) => m.clone(), State::Error(m) => format!("Sync failed: {m}"), _ => String::new() },
        (None, true) if !lib.synced => "The catalog is empty: press Sync catalog.".into(),
        (None, true) => "Type to search, wheel / PgUp / PgDn change page, Esc or a click outside closes. Download fetches an asset, Add puts it in the scene. Import glb... (or drop a .glb on the window) brings in a Blender export.".into(),
    };
    for mut t in &mut status {
        t.0 = line.clone();
    }
    for mut t in &mut page {
        t.0 = format!("page {}/{}   {} {}", lib.page + 1, lib.pages(), lib.total, if lib.only_downloaded { "downloaded" } else { "in the catalog" });
    }
    for mut t in &mut only {
        t.0 = format!("Downloaded only: {}", if lib.only_downloaded { "on" } else { "off" });
    }
    if !lib.dirty {
        return;
    }
    lib.dirty = false;
    let Ok(list) = list.single() else { return };
    commands.entity(list).despawn_children();
    for r in &lib.rows {
        let (mut state, busy) = lib.status(r);
        if r.local != Local::Absent && lib.data.join(&r.name).join(library::IMPORT_MARKER).exists() {
            state = if state.is_empty() { "imported".into() } else { format!("{state}, imported") };
        }
        let sure = lib.confirm.as_deref() == Some(&r.name);
        let mut buttons: Vec<(Cmd, &str, f32)> = vec![];
        if !busy {
            match r.local {
                Local::Absent => buttons.push((Cmd::Download(r.name.clone()), "Download", 90.0)),
                Local::Partial => buttons.push((Cmd::Download(r.name.clone()), "Repair", 90.0)),
                Local::Ready => buttons.push((Cmd::Add(r.name.clone()), "Add", 90.0)),
            }
            if r.local != Local::Absent {
                buttons.push((Cmd::Delete(r.name.clone()), if sure { "Sure?" } else { "Delete" }, 80.0));
            }
        }
        commands.entity(list).with_children(|p| {
            p.spawn(Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(8), height: px(34), ..default() })
                .with_children(|row| {
                    row.spawn((text(r.name.clone(), 14.0), Node { width: px(340), ..default() }));
                    row.spawn((text(r.size.clone(), 14.0), Node { width: px(100), ..default() }));
                    let colour = if state.starts_with("error") { Color::srgb(1.0, 0.5, 0.45) } else if r.local == Local::Ready { Color::srgb(0.55, 0.85, 0.6) } else { TEXT_OFF };
                    row.spawn((Text::new(state), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(colour), Node { width: px(190), ..default() }));
                    for (cmd, label, w) in buttons {
                        row.spawn(button(cmd, label, w));
                    }
                });
        });
    }
}

/// Button colours.
pub fn style(mut q: Query<(&LibAction, &Interaction, &mut BackgroundColor)>, lib: Res<Library>) {
    for (a, i, mut bg) in &mut q {
        bg.0 = match (a.0 == Cmd::Only && lib.only_downloaded, i) {
            (true, _) => BUTTON_ON,
            (_, Interaction::Pressed) => BUTTON_PRESS,
            (_, Interaction::Hovered) => BUTTON_HOVER,
            _ => BUTTON_BG,
        };
    }
}
