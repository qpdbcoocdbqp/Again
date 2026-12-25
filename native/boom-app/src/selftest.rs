//! Self-tests started by environment variables: BOOM_PERF (idle and explosion speed), BOOM_SHOTS (screenshots of
//! every stage), BOOM_DRIVE (the Move tool through the real mouse path). Each exits when done.
use super::*;

/// Self-test BOOM_PERF=1 (give a scene): idle for 25 s (frames are counted from 5 s to 25 s, for sampling CPU / GPU
/// from outside), then remove an object (timing the rebuild) and blow the rest up and log how fast the explosion ran against real time.
#[derive(Default)]
pub(crate) struct Perf {
    idle_frames: u32,
    live: Option<(Instant, u32)>,
    done: bool,
}

pub(crate) fn perf(time: Res<Time<Real>>, mut game: ResMut<Game>, mut p: Local<Perf>, mut exit: MessageWriter<AppExit>) {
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
pub(crate) struct Shots {
    dir: PathBuf,
    frame: u32,
    stage: u32,
    at: u32, // frame the current stage started
}

impl Shots {
    pub(crate) fn new(dir: PathBuf) -> Shots {
        Shots { dir, frame: 0, stage: 0, at: 0 }
    }
}

/// Self-test: aim, detonate, wait for the end, replay; a screenshot at each stage, then exit.
#[allow(clippy::too_many_arguments, reason = "a Bevy system: each argument is one resource or query it needs")]
pub(crate) fn shots(mut commands: Commands, mut s: ResMut<Shots>, mut game: ResMut<Game>, diag: Res<DiagnosticsStore>,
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
pub(crate) fn drive(mut commands: Commands, mut game: ResMut<Game>, mut buttons: ResMut<ButtonInput<MouseButton>>, mut keys: ResMut<ButtonInput<KeyCode>>, mut windows: Query<&mut Window, With<PrimaryWindow>>,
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
