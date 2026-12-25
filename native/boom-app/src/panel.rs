//! The control panel at the bottom: its buttons, labels, replay and yield bars, the charge chips, and the HUD line.
use super::*;

#[derive(Component)]
pub(crate) struct UiAction(Action);

#[derive(Component)]
pub(crate) struct ReplayLabel; // the Replay / Pause / Play button's text

#[derive(Component)]
pub(crate) struct ReplayBar; // click or drag to seek

#[derive(Component)]
pub(crate) struct ReplayFill;

#[derive(Component)]
pub(crate) struct ReplayTime;

#[derive(Component)]
pub(crate) struct YieldLabel;

/// The text of the Speed button.
#[derive(Component)]
pub(crate) struct SpeedLabel;

/// The text of the sky (false) or the wind (true) button.
#[derive(Component)]
pub(crate) struct WeatherLabel(bool);

#[derive(Component)]
pub(crate) struct YieldBar; // click or drag to set the yield

#[derive(Component)]
pub(crate) struct YieldFill;

#[derive(Component)]
pub(crate) struct ToolRow(Tool); // the second panel row of a tool: shown while that tool is in use

#[derive(Component)]
pub(crate) struct MoveInfo;

#[derive(Component)]
pub(crate) struct ChargeList; // the charges placed (one chip each), or the last message

#[derive(Component)]
pub(crate) struct ChipAction(usize);

#[derive(Component)]
pub(crate) struct PanelRoot;

#[derive(Component)]
pub(crate) struct ReplayBox; // the replay bar and its time: only once the explosion is over

#[derive(Component)]
pub(crate) struct BusyRoot;

#[derive(Component)]
pub(crate) struct BusyText;

pub(crate) fn button(a: Action, label: &str, min_width: f32) -> impl Bundle {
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
pub(crate) fn labelled_button(a: Action, min_width: f32, marker: impl Component) -> impl Bundle {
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
pub(crate) fn speed_label(game: Res<Game>, mut q: Query<&mut Text, With<SpeedLabel>>) {
    let s = format!("Speed {}x [S]", game.speed);
    for mut t in &mut q {
        if t.0 != s {
            t.0 = s.clone();
        }
    }
}

/// The sky and wind buttons say what is in force.
pub(crate) fn weather_labels(game: Res<Game>, mut q: Query<(&mut Text, &WeatherLabel)>) {
    let w = &game.scene.weather;
    for (mut t, l) in &mut q {
        let s = if l.0 { format!("{} [G]", weather::wind_label(w)) } else { format!("Sky: {} [W]", weather::sky_label(w.sky)) };
        if t.0 != s {
            t.0 = s;
        }
    }
}

pub(crate) fn small_text(width: Val) -> impl Bundle {
    (Text::new(""), TextFont { font_size: FontSize::Px(14.0), ..default() }, TextColor(TEXT_ON), Node { min_width: width, ..default() })
}

pub(crate) fn spawn_panel(commands: &mut Commands) {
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
pub(crate) fn panel_buttons(q: Query<(&Interaction, &UiAction), Changed<Interaction>>, mut game: ResMut<Game>, mut lib: ResMut<libui::Library>, keys: Res<ButtonInput<KeyCode>>) {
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
pub(crate) fn tool_rows(game: Res<Game>, mut rows: Query<(&ToolRow, &mut Node)>, mut info: Query<&mut Text, With<MoveInfo>>) {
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
pub(crate) fn panel_style(game: Res<Game>, mut buttons: Query<(&UiAction, &Interaction, &mut BackgroundColor, &Children)>,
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
pub(crate) fn replay_bar(mut game: ResMut<Game>, bar: Query<(&Interaction, &RelativeCursorPosition), With<ReplayBar>>,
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

/// The panel's height (it grows when its rows wrap), for what must stay clear of it.
pub(crate) fn panel_layout(mut game: ResMut<Game>, q: Query<&ComputedNode, With<PanelRoot>>) {
    if let Ok(c) = q.single() {
        let h = c.size().y * c.inverse_scale_factor();
        if (h - game.panel_h).abs() > 0.5 {
            game.panel_h = h;
        }
    }
}

pub(crate) fn busy_overlay(game: Res<Game>, imp: Res<import::Importer>, mut root: Query<&mut Node, With<BusyRoot>>, mut text: Query<&mut Text, With<BusyText>>) {
    let label = game.pending.as_ref().map(|p| p.label.to_string()).or_else(|| imp.label());
    for mut n in &mut root {
        n.display = if label.is_some() { Display::Flex } else { Display::None };
    }
    for mut t in &mut text {
        t.0 = label.clone().unwrap_or_default();
    }
}

/// The charge list: one chip per charge (click removes it, hovering highlights its marker), or a hint / the last message.
pub(crate) fn chips(mut commands: Commands, game: Res<Game>, list: Query<Entity, With<ChargeList>>, mut signature: Local<String>) {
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
pub(crate) fn chip_hover(mut game: ResMut<Game>, chips: Query<(&Interaction, &ChipAction)>, pressed: Query<(&Interaction, &ChipAction), Changed<Interaction>>) {
    let hot = chips.iter().find(|(i, _)| **i != Interaction::None).map(|(_, c)| c.0);
    if game.hot != hot {
        game.hot = hot;
    }
    if let Some((_, c)) = pressed.iter().find(|(i, _)| **i == Interaction::Pressed) {
        game.remove(c.0);
    }
}

/// Click or drag on the yield bar sets the yield.
pub(crate) fn yield_bar(mut game: ResMut<Game>, bar: Query<(&Interaction, &RelativeCursorPosition), With<YieldBar>>, mut fill: Query<&mut Node, With<YieldFill>>) {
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

pub(crate) fn hud(game: Res<Game>, adapter: Option<Res<RenderAdapterInfo>>, diag: Res<DiagnosticsStore>, mut q: Query<&mut Text, With<Hud>>) {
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
