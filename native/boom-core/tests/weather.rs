//! The wind of the weather during an explosion, on a real asset (data/ of this checkout or of the main checkout;
//! skipped when absent): debris drifts downwind, the run stays deterministic, and calm weather changes nothing.
use boom_core::asset::Asset;
use boom_core::sim::{Object, Phase, Pose3, Scene, Sim, Sky, Weather};
use std::collections::HashMap;
use std::path::PathBuf;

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

/// The recorded frames of one detonation of monitor_c01 in `weather`.
fn run(assets: &HashMap<String, Asset>, weather: Weather) -> Vec<Vec<[f32; 7]>> {
    let scene = Scene { seed: 3, charges: vec![], objects: vec![Object { id: "m".into(), asset: "monitor_c01".into(),
        pose: Pose3 { pos: [0.0, 0.0, 0.0], mount: None, yaw: 0.0, rot: None } }], room: None, skip_covered: false, weather };
    let settled = Sim::new(&scene, assets);
    let ch = settled.charge_at("m", "c15", "blast", 1.0);
    let mut sim = settled.snapshot();
    sim.detonate(&[ch]);
    while sim.phase == Phase::Live {
        sim.tick();
    }
    sim.frames
}

fn mean_x(frame: &[[f32; 7]]) -> f32 {
    frame.iter().map(|p| p[0]).sum::<f32>() / frame.len() as f32
}

#[test]
fn wind_blows_debris_downwind_deterministically() {
    let Some(data) = data_dir() else { println!("no data, skipped"); return };
    let mut assets = HashMap::new();
    assets.insert("monitor_c01".to_string(), Asset::load(&data.join("monitor_c01")).unwrap());
    let calm = run(&assets, Weather::default());
    // a calm sky of any kind is the same explosion as no weather at all
    assert_eq!(calm, run(&assets, Weather { sky: Sky::Snow, wind_mps: 0.0, wind_dir_deg: 90.0 }));
    let gale = Weather { sky: Sky::Sand, wind_mps: 20.0, wind_dir_deg: 0.0 };
    let windy = run(&assets, gale);
    assert_eq!(windy, run(&assets, gale), "same seed and weather, same frames");
    let (c, w) = (mean_x(calm.last().unwrap()), mean_x(windy.last().unwrap()));
    println!("mean x at rest: calm {c:.3} m, 20 m/s towards +x {w:.3} m ({} / {} frames)", calm.len(), windy.len());
    assert!(w > c + 0.05, "debris drifts downwind: calm {c}, windy {w}");
}

#[test]
fn wind_has_gusts_around_its_mean_and_its_direction() {
    let w = Weather { sky: Sky::Clear, wind_mps: 10.0, wind_dir_deg: 90.0 };
    let v: Vec<[f32; 3]> = (0..1200).map(|i| w.wind_at(i as f32 / 120.0)).collect();
    assert!(v.iter().all(|u| u[0].abs() < 1e-4 && u[1] == 0.0 && (6.5..13.5).contains(&u[2])), "towards +z, within +-35 %");
    let mean = v.iter().map(|u| u[2]).sum::<f32>() / v.len() as f32;
    assert!((mean - 10.0).abs() < 1.0, "{mean}");
    assert_eq!(Weather::default().wind_at(1.0), [0.0; 3]);
    let s: Scene = serde_json::from_str(r#"{"seed": 1, "objects": []}"#).unwrap();
    assert_eq!(s.weather, Weather::default());
    let s: Scene = serde_json::from_str(r#"{"seed": 1, "objects": [], "weather": {"sky": "storm", "wind_mps": 4}}"#).unwrap();
    assert_eq!((s.weather.sky, s.weather.wind_mps), (Sky::Storm, 4.0));
}
