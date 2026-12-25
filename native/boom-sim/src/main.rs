//! Command-line tools of the native game. One so far:
//!
//!     boom-sim import <file.glb> --name NAME [--data DIR]
//!         turn any glb (one exported from Blender, say) into the game data of asset NAME: writes
//!         DIR/NAME/boom/{physics.json,pieces.glb} and the import marker the asset library lists (see
//!         boom_core::prepare). DIR defaults to the repository's data/.
//!
//! (A `serve` mode that drove the engine over stdin for the former Blender version was removed with it; the rules it
//! exercised are tested in boom-core, tests/moves.rs.)
use std::path::{Path, PathBuf};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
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

const USAGE: &str = "usage: boom-sim import <file.glb> --name NAME [--data DIR]";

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

#[cfg(test)]
mod tests;
