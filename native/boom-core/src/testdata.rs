//! Where the tests find the prepared assets (data/ is not in git). One copy, used by the tests of every crate.
use std::path::{Path, PathBuf};

/// The data/ that holds every one of `assets` prepared (`<asset>/boom/physics.json`): `$BOOM_DATA`, else this
/// checkout's, else the main checkout's when this is a git worktree (`.git` is then a file
/// `gitdir: <main>/.git/worktrees/<name>`). None when there is no such data/, and the test skips itself; but with
/// `BOOM_REQUIRE_DATA=1` (scripts/verify.sh sets it) that panics instead, so a run without data cannot pass.
pub fn data_dir(assets: &[&str]) -> Option<PathBuf> {
    let found = candidates().into_iter().find(|d| assets.iter().all(|a| d.join(a).join("boom/physics.json").is_file()));
    if found.is_none() && std::env::var_os("BOOM_REQUIRE_DATA").is_some_and(|v| v == "1") {
        panic!("BOOM_REQUIRE_DATA=1 but no data/ has {assets:?} prepared (looked in {:?})", candidates());
    }
    if found.is_none() {
        println!("skipped: no data/ with {assets:?} (set BOOM_DATA)");
    }
    found
}

fn candidates() -> Vec<PathBuf> {
    if let Some(d) = std::env::var_os("BOOM_DATA") {
        return vec![PathBuf::from(d)];
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut cands = vec![root.join("data")];
    if let Ok(s) = std::fs::read_to_string(root.join(".git"))
        && let Some(gitdir) = s.trim().strip_prefix("gitdir:")
        && let Some(main_git) = Path::new(gitdir.trim()).ancestors().find(|a| a.file_name().is_some_and(|n| n == ".git"))
        && let Some(main) = main_git.parent()
    {
        cands.push(main.join("data"));
    }
    cands
}
