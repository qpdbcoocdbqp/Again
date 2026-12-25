# AGENTS.md

## Verification
- `scripts/verify.sh` (Git Bash): Rust tests (fail without `data/`), `clippy -D warnings`, the self-test smoke run (opens the game window, needs a GPU), ruff, lint-imports, mypy, pytest. Run it before reporting work as done and include its output.
- Python always uses `~/.venv` (`$HOME/.venv`); never create a `.venv` inside the project.

## Explosion game (Rust only)
- The code is in `native/`: `boom-core` (physics, glb import, fracturing), `boom-app` (the Bevy game), `boom-sim` (`import`: turns any glb into game data).
- Run: `cd native && cargo run --release -p boom-app [scene.json]`. After changing code, run `cargo build --release` first; `cargo test` does not rebuild the executable.
- The web and Blender versions have been removed: do not add them back, and do not run the game in Blender (too slow).
- Recordings must be reproducible: the same seed must produce the same frames. Take special care when changing random numbers or the order of operations in `boom-core`.

## Data
- Assets live in `data/<asset>/boom/{physics.json,pieces.glb}`; they are gitignored and can be downloaded again.
- A worktree has no `data/`: set `BOOM_DATA=<main checkout>/data`.
- The game's Library downloads assets through `python -m app.boom.library_cli`, and `app/boom/prepare.py` preprocesses them from USD. Keep both Python files.

## Self-tests (environment variables, set when starting boom-app)
- `BOOM_SHOTS`, `BOOM_FX_SHOTS=<dir>`: automatic screenshots; `BOOM_PERF`, `BOOM_BENCH`: performance; `BOOM_DRIVE`: automated input; `BOOM_AUDIO=0`: mute.
- As soon as the window is created it is sent below the other windows (`boom-app/src/bottom.rs`) and does not take focus. Always run tests that open the game in the background, so they do not cover the user's windows.

## Do not touch
- `colab_quantize_flito.ipynb` (not under version control) and the verbatim-sliced third-party directories under `flito_lite/` (see `pyproject.toml`).
- `native/dev/` is not under version control.
- Do not add `Co-Authored-By` to commit messages.
