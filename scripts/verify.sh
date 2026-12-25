#!/usr/bin/env bash
# Full check before a commit or review: Rust tests and clippy, then the Python lint, layering and tests.
# Run from anywhere: scripts/verify.sh. Uses the shared venv at ~/.venv (override with VENV=...).
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-$HOME/.venv}"
if [ -x "$VENV/Scripts/python.exe" ]; then BIN="$VENV/Scripts"; else BIN="$VENV/bin"; fi

step() { printf '\n== %s\n' "$*"; }

# no source file over MAX_LINES (split it instead); the third-party code copied verbatim into flito_lite is exempt
# (the same folders ruff skips, see pyproject.toml)
MAX_LINES=1200
step "file length (tracked .rs / .py at most $MAX_LINES lines)"
long=$(git ls-files -z -- '*.rs' '*.py' ':!flito_lite/models' ':!flito_lite/plibs' ':!flito_lite/trellis' \
    ':!flito_lite/dinov2' ':!flito_lite/eval_scripts' | xargs -0 wc -l | awk -v max="$MAX_LINES" '$2 != "total" && $1 > max')
if [ -n "$long" ]; then printf 'over %s lines:\n%s\n' "$MAX_LINES" "$long"; exit 1; fi
echo "ok"

step "BOOM_REQUIRE_DATA=1 cargo test --release (native/)"
# tests that need data/ fail instead of skipping (set BOOM_DATA when it lives elsewhere, e.g. in a worktree)
(cd native && BOOM_REQUIRE_DATA=1 cargo test --release)

step "cargo clippy --release --all-targets -- -D warnings (native/)"
(cd native && cargo clippy --release --all-targets -- -D warnings)

# the self-test opens the game (GPU; under the other windows) on the fixture scene: exit 0, screenshots, hover outline
step "self-test smoke (boom-app BOOM_SHOTS)"
(cd native && cargo build --release -p boom-app)
"$BIN/python" -I scripts/selftest_smoke.py

# Tracked files only, so stray local notebooks and scratch scripts do not fail the run.
step "ruff check (tracked .py files)"
git ls-files -z '*.py' | xargs -0 "$BIN/ruff" check --force-exclude

step "lint-imports"
"$BIN/lint-imports"

step "mypy (files from pyproject.toml)"
"$BIN/mypy"

step "pytest"
"$BIN/python" -m pytest -q

printf '\nverify: all checks passed\n'
