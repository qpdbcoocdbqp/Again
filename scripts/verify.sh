#!/usr/bin/env bash
# Full check before a commit or review: Rust tests and clippy, then the Python lint, layering and tests.
# Run from anywhere: scripts/verify.sh. Uses the shared venv at ~/.venv (override with VENV=...).
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="${VENV:-$HOME/.venv}"
if [ -x "$VENV/Scripts/python.exe" ]; then BIN="$VENV/Scripts"; else BIN="$VENV/bin"; fi

step() { printf '\n== %s\n' "$*"; }

step "BOOM_REQUIRE_DATA=1 cargo test --release (native/)"
# tests that need data/ fail instead of skipping (set BOOM_DATA when it lives elsewhere, e.g. in a worktree)
(cd native && BOOM_REQUIRE_DATA=1 cargo test --release)

step "cargo clippy --release --all-targets -- -D warnings (native/)"
(cd native && cargo clippy --release --all-targets -- -D warnings)

# Tracked files only, so stray local notebooks and scratch scripts do not fail the run.
step "ruff check (tracked .py files)"
git ls-files -z '*.py' | xargs -0 "$BIN/ruff" check --force-exclude

step "lint-imports"
"$BIN/lint-imports"

step "pytest"
"$BIN/python" -m pytest -q

printf '\nverify: all checks passed\n'
