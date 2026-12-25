"""Smoke test of the game's BOOM_SHOTS self-test (needs a GPU and the prepared data/; run by scripts/verify.sh).

Runs native/target/release/boom-app.exe on native/boom-app/tests/fixtures/selftest.json and fails unless it exits 0,
saves every expected screenshot, none of them is black or one flat colour, and the aim picture had the hover outline.
The window opens under the other windows, so this does not cover what the user is working on.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent.parent
EXE = (
    ROOT
    / "native"
    / "target"
    / "release"
    / ("boom-app.exe" if os.name == "nt" else "boom-app")
)
SCENE = ROOT / "native" / "boom-app" / "tests" / "fixtures" / "selftest.json"
SHOTS = [
    "aim",
    "live",
    "done",
    "replay",
    "paused",
    "move",
    "mount_ceiling",
    "mount_wall",
    "inner_off",
]
HOVER = "self-test hover: outline and reach shown"


def problems(out: Path, log: str, code: int) -> list[str]:
    found = [] if code == 0 else [f"exit code {code}"]
    if HOVER not in log:
        found.append(f"log lacks {HOVER!r}")
    for name in SHOTS:
        png = out / f"{name}.png"
        if not png.is_file():
            found.append(f"{name}.png missing")
            continue
        with Image.open(png) as im:
            stat = ImageStat.Stat(im.convert("L"))
        if stat.mean[0] < 20 or stat.stddev[0] < 5:
            found.append(
                f"{name}.png is blank (mean {stat.mean[0]:.0f}, stddev {stat.stddev[0]:.0f})"
            )
    return found


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="boom_smoke_") as tmp:
        out = Path(tmp) / "shots"
        env = {**os.environ, "BOOM_SHOTS": str(out), "BOOM_AUDIO": "0"}
        run = subprocess.run(
            [str(EXE), str(SCENE)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
            check=False,
        )
        log = run.stdout + run.stderr
        found = problems(out, log, run.returncode)
    if found:
        print("self-test smoke FAILED:\n  " + "\n  ".join(found))
        print("\n".join(log.splitlines()[-30:]))
        return 1
    print(f"self-test smoke ok: exit 0, {len(SHOTS)} screenshots, hover outline shown")
    return 0


if __name__ == "__main__":
    sys.exit(main())
