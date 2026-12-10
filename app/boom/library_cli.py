"""Command line front end of the asset library for the native game (native/boom-core/src/library.rs runs it).

    python -m app.boom.library_cli download NAME    fetch NAME from the catalog, then build its game data
    python -m app.boom.library_cli sync             rebuild data/catalog.db from Hugging Face

Progress is one line per step on stdout, flushed at once: `state <word>`, then `done <message>` or `error <message>`
(exit status 0 / 1). The name must be in the local catalog, so it cannot be turned into an arbitrary path.
"""
import sys

from app.asset import asset_available
from app.boom.library import in_catalog, sync_catalog
from app.boom.prepare import prepare
from src.simready import download_asset


def say(*words: str) -> None:
    print(*words, flush=True)


def download(name: str) -> int:
    if not in_catalog(name):
        say("error", f"{name} is not in the catalog (sync it first?)")
        return 1
    say("state", "downloading")
    try:
        download_asset(name)  # skips files that are complete, so it also repairs a partial download
        if not asset_available(name):
            raise RuntimeError("the download finished but no asset files appeared under data/")
    except Exception as e:  # noqa: BLE001 - whatever fails is reported to the game
        say("error", f"{type(e).__name__}: {e}"[:500])
        return 1
    say("state", "preparing")
    try:
        prepare(name)
    except Exception as e:  # noqa: BLE001 - the files stay on disk; the game shows why it cannot use them
        say("error", f"downloaded, but not playable: {e}"[:500])
        return 1
    say("done", "ready to play")
    return 0


def sync() -> int:
    say("state", "syncing")
    try:
        n = sync_catalog()
    except Exception as e:  # noqa: BLE001
        say("error", f"{type(e).__name__}: {e}"[:500])
        return 1
    say("done", f"{n} assets in the catalog")
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["download"] and len(argv) == 2:
        return download(argv[1])
    if argv == ["sync"]:
        return sync()
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
