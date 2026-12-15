"""Materials (SDG) tab: 3D preview of recipe-driven material/scene variation, hosted by src/app.py.

The tab follows the page's shared asset dropdown; the browser asks Python only to build an asset's GLB, randomize,
validate and read/write YAML.
"""
import logging
from functools import lru_cache
from pathlib import Path

import gradio as gr

from app import recipe as rc
from app.asset import find_screen, list_assets, load_parts, size_of
from app.glb import build_glb
from app.sampler import randomize as sample
from src.model_viewer import MV_PATH
from src.simready import CACHE_DIR

UI_DIR = Path(__file__).parent / "ui"
log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def load(asset: str) -> dict:
    """Parts, default recipe and the GLB for an asset (built once per process, the 4 latest are kept)."""
    if asset not in list_assets():  # the browser passes asset names; never turn them into paths
        raise ValueError(f"unknown asset {asset!r}; downloaded: {', '.join(list_assets()) or 'none'}")
    parts = load_parts(asset)
    screen = find_screen(parts)
    defaults = rc.default_recipe(asset, [(p.name, p.material) for p in parts],
                                 parts[screen].name if screen is not None else None)
    glb = build_glb(parts, defaults, screen, CACHE_DIR / asset / "sdg_parts.glb")
    return {"parts": parts, "defaults": defaults, "glb": glb, "size": size_of(parts), "screen": screen}


def file_url(p: Path) -> str:
    return "/gradio_api/file=" + p.as_posix()


# ---------------------------------------------------------------- functions the browser calls
# Gradio hands a server function a single argument, so the browser sends one object; every call that works on a
# recipe also names the asset the page currently shows ("asset"), which load() checks against data/.
def init(asset: str) -> dict:
    """Everything the page needs to show `asset`. A failure comes back as {"error": message}, so the page can say so."""
    try:
        a = load(asset)
    except Exception as e:  # UI boundary: any unreadable asset must become a message, not a dead page
        log.exception("cannot load %s", asset)
        return {"error": f"{asset}: {e}"}
    return {
        "asset": asset,
        "src": file_url(a["glb"]),
        "mv": file_url(MV_PATH),
        "size_m": [round(float(x), 4) for x in a["size"]],
        "parts": [{"name": p.name, "material": p.material, "faces": p.faces, "tris": len(p.triangles),
                   "screen": i == a["screen"]} for i, p in enumerate(a["parts"])],
        "recipe": a["defaults"],
    }


def check(recipe: dict, asset: str) -> list[str]:
    """Validation problems of a recipe for `asset`."""
    a = load(asset)
    return rc.validate(recipe, [p.name for p in a["parts"]], screen_part=a["defaults"]["screen"]["part"], asset=asset)


def validate(req: dict) -> list[str]:
    """req = {"recipe": ..., "asset": name}."""
    return check(req["recipe"], req["asset"])


def randomize(req: dict) -> dict:
    """req = {"recipe": ..., "seed": int, "asset": name}. Sample a new look from the recipe's randomize section; same
    seed -> same result."""
    recipe, seed, asset = req["recipe"], req["seed"], req["asset"]
    errs = check(recipe, asset)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        errs.append("seed must be an integer in 0..4294967295")
    if errs:
        return {"errors": errs}
    return {"recipe": sample(recipe, load(asset)["defaults"], seed), "errors": []}


def dump_yaml(req: dict) -> dict:
    """req = {"recipe": ..., "asset": name}."""
    errs = check(req["recipe"], req["asset"])
    return {"yaml": None if errs else rc.to_yaml(req["recipe"]), "errors": errs}


def load_yaml(req: dict) -> dict:
    """req = {"text": YAML text, "asset": name}. The YAML must be for that asset (switch the asset first)."""
    asset = req["asset"]
    try:
        r = rc.from_yaml(req["text"], load(asset)["defaults"])
    except ValueError as e:
        return {"errors": [str(e)]}
    errs = check(r, asset)
    return {"recipe": None if errs else r, "errors": errs}


# ---------------------------------------------------------------- tab
def build_tab(asset: gr.Dropdown) -> None:
    """Add the "Materials (SDG)" tab. Its page gets the selected asset's name and only starts working (builds the GLB)
    once the tab is on screen."""
    with gr.Tab("Materials (SDG)"):
        page = gr.HTML(value=asset.value or "",
                       html_template=(UI_DIR / "ui.html").read_text(encoding="utf-8"),
                       css_template=(UI_DIR / "ui.css").read_text(encoding="utf-8"),
                       js_on_load=(UI_DIR / "ui.js").read_text(encoding="utf-8"),
                       server_functions=[init, randomize, dump_yaml, load_yaml, validate])
    asset.change(lambda name: name or "", asset, page)
