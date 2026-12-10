# Again

Read data nvidia/simready-assets. Playing with [again](https://www.youtube.com/watch?v=S2IOrt-n2fc).

* **About Again**

> Again·YUI
>
> HOLIDAYS IN THE SUN


## Reference

- [nvidia/simready-assets](https://huggingface.co/datasets/nvidia/simready-assets)

## Install

```bash
uv sync
```

Dependencies are declared in `pyproject.toml`; add one with `uv add <package>`.

## Usage

Run all commands from the project root, inside the uv venv:

```bash
source .venv/bin/activate
```

```bash
python -m src.simready files IV_pole_a01          # list the asset's files and sizes (no download)
python -m src.simready show IV_pole_a01           # download the required files and open a matplotlib window
python -m src.simready show IV_pole_a01 out.png   # save as an image instead
python -m src.simready view IV_pole_a01           # polyscope interactive window (GPU, original resolution)
python -m src.simready view IV_pole_a01 out.png   # no window, save a polyscope screenshot only
```

`view` window controls: left-drag rotates, right-drag pans, scroll zooms; the left panel toggles each part and changes its color.

## Local catalog (SQLite)

```bash
python -m src.catalog sync                        # fetch the full asset list into data/catalog.db (~1-2 min)
python -m src.catalog search pole                 # offline query; * marks assets already downloaded
python -m src.catalog search --sort download --limit 20
```

Per asset it stores the file count, the total size, the size `download_asset()` actually downloads, and whether textures/thumbnail exist.

## Gradio web viewer

```bash
python -m src.app              # opens http://127.0.0.1:7860
python -m src.app --help       # --host, --port, --share
```

- Pick an asset already downloaded under `data/` from the dropdown to view it in 3D in the browser, with the official thumbnail, size, license and parts table
- Choose a decimation level (original / high / medium / low); lower it when there are too many triangles and the browser lags
- "Download new asset" at the bottom left downloads by name (geometry only, no textures)
- USD is converted to GLB and cached at `data/<asset>/preview_*.glb`, so reopening an asset does not convert it again

Downloaded files live in `data/<asset>/` and are not downloaded again on repeated runs.

## SDG material preview (TV_a01)

```bash
python -m app.sdg_app          # opens http://127.0.0.1:7870 (needs data/TV_a01 to be downloaded)
python -m tests.test_sdg       # checks
```

A 3D preview where each part (GeomSubset) of the TV gets its own color / roughness / metallic, the screen shows off / solid / color bars / noise, and the scene (background, exposure, pose) is editable. "Randomize" samples all of it from the ranges in the recipe; the same seed gives the same result. Recipes load/save as YAML. No textures are used. See `plan.md`.

## Explosion game "Again"

```bash
python -m app.boom.serve              # opens http://127.0.0.1:7880 (needs at least one asset under data/)
python -m app.boom.prepare TV_a01     # optional: build the game data ahead of time (otherwise built on first use)
python -m tests.test_boom             # data checks (needs TV_a01 and IV_pole_b01)
python -m tests.test_boom_browser     # plays the game in headless Edge (needs playwright)
python -m tests.test_boom_library     # library jobs and routes (fake downloads, no network)
python -m tests.test_boom_library_browser   # the Library dialog in headless Edge
python -m tests.test_boom_banner_browser    # bottom control banner layout
python -m tests.test_boom_charges_browser   # undo / remove / inside charges
python -m tests.test_boom_move_browser      # Move tool: drag, rotate, flip
python -m tests.test_boom_move_pole_browser # Move tool on the jointed IV pole
python -m tests.test_boom_mount_browser     # stacking, hanging from the ceiling / on a wall
python -m tests.test_boom_library_sync_browser  # Library when the catalog is not synced (temp DB, fake sync)
python -m tests.test_boom_room_browser      # walls / ceiling keep debris in; multi-object scenes and levels
python -m tests.test_boom_perf_browser      # frame rate on the real GPU(s), ~300 bodies (~4.5 min)
```

Click the object to place charges, detonate (Space), watch the debris fly with the asset's own physics materials
(density, friction, restitution), then press **Again** to replay the identical explosion or **New seed** for a different
break. Includes a sandbox and five challenge levels (`app/boom/levels.yaml`), two of them with several objects. three.js and Rapier are downloaded once
into `data/_vendor/` (SHA-256 checked). See `game-plan.md`.

Controls live in a banner at the bottom of the screen. Charges: **Undo** (Ctrl+Z), the × on each charge chip, or a
right/left click on a charge removes it; **Surface / Inside** (key I) places a charge on the surface or inside the
object (midway between the surface you click and the next one behind it; inside charges show through the shell).
**Move** tool (key M; C returns to charges): drag an object to slide it, Shift+drag to turn or tip it, **Flip** /
**Turn** / **Reset pose**; on release the object settles again and its charges move with it. The preview while dragging
is exactly what release builds. An object can be pushed right up to a wall; dropping it onto another one stacks it, and
what lies on an object moves and turns with it (unless that would push it into something: then it stays and drops).
The **Floor / Ceiling / Wall** menu hangs the selected object; a hung object holds still until a blast on it is strong
enough to tear it off. A wall-hung object is dragged anywhere on the walls (up, down, sideways, round a corner onto the
next wall, where it turns to face the room); **Turn** spins it in the wall's plane and **Flip** turns its back to the room.

Everything happens in a closed room (default 12 × 12 m, 4 m high; a scene or level may set its own `room`): the floor,
four walls and the ceiling are colliders, so debris bounces off them and stays inside. The walls are drawn from the
inside only, so a camera outside the room looks straight in. **Add** (under *Object*) puts another object into the
sandbox scene on the free floor spot nearest the centre (up to 8 objects); the Move tool's **Remove** takes the selected
object and its charges out again. One explosion acts on every object, and the results list each object's pieces and
spread.

**Library...** (button under *Object*) searches the local catalog (`data/catalog.db`), downloads an object in the
background (the server then builds its game data, so a finished download is known to be playable) and loads it with
one click. If the catalog was never synced the dialog offers **Sync catalog** (1-2 minutes). Downloads write to
`data/`; the server only accepts same-origin JSON `POST`s (`/download`, `/catalog/sync`) and binds to 127.0.0.1.

## Structure of each asset

```
<asset>/
  .metadata/com.nvidia.simready.root_usds.json   # path of the entry USD
  simready_usd/
    sm_<asset>_01.usd          # entry point
    payloads/geometries.usd    # geometry (the main size, about 20-70 MB)
    payloads/*.usda            # materials, physics (PhysX / MuJoCo / Newton)
    Textures/*.png             # textures (very large, not downloaded by default)
    source_assets/             # duplicate of the textures + MDL (not downloaded)
```

## Use in your own code

```python
from src.simready import download_asset, root_usd, load_meshes, plot_asset

d = download_asset("appliance_dishwasher_a01")   # textures are fetched only with textures=True
meshes = load_meshes(root_usd(d))                # [{"name", "vertices"(N,3) in meters, "faces"(M,3)}]
plot_asset(d, meshes)
```
