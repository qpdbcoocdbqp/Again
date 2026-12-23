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
python -m src.app
```

- Web UI `http://localhost:7860`


Asset dropdown + Refresh list (top, shared by every tab) : pick a downloaded asset

`Viewer` tab:

- Thumbnail, size, license, parts table
- Decimation (original / high / medium / low) : lower it if the browser lags
- Per-part show / hide, opacity, Solo selected

`Materials (SDG)` tab:

- Per-part color / roughness / metallic
- Screen : off / solid / color bars / noise
- Scene : background, exposure, pose
- Randomize : sample everything from the recipe ranges (same seed, same result)
- Recipe : load / save as YAML

`Catalog` tab:

- Search / sort the local catalog
- Download new asset : download by name, geometry only

Files live in `data/<asset>/`; the GLB previews are cached next to them (`preview_*.glb`, `sdg_parts.glb`).

## Explosion game "Again"

```bash
python -m app.boom.serve              # opens http://127.0.0.1:7880 (needs at least one asset under data/)
```

Click the object to place charges, detonate (Space), watch the debris fly with the asset's own physics materials (density, friction, restitution), then press **Again** to replay the identical explosion or **New seed** for a different break. Includes a sandbox and five challenge levels (`app/boom/levels.yaml`), two of them with several objects. three.js and Rapier are downloaded once into `data/_vendor/` (SHA-256 checked).

Controls (banner at the bottom of the screen):

- `Space` : detonate
- `C` : charge tool (click the object to place a charge)
- `I` : toggle charge placement, surface / inside
- `Ctrl+Z` : undo last charge (also: click a charge, or its × chip, to remove it)
- `M` : move tool — drag to slide, `Shift`+drag to turn / tip
- Flip / Turn / Reset pose : buttons in the move tool
- Floor / Ceiling / Wall : menu to hang the selected object
- Add / Remove : add another object to the sandbox (max 8) / remove the selected one
- Library... : search the local catalog, download and load an object

The room is closed (default 12 × 12 × 4 m), so debris stays inside. Downloads write to `data/`; the server binds to 127.0.0.1.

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

## Blender

```bash
uv pip install bpy      # once; not a project dependency
python -m app.boom.blender monitor_c01                                  # import boom/pieces.glb, check it, save boom/pieces.blend
python -m app.boom.blender monitor_c01 --export out.glb                 # re-export through Blender and verify names / bounds
python -m app.boom.blender --all
```

Each chunk is one Blender object named like `physics.json`'s `node`; the check compares names, triangle counts and
bounds with `physics.json`. `bpy` and `usd-core` (`pxr`) cannot be imported in one process, so the module never imports `app.boom.prepare`.

## Blender version (add-on)

The same game inside Blender, as a sandbox (no levels): arrange the scene with the Move tool, click-to-place charges
(surface / inside, blast / shaped, up to 8 charges of yield up to 2.0), detonate, Again (replays the identical
explosion), New seed, Reset, and the result card. A Library panel browses the SimReady catalog and downloads more
assets. Blender's own rigid bodies cannot take the blast's impulses, so the physics is the native engine
(`native/boom-sim serve`, a session around the Rapier `Sim` and Move tool rules of `native/boom-core`), and Blender
plays its recording back as keyframes, then renders it.

```bash
cd native && cargo build --release -p boom-sim && cd ..   # once: the engine
blender --python app/boom/blendgame/start.py              # Blender app: sidebar (N) > Boom
python -m app.boom.blendgame.play --add monitor_c01 --op obj2:mount=wall --charge obj2/c0:1.5 --render out.png   # headless (bpy module)
```

In the Boom tab: pick an object, **New scene**, then **Play** and pick a tool (C / M):

- **Charge**: click the object to place a charge; clicking a charge marker removes it. Keys: I inside, T blast /
  shaped, [ ] yield (Shift: ×5), Ctrl+Z undo the last charge, Del clear.
- **Move**: click selects, drag moves (dropped onto another object it stacks there), Shift+drag turns or tips it.
  The sidebar has Flip, Turn, Reset pose, Floor / Ceiling / Wall, Remove, Undo move and Add (at most 8 objects).
  Keys: Del remove, Ctrl+Z undo the last move, Esc deselect.
- Both: Space detonate / replay, R again, N new seed, Backspace reset, Esc stop.

The **Library** panel searches the catalog (`data/catalog.db`; **Sync catalog** builds it), downloads an asset and builds
its game data in the background (with the project's Python, `$BOOM_PYTHON` or `~/.venv`: Blender's own has no USD),
adds a downloaded asset to the scene, or deletes it. Only assets with game data (`data/<asset>/boom/`) can be played.

`play` builds the sandbox from `--asset` (obj1) and each `--add` (obj2, ...), applies each `--op OBJECT:turn|flip|reset|
remove|mount=floor|ceiling|wall`, then places the charges `OBJECT/CHUNK:YIELD[:shaped][:inside]` (on the chunk's vertex
nearest its centroid). `--new-seed`, `--json`, `--frame N|end`, `--save run.blend` are optional. Not ported yet:
effects, sound and saved scenes.

## Game keys (web)

Space detonate / replay, R again, N new seed, Backspace reset, C / M tools, I surface / inside, T blast / shaped,
[ ] yield (Shift: bigger steps), Ctrl+Z undo (charge or move), Del clear charges / remove object, Esc deselect,
K inner colliders on / off, L library, F1 help and debug numbers.
