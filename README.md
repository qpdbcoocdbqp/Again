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

## Explosion game "Again" (native, Rust)

```bash
cd native
cargo run --release -p boom-app                  # the empty room; add objects from the Library (L)
cargo run --release -p boom-app -- scene.json    # or open a saved scene
```

Bevy + Rapier. Place charges on the objects, detonate (Space) and watch the debris fly with each asset's own physics
materials; **Again** replays the identical explosion, **New seed** breaks it differently. After a run the top bar shows
the result: score, pieces, spread, farthest piece and peak kinetic energy (also per object). The window opens behind the
other windows: click its taskbar button to bring it forward.

- Charge tool `C`: click an object to place a charge (a click just beside a thin object still lands on it); the
  outline and the faint sphere / cone show the object and the charge's reach at the current yield. `I` surface /
  inside, `T` blast / shaped, `[ ]` yield (Shift: bigger steps), `Ctrl+Z` undo, `Del` clear. Click a charge to remove it.
- Move tool `M`: drag to slide, `Shift`+drag to turn / tip; Flip, Turn, Reset pose, Floor / Ceiling / Wall, Remove.
- `Space` detonate / replay, `R` again, `N` new seed, `Backspace` reset, `S` playback speed (0.25x to 2x).
- Weather: `W` sky (clear, rain, snow, storm, hail, fog, sandstorm, heat haze), `G` wind strength, `H` turn the wind.
  The wind drags the debris in the physics; the rest is drawn only.
- `L` library: search the catalog, download an asset (its game data is built by `python -m app.boom.library_cli`, with
  `$BOOM_PYTHON` or `~/.venv`); drop a `.glb` on the window (or Library > Import glb...) to import any model.
- `K` inner colliders, `O` mute, `-` / `=` volume, `F1` help and debug numbers.

Game data per asset: `data/<asset>/boom/{physics.json, pieces.glb}`, built from the SimReady USD by
`python -m app.boom.prepare <asset>` or from any glb by `native/target/release/boom-sim import <file.glb> --name NAME`.
Tests: `cargo test --release` in `native/`.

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
