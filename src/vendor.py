"""Third-party browser files, downloaded once into data/_vendor/ and checked against a pinned SHA-256."""
import hashlib
import urllib.request
from pathlib import Path

from src.simready import CACHE_DIR

VENDOR_DIR = CACHE_DIR / "_vendor"

_THREE = "https://cdn.jsdelivr.net/npm/three@0.187.0"
_RAPIER = "https://cdn.jsdelivr.net/npm/@dimforge/rapier3d-deterministic-compat@0.21.0/dist"

# served path under data/_vendor/ -> (versioned URL, SHA-256). Versioned URLs never change content.
GAME_FILES = {
    "three/three.module.js": (f"{_THREE}/build/three.module.js",
                              "104f56145899722094556490d787aae0617cc2fc3382f31df02d724ea1aee341"),
    "three/three.core.js": (f"{_THREE}/build/three.core.js",
                            "613e370f76638fdef83926642bf256dc9615684922de1ce1f63a8583e5d78578"),
    "three/addons/loaders/GLTFLoader.js": (f"{_THREE}/examples/jsm/loaders/GLTFLoader.js",
                                           "532ac726e120039acbcd6cf54328c57acbf7b438176afaa6951257126d11bff1"),
    "three/addons/utils/BufferGeometryUtils.js": (f"{_THREE}/examples/jsm/utils/BufferGeometryUtils.js",
                                                  "7bda2a8ba836b2bcf67cb938d4b9e1bb5d1b1bc616817103ed858c0b58296ce7"),
    "three/addons/utils/SkeletonUtils.js": (f"{_THREE}/examples/jsm/utils/SkeletonUtils.js",
                                            "b1632a703206c3d830de9fcbe515696770d04b71a15ee6b50afa6d2c3298c86f"),
    "three/addons/controls/OrbitControls.js": (f"{_THREE}/examples/jsm/controls/OrbitControls.js",
                                               "e7fca2fe9e7670a828af9b28084669a5909445b7f36f1f26cee9bf8f2961c32c"),
    "three/addons/environments/RoomEnvironment.js": (f"{_THREE}/examples/jsm/environments/RoomEnvironment.js",
                                                     "55f466192cc84298755a424c5e040345006b2ee1455589b3b54126c2ea4123f4"),
    # deterministic build: same inputs give the same simulation on every platform (needed for "Again")
    "rapier/rapier.mjs": (f"{_RAPIER}/rapier.mjs",
                          "9f0c4ea949c1d632228f7b2557b4fdbe20b1981d131dffb55c0b19f89f6769b6"),
}


def fetch(url: str, sha256: str, path: Path, timeout: float = 60) -> Path:
    """Download `url` to `path` unless it is already there; refuse content whose SHA-256 differs."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"{url} does not match the expected SHA-256; refusing to use it")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def ensure_game_files() -> None:
    for rel, (url, sha) in GAME_FILES.items():
        fetch(url, sha, VENDOR_DIR / rel)
