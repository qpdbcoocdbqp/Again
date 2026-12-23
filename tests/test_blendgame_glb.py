"""Checks for app/boom/blendgame/glb.py (the stdlib+numpy GLB reader used inside Blender).
Asset checks need data/monitor_c01 and data/misc_pole_bamboo_a01 prepared (skipped with a message otherwise).
Run: python -m tests.test_blendgame_glb  (also pytest-compatible)."""
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

from app.boom.blendgame.glb import read_chunks

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ("monitor_c01", "misc_pole_bamboo_a01")


def _glb(gltf: dict, binary: bytes | None, magic: bytes = b"glTF") -> bytes:
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    chunks = struct.pack("<2I", len(js), 0x4E4F534A) + js
    if binary is not None:
        binary += b"\0" * (-len(binary) % 4)
        chunks += struct.pack("<2I", len(binary), 0x004E4942) + binary
    return magic + struct.pack("<2I", 2, 12 + len(chunks)) + chunks


def _read(data: bytes):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.glb"
        path.write_bytes(data)
        return read_chunks(path)


def _raises(data: bytes, text: str):
    try:
        _read(data)
    except ValueError as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"expected ValueError containing {text!r}")


# Synthetic scene: node "a" = interleaved pos+normal (stride 24) with uint16 indices + a second primitive
# with uint8 indices and an accessor byteOffset; "b" = non-indexed, no normals; "c" = uint32 indices; "root" has no mesh.
QUAD = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
QUAD_N = np.tile(np.array([0, 0, 1], np.float32), (4, 1))
TRI = np.array([[0, 0, 1], [2, 0, 1], [0, 2, 1]], np.float32)
TRI_N = np.tile(np.array([0, 1, 0], np.float32), (3, 1))


def _synthetic(mode: int = 4, sparse: bool = False) -> tuple[dict, bytes]:
    inter = np.hstack([QUAD, QUAD_N]).tobytes()  # 96 bytes, 24 per vertex
    idx16 = np.array([0, 1, 2, 0, 2, 3], np.uint16).tobytes() + b"\0" * 4  # 16 bytes
    sep = b"\xff" * 12 + TRI.tobytes() + TRI_N.tobytes()  # 12 junk bytes skipped by accessor byteOffset
    idx8 = np.array([0, 1, 2], np.uint8).tobytes() + b"\0"
    idx32 = np.array([2, 1, 0], np.uint32).tobytes()
    parts = [inter, idx16, sep, idx8, idx32]
    offsets = np.cumsum([0] + [len(p) for p in parts]).tolist()
    views = [{"buffer": 0, "byteOffset": offsets[i], "byteLength": len(p)} for i, p in enumerate(parts)]
    views[0]["byteStride"] = 24
    f3 = {"componentType": 5126, "type": "VEC3"}
    accessors = [
        {"bufferView": 0, "count": 4, **f3},
        {"bufferView": 0, "byteOffset": 12, "count": 4, **f3},
        {"bufferView": 1, "count": 6, "componentType": 5123, "type": "SCALAR"},
        {"bufferView": 2, "byteOffset": 12, "count": 3, **f3},
        {"bufferView": 2, "byteOffset": 48, "count": 3, **f3},
        {"bufferView": 3, "count": 3, "componentType": 5121, "type": "SCALAR"},
        {"bufferView": 4, "count": 3, "componentType": 5125, "type": "SCALAR"},
    ]
    if sparse:
        accessors[3]["sparse"] = {"count": 1}
    meshes = [
        {"primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "mode": mode},
            {"attributes": {"POSITION": 3, "NORMAL": 4}, "indices": 5},
        ]},
        {"primitives": [{"attributes": {"POSITION": 3}}]},
        {"primitives": [{"attributes": {"POSITION": 3}, "indices": 6}]},
    ]
    nodes = [
        {"name": "root", "children": [1, 2, 3]},
        {"name": "a", "mesh": 0, "translation": [5, 5, 5]},  # transforms are ignored
        {"name": "b", "mesh": 1},
        {"name": "c", "mesh": 2},
    ]
    gltf = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": offsets[-1]}], "bufferViews": views,
            "accessors": accessors, "meshes": meshes, "nodes": nodes, "scenes": [{"nodes": [0]}], "scene": 0}
    return gltf, b"".join(parts)


def test_synthetic_glb():
    m = _read(_glb(*_synthetic()))
    assert list(m) == ["a", "b", "c"]
    a, b, c = m["a"], m["b"], m["c"]
    assert a.positions.dtype == np.float32 and a.triangles.dtype == np.uint32 and a.normals.dtype == np.float32
    assert np.array_equal(a.positions, np.vstack([QUAD, TRI]))
    assert np.array_equal(a.normals, np.vstack([QUAD_N, TRI_N]))
    assert a.triangles.tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]
    assert np.array_equal(b.positions, TRI) and b.normals is None and b.triangles.tolist() == [[0, 1, 2]]
    assert np.array_equal(c.positions, TRI) and c.triangles.tolist() == [[2, 1, 0]]
    assert c.triangles.shape == (1, 3) and c.positions.shape == (3, 3)


def test_errors():
    gltf, binary = _synthetic()
    _raises(_glb(gltf, binary, magic=b"glTX"), "bad magic")
    _raises(_glb(gltf, None), "no BIN chunk")
    _raises(_glb(*_synthetic(mode=1)), "mode 1")
    _raises(_glb(*_synthetic(sparse=True)), "sparse")


def test_real_pieces_match_physics_and_trimesh():
    import trimesh

    for asset in ASSETS:
        boom = ROOT / "data" / asset / "boom"
        glb, js = boom / "pieces.glb", boom / "physics.json"
        if not (glb.exists() and js.exists()):
            print(f"skip {asset}: {glb} or physics.json missing")
            continue
        phys = json.loads(js.read_text(encoding="utf-8"))
        chunks = read_chunks(glb)
        assert list(chunks) == [c["node"] for c in phys["chunks"]], asset
        for c in phys["chunks"]:
            assert len(chunks[c["node"]].triangles) == c["tris"], (asset, c["node"])
        scene = trimesh.load(glb, process=False)
        for name in scene.graph.nodes_geometry:  # node name -> geometry name, which may differ
            ref = scene.geometry[scene.graph[name][1]]
            mine = chunks[name]
            assert np.allclose(mine.positions, ref.vertices, atol=1e-7), (asset, name)
            assert np.array_equal(mine.triangles, ref.faces), (asset, name)
            assert mine.normals is not None and mine.normals.shape == mine.positions.shape
        assert sorted(scene.graph.nodes_geometry) == sorted(chunks), asset
        allp = np.vstack([m.positions for m in chunks.values()])
        assert np.allclose([allp.min(0), allp.max(0)], phys["bbox"], atol=1e-5), asset


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"{len(tests)} passed")
