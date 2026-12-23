"""Minimal GLB 2.0 reader for pieces.glb (stdlib + numpy only, so it runs in Blender's bundled Python).

read_chunks(path) -> {node name: Mesh} for every node with a mesh. All triangle primitives of the
node's mesh are concatenated (indices offset), and data stays mesh-local: node transforms are
ignored, like app/boom/web/assets.js and native/boom-core/src/asset.rs.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np

_MAGIC, _JSON, _BIN = 0x46546C67, 0x4E4F534A, 0x004E4942  # b"glTF", b"JSON", b"BIN\0" little-endian
_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {"SCALAR": 1, "VEC3": 3}


class Mesh(NamedTuple):
    positions: np.ndarray  # float32 (N, 3)
    normals: np.ndarray | None  # float32 (N, 3), or None when any primitive lacks NORMAL
    triangles: np.ndarray  # uint32 (M, 3)


def _parse(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 12:
        raise ValueError("not a GLB file: too short")
    magic, version, length = struct.unpack_from("<3I", data)
    if magic != _MAGIC:
        raise ValueError(f"not a GLB file: bad magic {magic:#010x}")
    if version != 2:
        raise ValueError(f"unsupported GLB version {version}")
    gltf, binary, off = None, None, 12
    while off + 8 <= min(length, len(data)):
        size, kind = struct.unpack_from("<2I", data, off)
        body = data[off + 8 : off + 8 + size]
        if kind == _JSON:
            gltf = json.loads(body)
        elif kind == _BIN and binary is None:
            binary = body
        off += 8 + size
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    if binary is None:
        raise ValueError("GLB has no BIN chunk")
    return gltf, binary


def _accessor(gltf: dict, binary: bytes, index: int, float_vec3: bool = False) -> np.ndarray:
    acc = gltf["accessors"][index]
    if float_vec3 and (acc.get("componentType"), acc.get("type")) != (5126, "VEC3"):
        raise ValueError(f"accessor {index}: expected float32 VEC3, got {acc.get('type')}/{acc.get('componentType')}")
    if "sparse" in acc:
        raise ValueError(f"accessor {index}: sparse accessors are not supported")
    if acc.get("componentType") not in _DTYPES or acc.get("type") not in _WIDTH:
        raise ValueError(f"accessor {index}: unsupported {acc.get('type')}/{acc.get('componentType')}")
    if "bufferView" not in acc:
        raise ValueError(f"accessor {index}: no bufferView")
    view = gltf["bufferViews"][acc["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError(f"accessor {index}: only the GLB BIN buffer is supported")
    dtype, width, count = np.dtype(_DTYPES[acc["componentType"]]).newbyteorder("<"), _WIDTH[acc["type"]], acc["count"]
    item = dtype.itemsize * width
    stride = view.get("byteStride") or item
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    end = start + stride * (count - 1) + item if count else start
    if end > len(binary):
        raise ValueError(f"accessor {index}: reads past the end of the BIN chunk")
    # Strided view over the (possibly interleaved) bytes, then copy into a packed array.
    raw = np.frombuffer(binary, np.uint8, end - start, start)
    rows = np.lib.stride_tricks.as_strided(raw, (count, item), (stride, 1)) if count else raw.reshape(0, item)
    return np.ascontiguousarray(rows).view(dtype).reshape(count, width)


def read_chunks(path: str | Path) -> dict[str, Mesh]:
    gltf, binary = _parse(Path(path).read_bytes())
    out = {}
    for i, node in enumerate(gltf.get("nodes", [])):
        if "mesh" not in node:
            continue
        pos, nrm, tri, base = [], [], [], 0
        for prim in gltf["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                raise ValueError(f"node {node.get('name', i)}: primitive mode {prim['mode']} is not triangles (4)")
            p = _accessor(gltf, binary, prim["attributes"]["POSITION"], True)
            n = prim["attributes"].get("NORMAL")
            idx = _accessor(gltf, binary, prim["indices"]).ravel() if "indices" in prim else np.arange(len(p))
            if len(idx) % 3:
                raise ValueError(f"node {node.get('name', i)}: index count {len(idx)} is not a multiple of 3")
            pos.append(p)
            nrm.append(None if n is None else _accessor(gltf, binary, n, True))
            tri.append(idx.astype(np.uint32).reshape(-1, 3) + base)
            base += len(p)
        normals = None if not nrm or any(n is None for n in nrm) else np.concatenate(nrm)
        empty = np.zeros((0, 3), np.float32)
        out[node.get("name", f"node{i}")] = Mesh(
            np.concatenate(pos) if pos else empty, normals, np.concatenate(tri) if tri else empty.astype(np.uint32)
        )
    return out
