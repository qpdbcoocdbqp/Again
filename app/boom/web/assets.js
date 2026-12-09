// Asset data from the server: physics.json + pieces.glb (one node per chunk), loaded once per asset.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MIN_COLLIDER_THICKNESS, coveredHulls, flatNormal, hullPoints, measure, simplifyHull } from "./fracture.js";

const cache = new Map();

async function fetchOk(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
  return r;
}

/** {name, physics, chunks: Map node -> chunk, points(node), hull(node), covered(node), materials[part index]} */
export function loadAsset(name) {
  if (!cache.has(name)) cache.set(name, load(name).catch((e) => { cache.delete(name); throw e; }));
  return cache.get(name);
}

async function load(name) {
  const base = `/asset/${encodeURIComponent(name)}`;
  const physics = await (await fetchOk(`${base}/physics.json`)).json();
  const gltf = await new GLTFLoader().loadAsync(`${base}/pieces.glb`);
  const meshes = new Map();
  gltf.scene.traverse((o) => { if (o.isMesh) meshes.set(o.name, o); });

  const materials = physics.parts.map(makeMaterial);
  const chunks = new Map();
  for (const rec of physics.chunks) {
    const mesh = meshes.get(rec.node);
    if (!mesh) throw new Error(`${name}: chunk ${rec.node} is missing from pieces.glb`);
    const g = mesh.geometry;
    if (!g.attributes.normal) g.computeVertexNormals();
    const geom = { pos: g.attributes.position.array, nrm: g.attributes.normal.array, idx: g.index ? g.index.array : null };
    chunks.set(rec.node, {
      rec, geom, geometry: g, m: measure(geom), part: physics.parts[rec.part], material: materials[rec.part],
      bodyPath: physics.bodies[rec.body].path,
    });
  }
  // computed on first use and shared by every instance of the asset
  const points = new Map(), colliders = new Map(), covered = new Map();
  const collider = (node) => {
    if (!colliders.has(node)) colliders.set(node, simplifyHull(A.points(node), chunks.get(node).m.radius, flatNormal(chunks.get(node).m)));
    return colliders.get(node);
  };
  const A = {
    name, physics, chunks,
    points(node) {  // the chunk's hull points (see hullPoints)
      if (!points.has(node)) {
        const c = chunks.get(node);
        points.set(node, hullPoints(c.geom, c.m, Math.max(c.part.shell_m, MIN_COLLIDER_THICKNESS)));
      }
      return points.get(node);
    },
    collider,  // the simplified hull (see simplifyHull)
    hull: (node) => collider(node).points,  // its vertices: the collider's points
    covered(node) {  // collider inside the other colliders of its body (see coveredHulls)
      if (!covered.has(node)) {
        const nodes = physics.bodies[chunks.get(node).rec.body].chunks, flags = coveredHulls(nodes.map(collider));
        nodes.forEach((n, i) => covered.set(n, flags[i]));
      }
      return covered.get(node);
    },
    materials,
  };
  return A;
}

/** Realistic look from the guessed PBR values (the asset's textures are not downloaded). */
function makeMaterial(part) {
  const color = new THREE.Color().setRGB(...part.color, THREE.SRGBColorSpace);
  if (part.kind === "glass") {
    return new THREE.MeshPhysicalMaterial({
      color: 0x050607, roughness: 0.04, metalness: 0, clearcoat: 1, clearcoatRoughness: 0.02, side: THREE.DoubleSide,
    });
  }
  return new THREE.MeshStandardMaterial({ color, roughness: part.roughness, metalness: part.metallic, side: THREE.DoubleSide });
}
