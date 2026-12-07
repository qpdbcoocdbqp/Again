// three.js view: realistic lighting, one Group per rigid body, picking and charge markers.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const SKY = 0xbfc3c9;
const SUN_DIR = new THREE.Vector3(4, 8, 3).normalize();

/** Concrete floor in 1 m tiles (the joints help judge how far debris flew). Each texture repeat is 4 x 4 tiles. */
function floorTexture(renderer) {
  const N = 512, TILE = N / 4, c = document.createElement("canvas");
  c.width = c.height = N;
  const g = c.getContext("2d");
  let s = 12345;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      const v = 150 + Math.floor(rnd() * 14);
      g.fillStyle = `rgb(${v},${v - 2},${v - 6})`;
      g.fillRect(i * TILE, j * TILE, TILE, TILE);
    }
  }
  for (let k = 0; k < 6000; k++) {  // speckle
    const v = 120 + Math.floor(rnd() * 70);
    g.fillStyle = `rgba(${v},${v},${v - 4},0.25)`;
    g.fillRect(rnd() * N, rnd() * N, 2, 2);
  }
  g.strokeStyle = "rgba(70,68,64,0.55)";
  g.lineWidth = 2;
  for (let i = 0; i <= 4; i++) {
    g.beginPath(); g.moveTo(i * TILE, 0); g.lineTo(i * TILE, N); g.stroke();
    g.beginPath(); g.moveTo(0, i * TILE); g.lineTo(N, i * TILE); g.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(100, 100);  // 400 m plane / 4 m per repeat
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return tex;
}

/** Painted plaster: faint mottling and a dark skirting board at the bottom (one texture across each wall). */
function wallTexture(renderer) {
  const N = 256, c = document.createElement("canvas");
  c.width = c.height = N;
  const g = c.getContext("2d");
  g.fillStyle = "rgb(214,210,202)";
  g.fillRect(0, 0, N, N);
  let s = 777;
  const rnd = () => ((s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff);
  for (let k = 0; k < 3000; k++) {
    const v = 190 + Math.floor(rnd() * 40);
    g.fillStyle = `rgba(${v},${v - 3},${v - 8},0.18)`;
    g.fillRect(rnd() * N, rnd() * N, 3, 3);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return tex;
}

export class View {
  constructor(container) {
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true }));
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.0;
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    container.appendChild(r.domElement);

    const s = (this.scene = new THREE.Scene());
    s.background = new THREE.Color(SKY);
    s.fog = new THREE.Fog(SKY, 30, 90);
    const pmrem = new THREE.PMREMGenerator(r);
    s.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    s.environmentIntensity = 0.7;

    const sun = (this.sun = new THREE.DirectionalLight(0xfff4e6, 2.4));
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.02;
    sun.shadow.radius = 3;
    s.add(sun, sun.target);

    const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ map: floorTexture(r), roughness: 0.9, metalness: 0 }));
    ground.receiveShadow = true;
    s.add(ground);

    this.wallTex = wallTexture(r);
    this.room = null;  // Group of the walls and ceiling

    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 300);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI / 2 - 0.02;

    this.root = new THREE.Group();
    s.add(this.root);
    this.groups = new Map();   // body wrapper -> Group
    this.meshes = new Map();   // piece -> Mesh
    // One flash light, always in the scene (dark between blasts, never hidden: an invisible light is left out). The
    // number of lights is compiled into every shader, so adding a light per blast made three.js recompile all
    // materials on the first blast with each charge count (~0.3 s freeze).
    this.flashLight = new THREE.PointLight(0xffc27a, 0, 30, 2);
    s.add(this.flashLight);
    this.flashT = Infinity;
    this.flashPower = 0;
    new ResizeObserver(() => this.resize(container)).observe(container);
    this.resize(container);
  }

  resize(el) {
    const w = el.clientWidth || 1, h = el.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /** Walls and ceiling of the scene's room ({size_m: [x, z], height_m}, centred on the origin). They are drawn from the
   *  inside only (back faces), so a camera outside the room looks straight through the near walls into it, and they
   *  cast no shadow, so the sun still lights the room. */
  setRoom(room) {
    const key = JSON.stringify(room);
    if (this.room?.userData.key === key) return;
    if (this.room) {
      this.scene.remove(this.room);
      this.room.traverse((o) => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } });
    }
    const [sx, sz] = room.size_m, H = room.height_m, g = (this.room = new THREE.Group());
    g.userData.key = key;
    const plaster = (w, h) => {
      const map = this.wallTex.clone();
      map.repeat.set(w / 2, h / 2);
      map.needsUpdate = true;
      return new THREE.MeshStandardMaterial({ map, roughness: 0.95, metalness: 0, side: THREE.BackSide });
    };
    const wall = (w, h, pos, rotY) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), plaster(w, h));
      m.position.set(...pos);
      m.rotation.y = rotY;
      m.receiveShadow = true;
      g.add(m);
      const skirt = new THREE.Mesh(new THREE.PlaneGeometry(w, 0.1), new THREE.MeshStandardMaterial({ color: 0x5b5650, roughness: 0.7, side: THREE.BackSide }));
      skirt.position.set(pos[0], 0.05, pos[2]);
      skirt.rotation.y = rotY;
      skirt.translateZ(-0.002);  // just in front of the wall, on the room side (the back side faces the room)
      g.add(skirt);
    };
    // PlaneGeometry faces +z; BackSide shows its back, so each wall's +z points out of the room
    wall(sx, H, [0, H / 2, -sz / 2], Math.PI);
    wall(sx, H, [0, H / 2, sz / 2], 0);
    wall(sz, H, [-sx / 2, H / 2, 0], -Math.PI / 2);
    wall(sz, H, [sx / 2, H / 2, 0], Math.PI / 2);
    const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(sx, sz).rotateX(-Math.PI / 2), plaster(sx, sz));
    ceiling.position.y = H;  // faces up: from inside the room its back side shows
    ceiling.material.color.setScalar(1.08);
    g.add(ceiling);
    this.scene.add(g);
  }

  /** Point the camera at a box (world, [lo, hi]) and fit the sun's shadow to `extent` m around it. */
  frame(lo, hi) {
    const c = new THREE.Vector3().addVectors(lo, hi).multiplyScalar(0.5);
    const rad = Math.max(lo.distanceTo(hi) / 2, 0.2);
    this.controls.target.copy(c);
    this.camera.position.copy(c).add(new THREE.Vector3(1.6, 0.9, 2.2).normalize().multiplyScalar(rad * 3.2));
    this.camera.near = rad / 100;
    this.camera.updateProjectionMatrix();
    this.shadowAround(c, Math.max(rad * 2.5, 3));
  }

  shadowAround(c, extent) {
    const sun = this.sun, cam = sun.shadow.camera;
    sun.target.position.copy(c);
    sun.position.copy(c).addScaledVector(SUN_DIR, extent * 4);
    cam.left = cam.bottom = -extent;
    cam.right = cam.top = extent;
    cam.near = 0.1;
    cam.far = extent * 10;
    cam.updateProjectionMatrix();
  }

  /** Remove every body group (meshes of fractured pieces are disposed; chunk geometry is shared and kept). */
  clear() {
    for (const [piece, mesh] of this.meshes) {
      for (const m of [...mesh.children]) if (m.userData.marker) this.removeMarker(m);
      if (!piece.geometry) mesh.geometry.dispose();
    }
    this.flashT = Infinity;
    this.flashLight.intensity = 0;
    this.root.clear();
    this.groups.clear();
    this.meshes.clear();
  }

  meshFor(piece) {
    let m = this.meshes.get(piece);
    if (!m) {
      let g = piece.geometry;
      if (!g) {
        g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(piece.geom.pos, 3));
        g.setAttribute("normal", new THREE.BufferAttribute(piece.geom.nrm, 3));
      }
      m = new THREE.Mesh(g, piece.material);
      m.castShadow = m.receiveShadow = true;
      m.userData.piece = piece;
      this.meshes.set(piece, m);
    }
    return m;
  }

  /** Make the groups and meshes match the simulation's bodies and pieces. */
  sync(sim) {
    const live = new Set(sim.bodies.values());
    for (const [w, g] of this.groups) if (!live.has(w)) { this.root.remove(g); this.groups.delete(w); }
    for (const [piece, mesh] of this.meshes) {
      if (!piece.body) {  // fractured into new pieces (or removed)
        for (const m of [...mesh.children]) if (m.userData.marker) this.removeMarker(m);
        mesh.removeFromParent();
        if (!piece.geometry) mesh.geometry.dispose();
        this.meshes.delete(piece);
      }
    }
    for (const w of live) {
      let g = this.groups.get(w);
      if (!g) { g = new THREE.Group(); this.root.add(g); this.groups.set(w, g); }
      for (const pc of w.pieces) { const m = this.meshFor(pc); if (m.parent !== g) g.add(m); }
    }
    this.updateFromSim();
  }

  updateFromSim() {
    for (const [w, g] of this.groups) {
      const t = w.rb.translation(), q = w.rb.rotation();
      g.position.set(t.x, t.y, t.z);
      g.quaternion.set(q.x, q.y, q.z, q.w);
    }
  }

  /** Show recorded frame `f` (7 floats per body of `order`). */
  updateFromFrame(order, f) {
    order.forEach((w, i) => {
      const g = this.groups.get(w);
      if (!g) return;
      g.position.set(f[i * 7], f[i * 7 + 1], f[i * 7 + 2]);
      g.quaternion.set(f[i * 7 + 3], f[i * 7 + 4], f[i * 7 + 5], f[i * 7 + 6]);
    });
  }

  /** World bounding box of all bodies (for camera and shadows). */
  bounds() {
    const box = new THREE.Box3().setFromObject(this.root);
    return box.isEmpty() ? [new THREE.Vector3(-1, 0, -1), new THREE.Vector3(1, 1, 1)] : [box.min, box.max];
  }

  /** Ray through a screen point. */
  rayAt(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    return ray;
  }

  /** Piece under the pointer: {piece, point, normal, world} (point and normal in the piece's local frame = the asset
   *  frame), or a charge marker {marker}. Interior markers win over any shell in front of them. Null if nothing. */
  pick(clientX, clientY) {
    const ray = this.rayAt(clientX, clientY);
    const hits = ray.intersectObject(this.root, true);
    const inner = hits.find((h) => h.object.userData.inside);
    const hit = inner || hits[0];
    if (!hit) return null;
    if (hit.object.userData.marker) return { marker: hit.object };
    const mesh = hit.object, piece = mesh.userData.piece;
    if (!piece) return null;
    const point = mesh.worldToLocal(hit.point.clone());
    const normal = hit.face.normal.clone();
    // double-sided shells: use the side facing the camera
    const worldN = normal.clone().transformDirection(mesh.matrixWorld);
    if (worldN.dot(ray.ray.direction) > 0) normal.negate();
    return { piece, point: point.toArray(), normal: normal.toArray(), world: hit.point.toArray() };
  }

  /** Charge point inside the object: midpoint between the entry hit and the next surface farther along the ray (exit
   *  wall or inner part), or a small depth if there is none. Anchored on the entry piece; `normal` is the reversed ray
   *  direction (a shaped charge fires along the view ray). Same result shape as pick() plus `inside`. */
  pickInside(clientX, clientY) {
    const ray = this.rayAt(clientX, clientY);
    const hits = ray.intersectObject(this.root, true);
    const inner = hits.find((h) => h.object.userData.inside);
    if (inner) return { marker: inner.object };
    const shells = hits.filter((h) => h.object.userData.piece);
    if (!shells.length) return null;
    const first = shells[0], next = shells.find((h) => h.distance > first.distance + 0.002);
    let depth;
    if (next) depth = (next.distance - first.distance) / 2;
    else { const [lo, hi] = this.bounds(); depth = Math.min(0.05, lo.distanceTo(hi) / 4); }
    const world = ray.ray.at(first.distance + depth, new THREE.Vector3());
    const mesh = first.object, inv = mesh.matrixWorld.clone().invert();
    const normal = ray.ray.direction.clone().negate().transformDirection(inv);
    return { piece: mesh.userData.piece, point: mesh.worldToLocal(world.clone()).toArray(), normal: normal.toArray(),
      world: world.toArray(), inside: true };
  }

  /** Charge marker on a piece's mesh (moves with it, disappears when the piece breaks). Interior charges (`inside`)
   *  are translucent spheres drawn on top of the shell (X-ray) so they stay visible and clickable. */
  addMarker(piece, point, normal, type, inside = false) {
    const n = new THREE.Vector3(...normal).normalize();
    let m;
    if (inside) {
      const mat = new THREE.MeshBasicMaterial({ color: type === "shaped" ? 0xff3d00 : 0xff9100, transparent: true, opacity: 0.8,
        depthTest: false, depthWrite: false });
      m = new THREE.Mesh(new THREE.SphereGeometry(0.03, 20, 14), mat);
      m.renderOrder = 999;
      m.position.fromArray(point);
      m.userData.inside = true;
    } else {
      const geo = type === "shaped" ? new THREE.ConeGeometry(0.025, 0.05, 20) : new THREE.CylinderGeometry(0.022, 0.022, 0.04, 20);
      const mat = new THREE.MeshStandardMaterial({ color: 0xb3261e, roughness: 0.5, emissive: 0x400000 });
      m = new THREE.Mesh(geo, mat);
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, type === "shaped" ? -1 : 1, 0), n);  // cone points inwards
      m.position.fromArray(point).addScaledVector(n, 0.02);
      m.castShadow = true;
    }
    m.userData.marker = true;
    this.meshFor(piece).add(m);
    return m;
  }

  /** Emphasise one marker (or none): used when hovering its entry in the charge list. */
  highlightMarker(m) {
    if (this.hot && this.hot !== m) this.hot.scale.setScalar(1);
    this.hot = m || null;
    if (m) m.scale.setScalar(1.6);
  }

  removeMarker(m) {
    if (this.hot === m) this.hot = null;
    m.removeFromParent();
    m.geometry.dispose();
    m.material.dispose();
  }

  /** Short bright flash for the blasts at world points `ps`: at their centre, as bright as one flash per blast. */
  flash(ps) {
    if (!ps.length) return;
    const c = ps.reduce((a, p) => a.add(new THREE.Vector3(...p)), new THREE.Vector3()).divideScalar(ps.length);
    this.flashLight.position.copy(c);
    this.flashPower = 400 * ps.length;
    this.flashT = 0;
  }

  render(dt) {
    if (this.flashT < 0.5) {
      this.flashT += dt;
      this.flashLight.intensity = this.flashT < 0.5 ? this.flashPower * Math.exp(-this.flashT / 0.06) : 0;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
