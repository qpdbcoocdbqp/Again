// The level's goal in the scene (installed by aim.js): painted floor rings for the radius goals around the start
// position each goal measures from (physics.js stats: the object's pose.pos), and a tag above each object with its id,
// coloured by role (target, or keep in place for mass_inside). Once the run has settled they turn pass / fail. Levels
// only: nothing in the sandbox. Visuals only.
import * as THREE from "three";

const RADIUS_OF = { mass_outside: "radius_m", mass_inside: "radius_m", objects_cleared: "radius_m", body_distance: "distance_m" };
const COLOR = { target: 0xb9935c, keep: 0x6f93a8, pass: 0x79a172, fail: 0xb1675a };
const ROLE_TEXT = { target: "target", keep: "keep in place" };
const TAG_LIFT = 0.12;  // m above the object's top

export function install(ctx) {
  const { G, view } = ctx;
  const canvas = view.renderer.domElement;
  const layer = Object.assign(document.createElement("div"), { id: "goal-tags" });
  document.getElementById("stage").append(layer);
  let rings = [], tags = [], key = "";

  function clear() {
    for (const r of rings) { view.scene.remove(r.mesh); r.mesh.geometry.dispose(); r.mesh.material.dispose(); r.el.remove(); }
    for (const t of tags) t.el.remove();
    rings = [];
    tags = [];
  }

  /** Objects goal `g` looks at: its `object`, else (body_distance) those with a matching rigid body, else all. */
  function objectsOf(g) {
    const ids = G.scene.objects.map((o) => o.id);
    if (g.object) return ids.includes(g.object) ? [g.object] : [];
    if (g.type === "body_distance") {
      const hit = new Set([...G.sim.bodies.values()].filter((w) => w.path?.includes(g.match)).map((w) => w.objectId));
      if (hit.size) return ids.filter((id) => hit.has(id));
    }
    return ids;
  }

  function boxOf(id) {
    const b = new THREE.Box3();
    for (const w of G.sim.bodies.values()) if (w.objectId === id) { const grp = view.groups.get(w); if (grp) b.expandByObject(grp); }
    return b;
  }

  const fmt = (m) => `${+m.toFixed(2)} m`;

  function build() {
    const roles = new Map();  // object id -> {role, goals: [index]}
    G.level.goals.forEach((g, i) => {
      const role = g.type === "mass_inside" ? "keep" : "target", ids = objectsOf(g);
      for (const id of ids) {
        const r = roles.get(id) ?? { role, goals: [] };
        if (role === "target") r.role = "target";
        r.goals.push(i);
        roles.set(id, r);
      }
      const field = RADIUS_OF[g.type];
      if (!field || !(g[field] > 0)) return;
      const R = g[field], w = Math.min(0.012 + 0.008 * R, 0.04);
      for (const id of ids) {
        const o = G.sim.objects.get(id)?.origin;
        if (!o) continue;
        const mesh = new THREE.Mesh(new THREE.RingGeometry(R - w / 2, R + w / 2, 160).rotateX(-Math.PI / 2),
          new THREE.MeshStandardMaterial({ color: COLOR[role], roughness: 0.85, metalness: 0, transparent: true, opacity: 0.85,
            depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
        mesh.position.set(o[0], 0.002, o[2]);
        mesh.receiveShadow = true;
        mesh.raycast = () => {};
        view.scene.add(mesh);
        const el = Object.assign(document.createElement("div"), { className: `gr ${role}`, textContent: fmt(R) });
        layer.append(el);
        rings.push({ mesh, el, object: id, goal: i, radius: R, role, centre: new THREE.Vector3(o[0], 0.002, o[2]), state: "pending" });
      }
    });
    for (const o of G.scene.objects) {
      const r = roles.get(o.id), b = boxOf(o.id);
      if (b.isEmpty()) continue;
      const role = r?.role ?? "other", el = document.createElement("div");
      el.className = `gt ${role}`;
      el.innerHTML = `<b></b>${r ? `<span>${ROLE_TEXT[role]}</span>` : ""}`;
      el.querySelector("b").textContent = o.id;
      layer.append(el);
      const c = b.getCenter(new THREE.Vector3());
      tags.push({ el, object: o.id, role, goals: r?.goals ?? [], at: new THREE.Vector3(c.x, b.max.y + TAG_LIFT, c.z), state: "pending" });
    }
  }

  /** pass / fail from the level's goal results once the run has settled (objects_cleared: per object), else pending. */
  function applyState() {
    const res = G.mode === "done" && G.level && G.results ? ctx.evaluate(G.level, G.results) : null;
    const okFor = (i, id) => {
      const g = G.level.goals[i];
      if (g.type === "objects_cleared") return (G.results.objects[id]?.massOutside(g.radius_m) ?? 0) >= g.fraction;
      return res[i].ok;
    };
    for (const r of rings) {
      r.state = res ? (okFor(r.goal, r.object) ? "pass" : "fail") : "pending";
      r.mesh.material.color.set(COLOR[r.state === "pending" ? r.role : r.state]);
      r.el.className = `gr ${r.state === "pending" ? r.role : r.state}`;
    }
    for (const t of tags) {
      t.state = res && t.goals.length ? (t.goals.every((i) => okFor(i, t.object)) ? "pass" : "fail") : "pending";
      t.el.className = `gt ${t.state === "pending" ? t.role : t.state}`;
      const span = t.el.querySelector("span");
      if (span) span.textContent = t.state === "pending" ? ROLE_TEXT[t.role] : t.state === "pass" ? "✓" : "✗";
    }
  }

  function refresh() {
    if (G.mode === "loading") return;
    const k = G.level && G.scene && G.sim ? JSON.stringify([G.level.id, G.scene.objects.map((o) => [o.id, o.pose.pos])]) : "";
    if (k !== key && (G.mode === "aim" || !k)) {  // drawn from the settled scene, before anything has moved
      key = k;
      clear();
      if (k) build();
    }
    applyState();
  }
  ctx.on("mode", refresh);

  // ------------------------------------------------------------ tags follow the camera (HTML over the canvas)
  const v = new THREE.Vector3(), toCam = new THREE.Vector3(), side = new THREE.Vector3();
  function place(el, p) {
    v.copy(p).project(view.camera);
    const show = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
    const t = show ? `translate(${Math.round(((v.x + 1) / 2) * canvas.clientWidth)}px, ${Math.round(((1 - v.y) / 2) * canvas.clientHeight)}px) translate(-50%, -100%)` : "";
    if (el.dataset.t !== t) {  // no style writes while the camera rests
      el.dataset.t = t;
      el.style.display = show ? "" : "none";
      if (show) el.style.transform = t;
    }
    return show;
  }
  /** The ring's length tag sits on the ring where it is in view: the side nearest the camera, else a side, else the far side. */
  function ringPoint(r) {
    toCam.copy(view.camera.position).sub(r.centre).setY(0);
    if (toCam.lengthSq() < 1e-8) toCam.set(0, 0, 1);
    toCam.normalize();
    side.set(toCam.z, 0, -toCam.x);
    for (const d of [toCam, side, side.clone().negate(), toCam.clone().negate()]) {
      const p = r.centre.clone().addScaledVector(d, r.radius);
      v.copy(p).project(view.camera);
      if (v.z < 1 && Math.abs(v.x) < 0.9 && Math.abs(v.y) < 0.9) return p;
    }
    return null;
  }
  (function frame() {
    requestAnimationFrame(frame);
    if (!tags.length && !rings.length) return;
    for (const t of tags) t.visible = place(t.el, t.at);
    for (const r of rings) {
      const p = ringPoint(r);
      r.visible = !!p && place(r.el, p);
      if (!p && r.el.dataset.t !== "") { r.el.dataset.t = ""; r.el.style.display = "none"; }
    }
  })();

  return {
    state: () => ({
      rings: rings.map((r) => ({ object: r.object, goal: r.goal, radius: r.radius, role: r.role, state: r.state,
        centre: [r.centre.x, r.centre.z], color: r.mesh.material.color.getHex() })),
      labels: tags.map((t) => ({ object: t.object, role: t.role, state: t.state, text: t.el.textContent, visible: !!t.visible,
        className: t.el.className, at: t.at.toArray() })),
    }),
  };
}
