// Charge management (feedback 1, 2): Undo / chip list / right-click removal, and Surface / Inside placement.
import * as THREE from "three";

export function install(ctx) {
  const { G, view, ui } = ctx;
  const slot = document.getElementById("slot-charges");
  slot.innerHTML = `<div class="ch-row">
    <span class="ch-seg" role="group" aria-label="Placement">
      <button type="button" data-place="surface" title="Place on the surface">Surface</button><button type="button" data-place="inside" title="Place inside the object (I)">Inside <kbd>I</kbd></button>
    </span>
    <button type="button" class="ch-undo" title="Remove the last charge (Ctrl+Z)">Undo</button>
  </div><div class="ch-list"></div>`;
  const list = slot.querySelector(".ch-list"), undoBtn = slot.querySelector(".ch-undo");
  const segBtns = [...slot.querySelectorAll("[data-place]")];
  let placement = "surface";

  function setPlacement(p) {
    placement = p;
    for (const b of segBtns) b.classList.toggle("on", b.dataset.place === p);
    ghostAt(null);
  }
  for (const b of segBtns) b.onclick = () => setPlacement(b.dataset.place);

  // ------------------------------------------------------------ charge list
  function render() {
    const aim = G.mode === "aim", cs = G.scene?.charges || [];
    view.highlightMarker(null);
    list.innerHTML = cs.map((c, i) => `<span class="chip${c.inside ? " in" : ""}" data-i="${i}" title="Charge ${i + 1} on ${c.object}/${c.chunk}">` +
      `<b>${i + 1}</b> ${c.type} ${c.yield.toFixed(2)}${c.inside ? ' <i>inside</i>' : ""}` +
      `<button type="button" class="x" aria-label="Remove charge ${i + 1}"${aim ? "" : " disabled"}>×</button></span>`).join("");
    list.classList.toggle("empty", !cs.length);
    undoBtn.disabled = !aim || !cs.length;
  }
  list.onclick = (e) => {
    const x = e.target.closest(".x");
    if (x) ctx.removeChargeAt(Number(x.closest(".chip").dataset.i));
  };
  list.onmouseover = (e) => {
    const chip = e.target.closest(".chip");
    view.highlightMarker(chip ? G.markers[Number(chip.dataset.i)] : null);
  };
  list.onmouseleave = () => view.highlightMarker(null);

  function undo() {
    const n = G.scene?.charges.length;
    return n ? ctx.removeChargeAt(n - 1) : false;
  }
  undoBtn.onclick = undo;
  ctx.on("charges", render);
  ctx.on("mode", render);

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
    setTimeout(() => { if (G.tool !== "charge") ghostAt(null); });  // after move.js handled the key: M hides the ghost
    if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.code === "KeyZ") {
      e.preventDefault();
      if (G.mode === "aim" && G.tool === "charge") undo();
    } else if (e.code === "KeyI" && !e.ctrlKey && !e.metaKey && !e.altKey) {
      setPlacement(placement === "inside" ? "surface" : "inside");
    }
  });

  // ------------------------------------------------------------ placement
  const current = (hit) => ({ object: hit.piece.objectId, chunk: hit.piece.chunk, point: hit.point, normal: hit.normal,
    type: ui.ctype.value, yield: Number(ui.yield.value), ...(hit.inside ? { inside: true } : {}) });

  /** Left click at the screen point; `inside` overrides the placement switch (tests). True if it did something. */
  function clickAt(x, y, inside = placement === "inside") {
    if (G.mode !== "aim" || G.tool !== "charge") return false;
    const hit = inside ? view.pickInside(x, y) : view.pick(x, y);
    if (!hit) return false;
    if (hit.marker) return ctx.removeChargeAt(G.markers.indexOf(hit.marker));
    ctx.message(G.level ? `${G.level.title}: ${G.level.text}` : "");
    return ctx.placeCharge(current(hit));
  }
  // Surface clicks are left to game.js (same code path); Inside clicks are handled here.
  ctx.onCanvasClick((e) => placement === "inside" && G.tool === "charge" && (clickAt(e.clientX, e.clientY, true), true));

  // Right click without dragging (right-drag pans the camera) removes the marker under the pointer.
  const canvas = view.renderer.domElement;
  let down = null;
  canvas.addEventListener("pointerdown", (e) => { down = e.button === 2 ? [e.clientX, e.clientY] : null; });
  canvas.addEventListener("pointerup", (e) => {
    if (!down || e.button !== 2) return;
    const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5;
    down = null;
    if (moved || G.mode !== "aim" || G.tool !== "charge") return;
    const hit = view.pick(e.clientX, e.clientY);
    if (hit?.marker) ctx.removeChargeAt(G.markers.indexOf(hit.marker));
  });

  // ------------------------------------------------------------ hover ghost: where a click would put the charge
  const ghost = new THREE.Mesh(new THREE.SphereGeometry(0.025, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.5, depthTest: false, depthWrite: false }));
  ghost.renderOrder = 998;
  ghost.visible = false;
  view.scene.add(ghost);
  function ghostAt(p, inside) {
    ghost.visible = !!p;
    if (!p) return;
    ghost.position.fromArray(p);
    ghost.material.color.set(inside ? 0xffb74d : 0xffffff);
  }
  let busy = 0;
  canvas.addEventListener("pointermove", (e) => {
    const now = performance.now();
    if (e.buttons || G.mode !== "aim" || G.tool !== "charge" || now - busy < 80) { if (e.buttons || G.mode !== "aim" || G.tool !== "charge") ghostAt(null); return; }
    const hit = placement === "inside" ? view.pickInside(e.clientX, e.clientY) : view.pick(e.clientX, e.clientY);
    busy = performance.now();  // measured after the pick: a slow raycast on a huge mesh then throttles itself
    ghostAt(hit && !hit.marker ? hit.world : null, placement === "inside");
  });
  canvas.addEventListener("pointerleave", () => ghostAt(null));
  ctx.on("mode", () => ghostAt(null));

  // ------------------------------------------------------------ test hooks
  ctx.expose({
    undo,
    ghostVisible: () => ghost.visible,
    setPlacement,
    placeAt: (x, y, opts = {}) => clickAt(x, y, !!opts.inside),
    /** Client coordinates of the world point of a chunk-local point (default: the chunk's centroid). */
    screenOf(object, chunk, local) {
      const piece = G.sim.pieceById(`${object}/${chunk}`), mesh = view.meshFor(piece);
      mesh.updateWorldMatrix(true, false);
      const v = new THREE.Vector3(...(local || piece.m.centroid)).applyMatrix4(mesh.matrixWorld).project(view.camera);
      const r = view.renderer.domElement.getBoundingClientRect();
      return [r.left + ((v.x + 1) / 2) * r.width, r.top + ((1 - v.y) / 2) * r.height];
    },
    /** Client coordinates of marker i. */
    markerScreen(i) {
      const v = G.markers[i].getWorldPosition(new THREE.Vector3()).project(view.camera), r = view.renderer.domElement.getBoundingClientRect();
      return [r.left + ((v.x + 1) / 2) * r.width, r.top + ((1 - v.y) / 2) * r.height];
    },
    markers: () => G.markers.map((m) => ({ inside: !!m.userData.inside, depthTest: m.material.depthTest, renderOrder: m.renderOrder,
      attached: !!m.parent, world: m.getWorldPosition(new THREE.Vector3()).toArray() })),
    /** Entry and next-surface hits along the ray through a screen point (world distances), for checking midpoints. */
    rayHits(x, y) {
      const ray = view.rayAt(x, y);
      return ray.intersectObject(view.root, true).filter((h) => h.object.userData.piece).map((h) => h.distance);
    },
    ray: (x, y) => { const r = view.rayAt(x, y).ray; return { o: r.origin.toArray(), d: r.direction.toArray() }; },
    sceneBox: () => view.bounds().map((v) => v.toArray()),
  });
  setPlacement("surface");
  render();
}
