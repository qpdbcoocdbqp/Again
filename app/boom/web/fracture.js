// Shell fracture and collider points. Pure functions on plain arrays (no three.js, no Rapier).
//
// A geometry is {pos: Float32Array (xyz per vertex), nrm: Float32Array, idx: Uint16/32Array or null (non-indexed)}.
// SimReady meshes are open shells, so pieces are surface patches: the surface is cut by a 3D Voronoi diagram whose
// seeds crowd around the blast point (small shards near it, large pieces far away). Cuts are exact (triangles that
// straddle cells are clipped), so a single huge triangle such as a TV screen still breaks into clean shards.

// Minimum collider thickness for thin shells: a 2-3 mm thick collider that gets pressed deeper than its own thickness
// into the ground (e.g. under a heavy panel) can be pushed through it; 8 mm keeps it on the right side.
export const MIN_COLLIDER_THICKNESS = 0.008;

export const triCount = (g) => (g.idx ? g.idx.length / 3 : g.pos.length / 9);
const vid = (g, t, k) => (g.idx ? g.idx[3 * t + k] : 3 * t + k);

function vert(g, i) {
  return [g.pos[3 * i], g.pos[3 * i + 1], g.pos[3 * i + 2], g.nrm[3 * i], g.nrm[3 * i + 1], g.nrm[3 * i + 2]];
}

/** Area, area-weighted centroid, bounding box, radius (half diagonal), mean normal and planarity
 *  (|sum of area-weighted normals| / area: 1 for a flat patch, ~0 for a closed surface). */
export function measure(g) {
  const nt = triCount(g);
  let area = 0, cx = 0, cy = 0, cz = 0, nx = 0, ny = 0, nz = 0;
  for (let t = 0; t < nt; t++) {
    const a = 3 * vid(g, t, 0), b = 3 * vid(g, t, 1), c = 3 * vid(g, t, 2), p = g.pos;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const qx = uy * vz - uz * vy, qy = uz * vx - ux * vz, qz = ux * vy - uy * vx;
    const A = Math.hypot(qx, qy, qz) / 2;
    area += A; nx += qx / 2; ny += qy / 2; nz += qz / 2;
    cx += A * (p[a] + p[b] + p[c]) / 3; cy += A * (p[a + 1] + p[b + 1] + p[c + 1]) / 3; cz += A * (p[a + 2] + p[b + 2] + p[c + 2]) / 3;
  }
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < g.pos.length; i += 3) {
    for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], g.pos[i + k]); hi[k] = Math.max(hi[k], g.pos[i + k]); }
  }
  const nl = Math.hypot(nx, ny, nz);
  const centroid = area > 0 ? [cx / area, cy / area, cz / area] : lo.map((v, k) => (v + hi[k]) / 2);
  return {
    area, centroid, lo, hi,
    radius: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2,
    normal: nl > 0 ? [nx / nl, ny / nl, nz / nl] : [0, 1, 0],
    planarity: area > 0 ? nl / area : 0,
  };
}

// 13 directions (26 with signs): the extreme vertices along them keep a piece's convex shape (a k-DOP).
const DIRS = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
  [1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]];
const SAMPLES = 40;

/** The mean normal of a mostly flat patch (measure()), or null. */
export const flatNormal = (m) => (m.planarity > 0.3 ? m.normal : null);

/** Points for a convex-hull collider (Float32Array xyz): extreme vertices along 26 directions plus evenly strided
 *  samples. A mostly flat patch is thickened by copying the points `thickness` behind its surface, so a thin panel
 *  or a screen shard still gets a solid collider. */
export function hullPoints(g, m, thickness) {
  const n = g.pos.length / 3, p = g.pos, pick = new Set();
  for (const [dx, dy, dz] of DIRS) {
    let lo = Infinity, hi = -Infinity, il = 0, ih = 0;
    for (let i = 0; i < n; i++) {
      const s = p[3 * i] * dx + p[3 * i + 1] * dy + p[3 * i + 2] * dz;
      if (s < lo) { lo = s; il = i; }
      if (s > hi) { hi = s; ih = i; }
    }
    pick.add(il); pick.add(ih);
  }
  const stride = Math.max(1, Math.floor(n / SAMPLES));
  for (let i = 0; i < n; i += stride) pick.add(i);
  const out = [];
  for (const i of pick) out.push(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
  if (flatNormal(m)) {
    const [ox, oy, oz] = m.normal.map((v) => -v * thickness);
    const k = out.length;
    for (let i = 0; i < k; i += 3) out.push(out[i] + ox, out[i + 1] + oy, out[i + 2] + oz);
  }
  return Float32Array.from(out);
}

// Collider simplification: the hull keeps only as many of its points as it takes for every left-out point to lie within
// HULL_TOL of it (small chunks: HULL_TOL_REL of their size, so they keep their shape). Invisible on screen, and about a
// third of the vertices: the narrow phase, the costly part of a step, does work per pair that grows with them.
const HULL_TOL = 0.001, HULL_TOL_REL = 0.1;  // m; share of the chunk's size

// Flat faces must be exactly flat. A panel's face sampled from the mesh is off by a fraction of a millimetre, so the
// hull gets a fan of almost coplanar slivers there; Rapier's polyhedron contact then picks one of them as the support
// face and a TV lying on another touches it in a single point that wanders between corners. The bracket on its back
// sank through the 13 mm front of the TV below and a stack never came to rest. Points within FLAT_TOL of a piece's
// extreme along one of its axes (or the normal of a flat patch) are moved onto that plane.
const FLAT_TOL = 0.0005, FLAT_TOL_REL = 0.05;  // m; share of the chunk's size

/** Copy of points `pts` (xyz) with those within `tol` of their extreme along a direction moved onto it: along the x,
 *  y and z axes (exactly), after `normal` (a unit vector, or null). Directions the points barely span are left out. */
export function flattenFaces(pts, tol, normal = null) {
  const q = Float32Array.from(pts), n = q.length / 3;
  const dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  if (normal && Math.max(...normal.map(Math.abs)) < 0.999) dirs.unshift(normal);  // first: the axes stay exact
  for (const d of dirs) {
    const s = (i) => q[3 * i] * d[0] + q[3 * i + 1] * d[1] + q[3 * i + 2] * d[2];
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) { lo = Math.min(lo, s(i)); hi = Math.max(hi, s(i)); }
    if (hi - lo <= 4 * tol) continue;  // a thin piece would collapse
    const axis = d.indexOf(1);
    for (let i = 0; i < n; i++) {
      const v = s(i), to = v - lo < tol ? lo : hi - v < tol ? hi : null;
      if (to === null) continue;
      if (axis >= 0 && d[(axis + 1) % 3] === 0 && d[(axis + 2) % 3] === 0) q[3 * i + axis] = to;
      else for (let k = 0; k < 3; k++) q[3 * i + k] += d[k] * (to - v);
    }
  }
  return q;
}

/** The collider of hull points `pts` (from hullPoints) of a piece of radius `radius` (`normal`: the mean normal of a
 *  flat patch, else null): {points: the simplified hull's vertices, tris: its faces (9 floats each), planes: their
 *  outward planes (nx, ny, nz, d with n . x <= d inside)}. Points that span (next to) no volume are returned as they
 *  are; tris and planes are null then (and if the faces do not close). */
export function simplifyHull(pts, radius, normal = null) {
  pts = flattenFaces(pts, Math.min(FLAT_TOL, FLAT_TOL_REL * 2 * radius), normal);
  const h = convexHull(pts, Math.min(HULL_TOL, HULL_TOL_REL * 2 * radius));
  if (!h) return { points: pts, tris: null, planes: null };
  const points = new Float32Array(h.verts.length * 3);
  h.verts.forEach((i, k) => points.set(pts.subarray(3 * i, 3 * i + 3), 3 * k));
  const edges = new Set(h.faces.flatMap((f) => [0, 1, 2].map((k) => `${f.v[k]},${f.v[(k + 1) % 3]}`)));
  const closed = edges.size === 3 * h.faces.length &&
    h.faces.every((f) => [0, 1, 2].every((k) => edges.has(`${f.v[(k + 1) % 3]},${f.v[k]}`)));
  if (!closed) return { points, tris: null, planes: null };  // rounding broke the faces: only the points are sure
  const tris = new Float32Array(h.faces.length * 9), planes = new Float64Array(h.faces.length * 4);
  h.faces.forEach((f, k) => {
    f.v.forEach((i, j) => tris.set(pts.subarray(3 * i, 3 * i + 3), 9 * k + 3 * j));
    planes.set([...f.n, f.d], 4 * k);
  });
  return { points, tris, planes };
}

// A chunk whose collider lies inside the colliders of the other chunks of its body (electronics behind a TV's back
// cover) can never be touched first. Such chunks keep their collider for the body's mass and inertia, but it is left
// out of contacts (no broad-phase pairs at all) while the body is whole. Checked on sample points of the hull's
// surface, at most COVER_STEP apart along each face, each of which must lie within COVER_TOL of a covering hull.
const COVER_TOL = 0.002, COVER_STEP = 0.01, COVER_MAX_SPLIT = 32;  // m, m, most samples per face edge

/** For the colliders of one rigid body (simplifyHull results), which are covered by the others: a boolean per
 *  collider. Without `active`, greedy from the smallest collider, and only colliders that end up in contacts count as
 *  cover (so two hulls can never cover each other). With `active` (a boolean per collider: in contacts now, after the
 *  body lost chunks), only the others are checked, largest first, against the active ones and the ones that turn out
 *  bare: a covered collider stays covered, an active one stays active. */
export function coveredHulls(cols, active = null) {
  const boxes = cols.map((c) => {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < c.points.length; i += 3) {
      for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], c.points[i + k]); hi[k] = Math.max(hi[k], c.points[i + k]); }
    }
    return { lo, hi, size: Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) };
  });
  const near = (i, j) => [0, 1, 2].every((k) => boxes[i].lo[k] <= boxes[j].hi[k] + COVER_TOL &&
    boxes[j].lo[k] <= boxes[i].hi[k] + COVER_TOL);
  const inside = (j, x, y, z) => {
    const b = boxes[j], pl = cols[j].planes;
    if (x < b.lo[0] - COVER_TOL || x > b.hi[0] + COVER_TOL || y < b.lo[1] - COVER_TOL || y > b.hi[1] + COVER_TOL ||
      z < b.lo[2] - COVER_TOL || z > b.hi[2] + COVER_TOL) return false;
    for (let f = 0; f < pl.length; f += 4) if (pl[f] * x + pl[f + 1] * y + pl[f + 2] * z - pl[f + 3] > COVER_TOL) return false;
    return true;
  };
  const isCovered = (i, cover) => {  // every sample point of hull i's surface inside one of the hulls `cover`
    cover = cover.filter((j) => j !== i && near(i, j));
    const t = cols[i].tris;
    if (!cover.length) return false;
    for (let f = 0; f < t.length; f += 9) {
      const d = (a, b) => Math.hypot(t[f + a] - t[f + b], t[f + a + 1] - t[f + b + 1], t[f + a + 2] - t[f + b + 2]);
      const n = Math.min(COVER_MAX_SPLIT, Math.max(1, Math.ceil(Math.max(d(3, 0), d(6, 0), d(6, 3)) / COVER_STEP)));
      for (let a = 0; a <= n; a++) {
        for (let b = 0; a + b <= n; b++) {
          const u = a / n, v = b / n, w = 1 - u - v;
          const x = w * t[f] + u * t[f + 3] + v * t[f + 6], y = w * t[f + 1] + u * t[f + 4] + v * t[f + 7];
          const z = w * t[f + 2] + u * t[f + 5] + v * t[f + 8];
          if (!cover.some((j) => inside(j, x, y, z))) return false;
        }
      }
    }
    return true;
  };
  const solid = cols.map((_, i) => i).filter((i) => cols[i].planes);  // a degenerate collider neither covers nor is covered
  const covered = cols.map(() => false);
  if (!active) {
    solid.sort((a, b) => boxes[a].size - boxes[b].size || a - b);
    for (const i of solid) covered[i] = isCovered(i, solid.filter((j) => !covered[j]));
    return covered;
  }
  const cover = solid.filter((i) => active[i]);
  for (const i of solid.filter((j) => !active[j]).sort((a, b) => boxes[b].size - boxes[a].size || a - b)) {
    if (isCovered(i, cover)) covered[i] = true;
    else cover.push(i);
  }
  return covered;
}

/** Convex hull of points `p` (xyz array), built greedily: always the point farthest outside the hull so far goes in
 *  next, until every point lies within `tol` of the hull. Returns {verts: indices of the hull's vertices (ascending),
 *  faces: [{v: [a, b, c] (counter-clockwise seen from outside), n: unit normal, d: offset (n . x = d on the plane)}]},
 *  or null when the points span no volume (or so little that rounding gets in the way). Deterministic (plain float
 *  math, fixed order). */
export function convexHull(p, tol) {
  const n = p.length / 3;
  if (n < 4) return null;
  const P = (i) => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
  // initial tetrahedron: the widest pair along an axis, the point farthest from their line, then from their plane
  let i0 = 0, i1 = 0, best = -1;
  for (let k = 0; k < 3; k++) {
    let lo = 0, hi = 0;
    for (let i = 1; i < n; i++) { if (p[3 * i + k] < p[3 * lo + k]) lo = i; if (p[3 * i + k] > p[3 * hi + k]) hi = i; }
    if (p[3 * hi + k] - p[3 * lo + k] > best) { best = p[3 * hi + k] - p[3 * lo + k]; i0 = lo; i1 = hi; }
  }
  const size = best, eps = 1e-6 * Math.max(size, 1);  // above the rounding of float32 coordinates
  if (size <= eps) return null;
  const a0 = P(i0), u = sub3(P(i1), a0);
  let i2 = -1; best = eps;
  for (let i = 0; i < n; i++) {
    const d = norm3(cross3(u, sub3(P(i), a0)));
    if (d > best) { best = d; i2 = i; }
  }
  if (i2 < 0 || best / norm3(u) <= eps) return null;
  const nrm0 = cross3(u, sub3(P(i2), a0));
  let i3 = -1; best = 0;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(dot3(nrm0, sub3(P(i), a0))) / norm3(nrm0);
    if (d > best) { best = d; i3 = i; }
  }
  if (i3 < 0 || best <= Math.max(eps, 1e-6 * size)) return null;
  const inner = [0, 1, 2].map((k) => (p[3 * i0 + k] + p[3 * i1 + k] + p[3 * i2 + k] + p[3 * i3 + k]) / 4);

  let faces = [];
  const makeFace = (a, b, c, orient = false) => {  // orient: wind it so that `inner` is behind it
    let v = [a, b, c], nn = cross3(sub3(P(b), P(a)), sub3(P(c), P(a)));
    const l = norm3(nn);
    nn = l > 0 ? nn.map((x) => x / l) : [0, 0, 0];
    if (orient && dot3(nn, sub3(inner, P(a))) > 0) { v = [a, c, b]; nn = nn.map((x) => -x); }
    return { v, n: nn, d: dot3(nn, P(a)), out: [], far: -1, farD: 0, alive: true };
  };
  const dist = (f, i) => f.n[0] * p[3 * i] + f.n[1] * p[3 * i + 1] + f.n[2] * p[3 * i + 2] - f.d;
  // A point goes to the face it is farthest outside of (points inside the hull are dropped), ranked by that distance
  // or, with `exact`, by its true distance to the hull: larger beside a sharp edge, where it is near both faces' planes.
  const assign = (i, exact = false) => {
    let bf = null, bd = eps;
    for (const f of faces) { if (!f.alive) continue; const d = dist(f, i); if (d > bd) { bd = d; bf = f; } }
    if (!bf) return;
    if (exact && bd <= tol) {  // the nearest point of the hull is on a face the point is outside of
      bd = Infinity;
      for (const f of faces) if (f.alive && dist(f, i) > eps) bd = Math.min(bd, triDist(P(i), P(f.v[0]), P(f.v[1]), P(f.v[2])));
    }
    bf.out.push(i);
    if (bd > bf.farD) { bf.farD = bd; bf.far = i; }
  };
  const farthest = () => {
    let top = null;
    for (const f of faces) if (f.alive && f.far >= 0 && (!top || f.farD > top.farD)) top = f;
    return top && top.farD > tol ? top : null;
  };
  for (const [a, b, c] of [[i0, i1, i2], [i0, i1, i3], [i0, i2, i3], [i1, i2, i3]]) faces.push(makeFace(a, b, c, true));
  for (let i = 0; i < n; i++) if (i !== i0 && i !== i1 && i !== i2 && i !== i3) assign(i);

  for (;;) {
    let top = farthest();
    if (!top) {
      // a point stays with the face it was farthest from when assigned, though a later face may stick out less:
      // before stopping, check every point's distance to the final hull
      const used = new Set(faces.flatMap((f) => f.v));
      for (const f of faces) Object.assign(f, { out: [], far: -1, farD: 0 });
      for (let i = 0; i < n; i++) if (!used.has(i)) assign(i, true);
      top = farthest();
      if (!top) break;
    }
    // The faces the new point sees go, grown from `top` across edges, and new faces join the rim of that patch to the
    // point. They must face away from `inner` and keep the rim's edges convex; where rounding spoils that (a point
    // barely outside, beside a sharp edge), the faces (nearly) in a plane with the point go too.
    const eye = top.far, owner = new Map();  // directed edge a -> b (key a * n + b) -> its face
    for (const f of faces) for (let k = 0; k < 3; k++) owner.set(f.v[k] * n + f.v[(k + 1) % 3], f);
    let region = null, added = null;
    for (const thr of [eps, -eps]) {
      region = seenFrom(top, (g) => dist(g, eye) > thr, owner, n);
      if (!region) continue;
      added = region.horizon.map(([a, b]) => makeFace(a, b, eye));  // wound like the faces they replace
      const ok = added.every((f, k) => {
        const [a, b] = region.horizon[k], g = owner.get(b * n + a), c = g.v.find((x) => x !== a && x !== b);
        return dot3(f.n, sub3(inner, P(a))) < 0 && dist(f, c) <= eps;
      });
      if (ok) break;
      added = null;
    }
    if (!added) return null;  // rounding leaves no clean patch (a nearly flat set): no hull
    const orphans = [];
    for (const f of region.visible) {
      f.alive = false;
      for (const i of f.out) if (i !== eye) orphans.push(i);
    }
    faces = faces.filter((f) => f.alive).concat(added);
    orphans.sort((x, y) => x - y);
    for (const i of orphans) assign(i);
  }
  const used = [...new Set(faces.flatMap((f) => f.v))].sort((x, y) => x - y);
  if (faces.some((f) => used.some((i) => dist(f, i) > 10 * eps))) return null;  // rounding bent it: not convex
  return { verts: used, faces: faces.map(({ v, n: nn, d }) => ({ v, n: nn, d })) };
}

/** The patch of hull faces reachable from face `top` across edges (`owner`: directed edge key a * n + b -> face)
 *  through faces that pass `test`: {visible: its faces, horizon: its boundary edges [a, b], in the patch's winding},
 *  or null when the boundary is not one simple loop (adding a point there would not give a closed hull). */
function seenFrom(top, test, owner, n) {
  const visible = [top], seen = new Set(visible);
  for (let q = 0; q < visible.length; q++) {
    const f = visible[q];
    for (let k = 0; k < 3; k++) {
      const g = owner.get(f.v[(k + 1) % 3] * n + f.v[k]);
      if (g && !seen.has(g) && test(g)) { seen.add(g); visible.push(g); }
    }
  }
  const horizon = [], next = new Map();
  for (const f of visible) {
    for (let k = 0; k < 3; k++) {
      const a = f.v[k], b = f.v[(k + 1) % 3], g = owner.get(b * n + a);
      if (!g) return null;
      if (seen.has(g)) continue;
      if (next.has(a)) return null;
      horizon.push([a, b]);
      next.set(a, b);
    }
  }
  if (horizon.length < 3) return null;
  let v = horizon[0][0], len = 0;
  do { v = next.get(v); len++; } while (v !== undefined && v !== horizon[0][0] && len <= horizon.length);
  return len === horizon.length && v === horizon[0][0] ? { visible, horizon } : null;
}

/** Distance from point q to triangle abc (closest point by Voronoi regions, Ericson's Real-Time Collision Detection). */
function triDist(q, a, b, c) {
  const ab = sub3(b, a), ac = sub3(c, a), ap = sub3(q, a), at = (v, s, w = [0, 0, 0], t = 0) =>
    norm3(sub3(q, [a[0] + v[0] * s + w[0] * t, a[1] + v[1] * s + w[1] * t, a[2] + v[2] * s + w[2] * t]));
  const d1 = dot3(ab, ap), d2 = dot3(ac, ap);
  if (d1 <= 0 && d2 <= 0) return norm3(ap);
  const bp = sub3(q, b), d3 = dot3(ab, bp), d4 = dot3(ac, bp);
  if (d3 >= 0 && d4 <= d3) return norm3(bp);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return at(ab, d1 / (d1 - d3));
  const cp = sub3(q, c), d5 = dot3(ab, cp), d6 = dot3(ac, cp);
  if (d6 >= 0 && d5 <= d6) return norm3(cp);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return at(ac, d2 / (d2 - d6));
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    return at(ab, 1 - w, ac, w);
  }
  const den = 1 / (va + vb + vc);
  return at(ab, vb * den, ac, vc * den);
}

const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm3 = (a) => Math.hypot(a[0], a[1], a[2]);

// ---------------------------------------------------------------- Voronoi shell fracture
function sampleSeeds(g, blast, k, rng, m) {
  const nt = triCount(g), cum = new Float64Array(nt), p = g.pos;
  const r0sq = (0.15 * m.radius) ** 2 + 1e-6;
  let acc = 0;
  for (let t = 0; t < nt; t++) {
    const a = 3 * vid(g, t, 0), b = 3 * vid(g, t, 1), c = 3 * vid(g, t, 2);
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const A = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
    const dx = (p[a] + p[b] + p[c]) / 3 - blast[0], dy = (p[a + 1] + p[b + 1] + p[c + 1]) / 3 - blast[1];
    const dz = (p[a + 2] + p[b + 2] + p[c + 2]) / 3 - blast[2];
    acc += A / (dx * dx + dy * dy + dz * dz + r0sq);  // area near the blast weighs more
    cum[t] = acc;
  }
  const seeds = [];
  for (let s = 0; s < k && acc > 0; s++) {
    const u = rng() * acc;
    let lo = 0, hi = nt - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cum[mid] < u) lo = mid + 1; else hi = mid; }
    const a = 3 * vid(g, lo, 0), b = 3 * vid(g, lo, 1), c = 3 * vid(g, lo, 2);
    const r1 = Math.sqrt(rng()), r2 = rng(), wa = 1 - r1, wb = r1 * (1 - r2), wc = r1 * r2;
    const q = [0, 1, 2].map((i) => wa * p[a + i] + wb * p[b + i] + wc * p[c + i]);
    if (!seeds.some((o) => (o[0] - q[0]) ** 2 + (o[1] - q[1]) ** 2 + (o[2] - q[2]) ** 2 < 1e-12)) seeds.push(q);
  }
  return seeds;
}

function nearest(seeds, x, y, z) {
  let best = 0, bd = Infinity;
  for (let i = 0; i < seeds.length; i++) {
    const s = seeds[i], d = (s[0] - x) ** 2 + (s[1] - y) ** 2 + (s[2] - z) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

/** Part of polygon `poly` (vertices [x, y, z, nx, ny, nz]) inside Voronoi cell `c` (Sutherland-Hodgman against
 *  the bisector planes to every other seed). */
function clipToCell(poly, c, seeds) {
  const sc = seeds[c], sc2 = sc[0] ** 2 + sc[1] ** 2 + sc[2] ** 2;
  let out = poly;
  for (let j = 0; j < seeds.length && out.length >= 3; j++) {
    if (j === c) continue;
    const sj = seeds[j], d = [sj[0] - sc[0], sj[1] - sc[1], sj[2] - sc[2]];
    const off = (sj[0] ** 2 + sj[1] ** 2 + sj[2] ** 2 - sc2) / 2;
    const f = (v) => v[0] * d[0] + v[1] * d[1] + v[2] * d[2] - off;  // <= 0: closer to seed c than to seed j
    const inp = out;
    out = [];
    for (let i = 0; i < inp.length; i++) {
      const cur = inp[i], prev = inp[(i + inp.length - 1) % inp.length], fc = f(cur), fp = f(prev);
      if ((fc <= 0) !== (fp <= 0)) {
        const t = fp / (fp - fc);
        out.push(prev.map((v, k) => v + (cur[k] - v) * t));
      }
      if (fc <= 0) out.push(cur);
    }
  }
  return out.length >= 3 ? out : [];
}

function pushVert(P, N, v) {
  const l = Math.hypot(v[3], v[4], v[5]) || 1;
  P.push(v[0], v[1], v[2]);
  N.push(v[3] / l, v[4] / l, v[5] / l);
}

/** Split geometry `g` into up to `k` pieces around local point `blast`. Returns [{geom, m}] (non-indexed
 *  geometries with their measure). Shards under 2% of the area are merged into the nearest larger piece. */
export function fracture(g, blast, k, rng) {
  const m = measure(g);
  const seeds = sampleSeeds(g, blast, k, rng, m);
  if (seeds.length < 2) return [{ geom: g, m }];
  const P = seeds.map(() => []), N = seeds.map(() => []);
  const nt = triCount(g);
  for (let t = 0; t < nt; t++) {
    const tri = [vert(g, vid(g, t, 0)), vert(g, vid(g, t, 1)), vert(g, vid(g, t, 2))];
    const cells = tri.map((v) => nearest(seeds, v[0], v[1], v[2]));
    if (cells[0] === cells[1] && cells[1] === cells[2]) {  // Voronoi cells are convex: the whole triangle is inside
      for (const v of tri) pushVert(P[cells[0]], N[cells[0]], v);
      continue;
    }
    for (let c = 0; c < seeds.length; c++) {  // straddling triangle: clip it against every cell
      const poly = clipToCell(tri, c, seeds);
      for (let i = 1; i + 1 < poly.length; i++) {
        pushVert(P[c], N[c], poly[0]); pushVert(P[c], N[c], poly[i]); pushVert(P[c], N[c], poly[i + 1]);
      }
    }
  }
  let pieces = [];
  for (let c = 0; c < seeds.length; c++) {
    if (!P[c].length) continue;
    const geom = { pos: Float32Array.from(P[c]), nrm: Float32Array.from(N[c]), idx: null };
    pieces.push({ geom, m: measure(geom) });
  }
  const big = pieces.filter((pc) => pc.m.area >= 0.02 * m.area);
  if (big.length && big.length < pieces.length) {
    const groups = big.map((b) => [b]);
    for (const s of pieces.filter((pc) => pc.m.area < 0.02 * m.area)) {
      let bi = 0, bd = Infinity;
      big.forEach((b, i) => {
        const d = (b.m.centroid[0] - s.m.centroid[0]) ** 2 + (b.m.centroid[1] - s.m.centroid[1]) ** 2 + (b.m.centroid[2] - s.m.centroid[2]) ** 2;
        if (d < bd) { bd = d; bi = i; }
      });
      groups[bi].push(s);
    }
    pieces = groups.map((gs) => {
      if (gs.length === 1) return gs[0];
      const geom = { pos: concat(gs.map((x) => x.geom.pos)), nrm: concat(gs.map((x) => x.geom.nrm)), idx: null };
      return { geom, m: measure(geom) };
    });
  }
  return pieces;
}

function concat(arrays) {
  const out = new Float32Array(arrays.reduce((n, a) => n + a.length, 0));
  let o = 0;
  for (const a of arrays) { out.set(a, o); o += a.length; }
  return out;
}
