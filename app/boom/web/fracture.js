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
  if (m.planarity > 0.3) {
    const [ox, oy, oz] = m.normal.map((v) => -v * thickness);
    const k = out.length;
    for (let i = 0; i < k; i += 3) out.push(out[i] + ox, out[i + 1] + oy, out[i + 2] + oz);
  }
  return Float32Array.from(out);
}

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
