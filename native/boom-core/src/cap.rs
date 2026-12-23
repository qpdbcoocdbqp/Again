//! Cap faces for the Voronoi fracture of a closed chunk (fracture.rs). Clipping the surface to a cell leaves it open
//! where the cell's bisector planes cut it; on each such plane the cap is the part of the cell's face (a convex
//! polygon) that lies inside the chunk. Its boundary is made of the surface's cut edges on that plane, joined into
//! chains, and, where a chain runs into an edge of the face, of the face's own boundary up to the next chain. The
//! face corners (Voronoi vertices) are computed from the four seeds that meet there, so every face and every cell
//! that shares a corner gets the same point, and a fragment merged from several cells closes up too.
//!
//! The polygons (with holes) are ear-clipped. Whatever does not add up (a chain that does not close, a triangulation
//! whose area is not the polygon's) is left out: a face may stay open, it never gets a wrong cap.
use crate::geom::Geom;
use std::collections::{BTreeMap, HashMap, VecDeque};

/// Label of a polygon edge that is part of the surface triangle's own edge (not on any bisector plane).
pub(crate) const NONE: u32 = u32::MAX;
/// Label of a face-polygon edge on the bounding box (the face polygon of an unbounded cell).
const BOX: u32 = u32::MAX - 1;

/// A cut edge of the clipped surface on bisector plane `plane` (a seed index) of the cell, running as the cap's
/// boundary does (the reverse of the surface's edge): from `p` to `q`. `pc` / `qc`: the other plane `p` / `q` lies on
/// when it is a corner, where the surface crosses an edge of the cell face; else NONE.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Seg {
    pub plane: u32,
    pub p: [f32; 3],
    pub q: [f32; 3],
    pub pc: u32,
    pub qc: u32,
}

/// A cap triangle on bisector plane `plane`, counter-clockwise about its normal `n` (pointing out of the cell), with
/// planar texture coordinates (metres along the plane's axes).
pub(crate) struct CapTri {
    pub plane: u32,
    pub p: [[f32; 3]; 3],
    pub n: [f32; 3],
    pub uv: [[f32; 2]; 3],
}

/// The cut edges of polygon `poly` (clipped by `clip_to_cell`, `lab[i]` the label of edge i -> i + 1), as `Seg`s.
pub(crate) fn cut_edges(poly: &[[f32; 8]], lab: &[u32], out: &mut Vec<Seg>) {
    let n = poly.len();
    for i in 0..n {
        let l = lab[i];
        if l == NONE {
            continue;
        }
        let (a, b) = (&poly[i], &poly[(i + 1) % n]);
        let (next, prev) = (lab[(i + 1) % n], lab[(i + n - 1) % n]);
        out.push(Seg {
            plane: l,
            p: [b[0], b[1], b[2]],
            q: [a[0], a[1], a[2]],
            pc: if next != NONE && next != l { next } else { NONE },
            qc: if prev != NONE && prev != l { prev } else { NONE },
        });
    }
}

type P3 = [f64; 3];
type P2 = [f64; 2];

fn p64(p: [f32; 3]) -> P3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}
fn p32(p: P3) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}
fn sub(a: P3, b: P3) -> P3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: P3, b: P3) -> P3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: P3, s: f64) -> P3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: P3, b: P3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: P3, b: P3) -> P3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: P3) -> f64 {
    dot(a, a).sqrt()
}

/// Bisector plane between seeds `c` and `l`: `p . d <= off` on c's side. Worked out in f32 exactly as fracture.rs
/// `clip_to_cell` does, so it is the very plane the surface was clipped by (the f32 rounding of |s|^2 moves it by up to
/// ~1e-8 / |d|, which matters for seeds a millimetre apart). These planes are those of a power diagram (|s|^2 rounded
/// once per seed), so the planes of four cells still meet in one point.
fn bisector(seeds: &[[f32; 3]], c: usize, l: usize) -> (P3, f64) {
    let (sc, sj) = (seeds[c], seeds[l]);
    let sc2 = sc[0] * sc[0] + sc[1] * sc[1] + sc[2] * sc[2];
    let d = [sj[0] - sc[0], sj[1] - sc[1], sj[2] - sc[2]];
    let off = (sj[0] * sj[0] + sj[1] * sj[1] + sj[2] * sj[2] - sc2) / 2.0;
    (p64(d), off as f64)
}

/// Frame of face (c, j): unit normal `n` from c towards j, axes `u`, `v` with u x v = n, and a point `o` on the plane.
struct Frame {
    n: P3,
    u: P3,
    v: P3,
    o: P3,
}

fn frame(seeds: &[[f32; 3]], c: usize, j: usize) -> Frame {
    let (d, _) = bisector(seeds, c, j);
    let n = mul(d, 1.0 / len(d));
    let a = if n[0].abs() < 0.6 { [1.0, 0.0, 0.0] } else if n[1].abs() < 0.6 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let u = cross(n, a);
    let u = mul(u, 1.0 / len(u));
    let v = cross(n, u);
    Frame { n, u, v, o: mul(add(p64(seeds[c]), p64(seeds[j])), 0.5) }
}

impl Frame {
    fn flat(&self, p: [f32; 3]) -> P2 {
        let d = sub(p64(p), self.o);
        [dot(d, self.u), dot(d, self.v)]
    }
}

/// Sutherland-Hodgman with edge labels (as fracture.rs `clip_to_cell`): keep `p . d <= off`; the new edge is `label`.
fn clip(poly: &mut Vec<P3>, lab: &mut Vec<u32>, d: P3, off: f64, label: u32) {
    let (inp, il) = (std::mem::take(poly), std::mem::take(lab));
    let n = inp.len();
    for i in 0..n {
        let ip = (i + n - 1) % n;
        let (cur, prev) = (inp[i], inp[ip]);
        let (fc, fp) = (dot(cur, d) - off, dot(prev, d) - off);
        if (fc <= 0.0) != (fp <= 0.0) {
            let t = fp / (fp - fc);
            poly.push(add(prev, mul(sub(cur, prev), t)));
            lab.push(if fp <= 0.0 { label } else { il[ip] });
        }
        if fc <= 0.0 {
            poly.push(cur);
            lab.push(il[i]);
        }
    }
    if poly.len() < 3 {
        poly.clear();
        lab.clear();
    }
}

/// The corner the cells of the four seeds share: where the bisector planes of the lowest seed with the other three
/// meet (sorted, so every cell computes the same point), if they do.
fn voronoi_vertex(seeds: &[[f32; 3]], mut ids: [usize; 4]) -> Option<P3> {
    ids.sort_unstable();
    let pl: Vec<(P3, f64)> = ids[1..].iter().map(|&i| bisector(seeds, ids[0], i)).collect();
    let (c23, c31, c12) = (cross(pl[1].0, pl[2].0), cross(pl[2].0, pl[0].0), cross(pl[0].0, pl[1].0));
    let det = dot(pl[0].0, c23);
    if det.abs() < 1e-30 {
        return None;
    }
    let p = mul(add(add(mul(c23, pl[0].1), mul(c31, pl[1].1)), mul(c12, pl[2].1)), 1.0 / det);
    p.iter().all(|v| v.is_finite()).then_some(p)
}

/// Face (c, j) of the cell, clipped to the box `lo`..`hi`: its corners counter-clockwise about the frame's normal and
/// the label of each edge i -> i + 1 (the neighbouring seed, or BOX). Empty when the face is.
fn face_polygon(seeds: &[[f32; 3]], c: usize, j: usize, lo: P3, hi: P3, f: &Frame) -> (Vec<P3>, Vec<u32>) {
    let (d, off) = bisector(seeds, c, j);
    let mid = mul(add(lo, hi), 0.5);
    let o = sub(mid, mul(f.n, (dot(mid, d) - off) / len(d)));
    let r = 2.0 * len(sub(hi, lo)) + 1.0;
    let (ru, rv) = (mul(f.u, r), mul(f.v, r));
    let mut poly = vec![sub(sub(o, ru), rv), sub(add(o, ru), rv), add(add(o, ru), rv), add(sub(o, ru), rv)];
    let mut lab = vec![BOX; 4];
    for l in 0..seeds.len() {
        if l != c && l != j && !poly.is_empty() {
            let (dl, ol) = bisector(seeds, c, l);
            clip(&mut poly, &mut lab, dl, ol, l as u32);
        }
    }
    for k in 0..3 {
        let mut e = [0.0; 3];
        e[k] = 1.0;
        if !poly.is_empty() {
            clip(&mut poly, &mut lab, e, hi[k], BOX);
        }
        if !poly.is_empty() {
            clip(&mut poly, &mut lab, mul(e, -1.0), -lo[k], BOX);
        }
    }
    let m = poly.len();
    let sh = poly.clone();
    for i in 0..m {
        let (a, b) = (lab[(i + m - 1) % m], lab[i]);
        if a < BOX && b < BOX && a != b
            && let Some(p) = voronoi_vertex(seeds, [c, j, a as usize, b as usize])
            && len(sub(p, sh[i])) < 1e-6
        {
            poly[i] = p;
        }
    }
    (poly, lab)
}

/// Generalised winding number of `p` about the closed mesh `g`: about 1 inside, 0 outside.
fn winding(g: &Geom, p: P3) -> f64 {
    let mut w = 0.0;
    for t in g.idx.chunks_exact(3) {
        let a = sub(p64(g.vertex(t[0] as usize)), p);
        let b = sub(p64(g.vertex(t[1] as usize)), p);
        let c = sub(p64(g.vertex(t[2] as usize)), p);
        let (la, lb, lc) = (len(a), len(b), len(c));
        let num = dot(a, cross(b, c));
        let den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb;
        w += 2.0 * num.atan2(den);
    }
    w / (4.0 * std::f64::consts::PI)
}

/// One face's cut edges joined up: welded points, the corner label of each, open chains (corner to corner) and
/// closed loops, as point indices.
#[derive(Default)]
struct Face {
    pts: Vec<[f32; 3]>,
    corner: Vec<u32>,
    chains: Vec<Vec<usize>>,
    loops: Vec<Vec<usize>>,
    failed: bool,
    full: bool,
    /// Outer boundaries made of chains and pieces of the face boundary.
    walks: Vec<Vec<[f32; 3]>>,
    poly: Option<(Vec<P3>, Vec<u32>)>,
}

fn join(segs: &[Seg], eps: f64) -> Face {
    let mut f = Face::default();
    // weld the end points: every point within eps of another joins its cluster (transitively, so a run of tiny
    // segments shrinks to one point rather than breaking the chain); a cluster is its first point
    let raw: Vec<[f32; 3]> = segs.iter().flat_map(|s| [s.p, s.q]).collect();
    let mut root: Vec<usize> = (0..raw.len()).collect();
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (i, p) in raw.iter().enumerate() {
        let k = p.map(|x| (x as f64 / eps).floor() as i64);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    for &o in grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]).into_iter().flatten() {
                        if len(sub(p64(raw[o]), p64(*p))) <= eps {
                            let (a, b) = (find(&mut root, o), find(&mut root, i));
                            root[a.max(b)] = a.min(b);
                        }
                    }
                }
            }
        }
        grid.entry(k).or_default().push(i);
    }
    let mut id = vec![usize::MAX; raw.len()];
    let mut point = |i: usize, f: &mut Face, root: &mut Vec<usize>| -> usize {
        let r = find(root, i);
        if id[r] == usize::MAX {
            id[r] = f.pts.len();
            f.pts.push(raw[r]);
            f.corner.push(NONE);
        }
        id[r]
    };
    // directed edges; an edge and its reverse (a sliver's two sides) cancel
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut alive: Vec<bool> = Vec::new();
    let mut open: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (n, s) in segs.iter().enumerate() {
        let (a, b) = (point(2 * n, &mut f, &mut root), point(2 * n + 1, &mut f, &mut root));
        if s.pc != NONE && f.corner[a] == NONE {
            f.corner[a] = s.pc;
        }
        if s.qc != NONE && f.corner[b] == NONE {
            f.corner[b] = s.qc;
        }
        if a == b {
            continue;
        }
        if let Some(e) = open.get_mut(&(b, a)).and_then(|v| v.pop()) {
            alive[e] = false;
            continue;
        }
        open.entry((a, b)).or_default().push(edges.len());
        edges.push((a, b));
        alive.push(true);
    }
    let nv = f.pts.len();
    let mut out: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut deg = vec![0i64; nv];
    for (e, &(a, b)) in edges.iter().enumerate() {
        if alive[e] {
            out[a].push(e);
            deg[a] += 1;
            deg[b] -= 1;
        }
    }
    let mut cursor = vec![0usize; nv];
    let mut used = vec![false; edges.len()];
    let mut next_edge = |v: usize, used: &mut Vec<bool>| -> Option<usize> {
        while cursor[v] < out[v].len() {
            let e = out[v][cursor[v]];
            cursor[v] += 1;
            if !used[e] {
                used[e] = true;
                return Some(e);
            }
        }
        None
    };
    // chains start where more edges leave than arrive, and end where more arrive
    for (v, &excess) in deg.iter().enumerate() {
        for _ in 0..excess.max(0) {
            let mut ch = vec![v];
            let mut cur = v;
            while let Some(e) = next_edge(cur, &mut used) {
                cur = edges[e].1;
                ch.push(cur);
            }
            let (s, t) = (ch[0], *ch.last().unwrap());
            if ch.len() < 2 || f.corner[s] == NONE || f.corner[t] == NONE {
                f.failed = true;
            }
            f.chains.push(ch);
        }
    }
    // what is left is balanced: closed loops
    for e0 in 0..edges.len() {
        if used[e0] || !alive[e0] {
            continue;
        }
        used[e0] = true;
        let start = edges[e0].0;
        let mut lp = vec![start];
        let mut cur = edges[e0].1;
        while cur != start {
            lp.push(cur);
            match next_edge(cur, &mut used) {
                Some(e) => cur = edges[e].1,
                None => {
                    f.failed = true;
                    break;
                }
            }
        }
        if lp.len() >= 3 {
            f.loops.push(lp);
        }
    }
    f
}

/// Close face `f`'s chains along its polygon `poly` (counter-clockwise, labels `lab`): from where a chain ends, the
/// cap's boundary follows the polygon to where the next chain starts. Pushes the labels of the polygon edges it runs
/// along (those neighbouring faces have part of their boundary inside the chunk) to `marks`.
fn walk(f: &mut Face, poly: &[P3], lab: &[u32], marks: &mut Vec<u32>) {
    let m = poly.len();
    if m < 3 {
        f.failed = true;
        return;
    }
    struct Ev {
        key: f64,
        edge: usize,
        end: bool,
        chain: usize,
    }
    let mut ev: Vec<Ev> = Vec::new();
    for (k, ch) in f.chains.iter().enumerate() {
        for (end, v) in [(false, ch[0]), (true, *ch.last().unwrap())] {
            let Some(e) = lab.iter().position(|&l| l == f.corner[v]) else {
                f.failed = true;
                return;
            };
            let (a, b) = (poly[e], poly[(e + 1) % m]);
            let d = sub(b, a);
            let l2 = dot(d, d);
            let t = if l2 > 0.0 { (dot(sub(p64(f.pts[v]), a), d) / l2).clamp(0.0, 1.0) } else { 0.0 };
            ev.push(Ev { key: e as f64 + t, edge: e, end, chain: k });
        }
    }
    ev.sort_by(|a, b| a.key.total_cmp(&b.key).then(b.end.cmp(&a.end)).then(a.chain.cmp(&b.chain)));
    let mut link: Vec<Option<(usize, Vec<usize>)>> = vec![None; f.chains.len()];
    for p in 0..ev.len() {
        if !ev[p].end {
            continue;
        }
        let nx = &ev[(p + 1) % ev.len()];
        if nx.end {
            f.failed = true;
            return;
        }
        let (ie, is) = (ev[p].edge, nx.edge);
        let mut corners = Vec::new();
        let mut along = vec![ie];
        if !(is == ie && nx.key >= ev[p].key) {
            let mut e = ie;
            loop {
                e = (e + 1) % m;
                corners.push(e);
                along.push(e);
                if e == is {
                    break;
                }
            }
        }
        for &e in &along {
            if lab[e] >= BOX {
                f.failed = true;
                return;
            }
            marks.push(lab[e]);
        }
        link[ev[p].chain] = Some((nx.chain, corners));
    }
    let mut used = vec![false; f.chains.len()];
    for k in 0..f.chains.len() {
        if used[k] {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = k;
        loop {
            used[cur] = true;
            pts.extend(f.chains[cur].iter().map(|&v| f.pts[v]));
            let Some((nx, corners)) = &link[cur] else {
                f.failed = true;
                return;
            };
            pts.extend(corners.iter().map(|&e| p32(poly[e])));
            cur = *nx;
            if cur == k {
                break;
            }
            if used[cur] {
                f.failed = true;
                return;
            }
        }
        f.walks.push(pts);
    }
}

fn area2(p: &[P2]) -> f64 {
    let n = p.len();
    (0..n).map(|i| { let (a, b) = (p[i], p[(i + 1) % n]); a[0] * b[1] - b[0] * a[1] }).sum::<f64>() / 2.0
}

fn inside(poly: &[P2], q: P2) -> bool {
    let n = poly.len();
    let mut c = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] {
            c = !c;
        }
    }
    c
}

/// The caps of cell `c` (of `seeds`) of the closed mesh `g`, from the cut edges `segs` of its clipped surface.
pub(crate) fn caps(g: &Geom, lo: [f32; 3], hi: [f32; 3], seeds: &[[f32; 3]], c: usize, segs: &[Seg]) -> Vec<CapTri> {
    if segs.is_empty() {
        return Vec::new();
    }
    let scale = lo.iter().chain(hi.iter()).fold(0.05f64, |a, &x| a.max((x as f64).abs()));
    let eps = 1e-6 * scale;
    let (lo, hi) = (p64(lo), p64(hi));
    let mg = 0.05 * len(sub(hi, lo)) + 1e-3;
    let (blo, bhi) = (sub(lo, [mg; 3]), add(hi, [mg; 3]));
    let mut by_plane: BTreeMap<u32, Vec<Seg>> = BTreeMap::new();
    for s in segs {
        by_plane.entry(s.plane).or_default().push(*s);
    }
    let mut faces: BTreeMap<u32, Face> = by_plane.iter().map(|(&j, ss)| (j, join(ss, eps))).collect();
    // faces with chains: close them along the face polygon
    let mut marks = Vec::new();
    for (&j, f) in faces.iter_mut() {
        if f.failed || f.chains.is_empty() {
            continue;
        }
        let fr = frame(seeds, c, j as usize);
        let (poly, lab) = face_polygon(seeds, c, j as usize, blo, bhi, &fr);
        walk(f, &poly, &lab, &mut marks);
        f.poly = Some((poly, lab));
    }
    // a face with only closed loops whose hole is in no loop lies inside the chunk where it is not a hole
    for (&j, f) in faces.iter() {
        if f.failed || !f.chains.is_empty() {
            continue;
        }
        let fr = frame(seeds, c, j as usize);
        let flat: Vec<Vec<P2>> = f.loops.iter().map(|lp| lp.iter().map(|&v| fr.flat(f.pts[v])).collect()).collect();
        let orphan = flat.iter().any(|h| area2(h) < 0.0 && !flat.iter().any(|o| area2(o) > 0.0 && inside(o, h[0])));
        if orphan {
            marks.push(j);
        }
    }
    // faces reached from inside the chunk and crossed by no chain lie wholly inside it
    let mut queue: VecDeque<u32> = marks.into_iter().collect();
    while let Some(l) = queue.pop_front() {
        let f = faces.entry(l).or_default();
        if f.failed || f.full || !f.chains.is_empty() {
            continue;
        }
        let fr = frame(seeds, c, l as usize);
        let (poly, lab) = f.poly.take().unwrap_or_else(|| face_polygon(seeds, c, l as usize, blo, bhi, &fr));
        let ok = poly.len() >= 3 && lab.iter().all(|&x| x < BOX) && {
            let ctr = mul(poly.iter().fold([0.0; 3], |a, &p| add(a, p)), 1.0 / poly.len() as f64);
            winding(g, add(poly[0], mul(sub(ctr, poly[0]), 0.01))) > 0.5
        };
        if ok {
            f.full = true;
            queue.extend(lab.iter().copied());
        } else {
            f.failed = true;
        }
        f.poly = Some((poly, lab));
    }
    let mut out = Vec::new();
    for (&j, f) in &faces {
        if f.failed {
            continue;
        }
        let fr = frame(seeds, c, j as usize);
        let mut rings: Vec<Vec<[f32; 3]>> = f.walks.clone();
        if f.full
            && let Some((poly, _)) = &f.poly
        {
            rings.push(poly.iter().map(|&p| p32(p)).collect());
        }
        rings.extend(f.loops.iter().map(|lp| lp.iter().map(|&v| f.pts[v]).collect::<Vec<_>>()));
        let flat: Vec<Vec<P2>> = rings.iter().map(|r| r.iter().map(|&p| fr.flat(p)).collect()).collect();
        let area: Vec<f64> = flat.iter().map(|r| area2(r)).collect();
        let depth: Vec<usize> = (0..rings.len()).map(|i| (0..rings.len()).filter(|&k| k != i && inside(&flat[k], flat[i][0])).count()).collect();
        let outer: Vec<usize> = (0..rings.len()).filter(|&i| area[i] > 0.0 && depth[i].is_multiple_of(2)).collect();
        let mut holes: Vec<Vec<usize>> = vec![Vec::new(); rings.len()];
        for h in (0..rings.len()).filter(|&i| area[i] < 0.0 && depth[i] % 2 == 1) {
            let parent = outer.iter().copied().filter(|&o| depth[o] + 1 == depth[h] && inside(&flat[o], flat[h][0]))
                .min_by(|&a, &b| area[a].total_cmp(&area[b]));
            if let Some(o) = parent {
                holes[o].push(h);
            }
        }
        let n = p32(fr.n);
        for &o in &outer {
            let mut pts3: Vec<[f32; 3]> = Vec::new();
            let mut pts2: Vec<P2> = Vec::new();
            let mut ring_ids: Vec<Vec<usize>> = Vec::new();
            for &r in std::iter::once(&o).chain(holes[o].iter()) {
                ring_ids.push((pts3.len()..pts3.len() + rings[r].len()).collect());
                pts3.extend(&rings[r]);
                pts2.extend(&flat[r]);
            }
            for t in triangulate(&pts2, &ring_ids) {
                let p = t.map(|i| pts3[i]);
                let uv = p.map(|q| { let q = p64(q); [dot(q, fr.u) as f32, dot(q, fr.v) as f32] });
                out.push(CapTri { plane: j, p, n, uv });
            }
        }
    }
    out
}

fn cross2(a: P2, b: P2, c: P2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Ear clipping of a polygon with holes: `rings[0]` (counter-clockwise) and its holes (clockwise), as indices into
/// `pts`. Triangles counter-clockwise, as indices into `pts`; none when the polygon cannot be triangulated cleanly
/// (the triangles' area must be the polygon's).
fn triangulate(pts: &[P2], rings: &[Vec<usize>]) -> Vec<[usize; 3]> {
    // circular doubly linked list of nodes, each naming a point (a bridge repeats two of them)
    let (mut id, mut next, mut prev): (Vec<usize>, Vec<usize>, Vec<usize>) = (vec![], vec![], vec![]);
    let mut starts = Vec::new();
    for r in rings {
        let mut ring: Vec<usize> = Vec::new();
        for &i in r {
            if ring.last().is_none_or(|&l| pts[l] != pts[i]) {
                ring.push(i);
            }
        }
        while ring.len() > 1 && pts[ring[0]] == pts[*ring.last().unwrap()] {
            ring.pop();
        }
        if ring.len() < 3 {
            if starts.is_empty() {
                return Vec::new();
            }
            continue;
        }
        let base = id.len();
        let k = ring.len();
        for (n, &i) in ring.iter().enumerate() {
            id.push(i);
            next.push(base + (n + 1) % k);
            prev.push(base + (n + k - 1) % k);
        }
        starts.push(base);
    }
    let Some(&outer) = starts.first() else { return Vec::new() };
    let pt = |n: usize, id: &Vec<usize>| pts[id[n]];
    let want = area2(&rings[0].iter().map(|&i| pts[i]).collect::<Vec<_>>())
        + rings[1..].iter().map(|r| area2(&r.iter().map(|&i| pts[i]).collect::<Vec<_>>())).sum::<f64>();
    // holes, rightmost first, bridged to the outer ring from their rightmost point along +x
    let mut hs: Vec<usize> = starts[1..].iter().map(|&s| {
        let mut best = s;
        let mut n = next[s];
        while n != s {
            if pt(n, &id)[0] > pt(best, &id)[0] {
                best = n;
            }
            n = next[n];
        }
        best
    }).collect();
    hs.sort_by(|&a, &b| pt(b, &id)[0].total_cmp(&pt(a, &id)[0]).then(a.cmp(&b)));
    for m in hs {
        let [mx, my] = pt(m, &id);
        let (mut bx, mut hit) = (f64::INFINITY, None);
        let mut p = outer;
        loop {
            let q = next[p];
            let ([px, py], [qx, qy]) = (pt(p, &id), pt(q, &id));
            if py != qy && (py <= my) == (my <= qy) || py == my && qy == my {
                let x = if py == qy { px.max(qx) } else { px + (my - py) * (qx - px) / (qy - py) };
                if x >= mx && x < bx {
                    bx = x;
                    hit = Some(if px > qx { p } else { q });
                }
            }
            p = q;
            if p == outer {
                break;
            }
        }
        let Some(mut r) = hit else { return Vec::new() };
        // a vertex inside the triangle (m, hit point, r) would block the bridge: take the one nearest the ray
        let (i_pt, r_pt) = ([bx, my], pt(r, &id));
        if r_pt != i_pt {
            let (a, b, c) = if r_pt[1] < my { ([mx, my], r_pt, i_pt) } else { ([mx, my], i_pt, r_pt) };
            let mut best = ((r_pt[1] - my).abs() / (r_pt[0] - mx).max(1e-300), r_pt[0] - mx);
            let mut p = next[outer];
            loop {
                let q = pt(p, &id);
                if p != r && q[0] >= mx && q != [mx, my] && cross2(a, b, q) >= 0.0 && cross2(b, c, q) >= 0.0 && cross2(c, a, q) >= 0.0 {
                    let key = ((q[1] - my).abs() / (q[0] - mx).max(1e-300), q[0] - mx);
                    if key < best {
                        best = key;
                        r = p;
                    }
                }
                if p == outer {
                    break;
                }
                p = next[p];
            }
        }
        // of the nodes at r's point (an earlier bridge repeats it), the one whose corner the bridge enters
        let rp = pt(r, &id);
        let mut p = outer;
        loop {
            if pt(p, &id) == rp {
                let (a, b, mm) = (pt(prev[p], &id), pt(next[p], &id), [mx, my]);
                let ok = if cross2(a, rp, b) >= 0.0 { cross2(rp, b, mm) >= 0.0 && cross2(a, rp, mm) >= 0.0 } else { cross2(rp, b, mm) >= 0.0 || cross2(a, rp, mm) >= 0.0 };
                if ok {
                    r = p;
                    break;
                }
            }
            p = next[p];
            if p == outer {
                break;
            }
        }
        // splice: r -> m ... (the hole) ... m' -> r' -> (what followed r)
        let (r2, m2) = (id.len(), id.len() + 1);
        id.push(id[r]);
        id.push(id[m]);
        next.extend([0, 0]);
        prev.extend([0, 0]);
        let (rn, mp) = (next[r], prev[m]);
        next[r] = m;
        prev[m] = r;
        next[mp] = m2;
        prev[m2] = mp;
        next[m2] = r2;
        prev[r2] = m2;
        next[r2] = rn;
        prev[rn] = r2;
    }
    // ear clipping
    let mut count = 1;
    let mut n = next[outer];
    while n != outer {
        count += 1;
        n = next[n];
    }
    let is_ear = |b: usize, id: &Vec<usize>, next: &Vec<usize>, prev: &Vec<usize>| -> bool {
        let (a, c) = (prev[b], next[b]);
        let (pa, pb, pc) = (pt(a, id), pt(b, id), pt(c, id));
        if cross2(pa, pb, pc) <= 0.0 {
            return false;
        }
        let (x0, x1) = (pa[0].min(pb[0]).min(pc[0]), pa[0].max(pb[0]).max(pc[0]));
        let (y0, y1) = (pa[1].min(pb[1]).min(pc[1]), pa[1].max(pb[1]).max(pc[1]));
        let mut p = next[c];
        while p != a {
            let q = pt(p, id);
            if q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1 && q != pa && q != pb && q != pc
                && cross2(pt(prev[p], id), q, pt(next[p], id)) <= 0.0
                && cross2(pa, pb, q) >= 0.0 && cross2(pb, pc, q) >= 0.0 && cross2(pc, pa, q) >= 0.0
            {
                return false;
            }
            p = next[p];
        }
        true
    };
    let mut tris = Vec::new();
    let (mut ear, mut stop) = (outer, outer);
    while count > 3 {
        if is_ear(ear, &id, &next, &prev) {
            let (a, c) = (prev[ear], next[ear]);
            tris.push([id[a], id[ear], id[c]]);
            next[a] = c;
            prev[c] = a;
            count -= 1;
            ear = c;
            stop = c;
            continue;
        }
        ear = next[ear];
        if ear == stop {
            // no ear in a whole round: drop a vertex with no area to it, or give up
            let mut p = ear;
            let mut dropped = false;
            loop {
                let (a, c) = (prev[p], next[p]);
                let (pa, pb, pc) = (pt(a, &id), pt(p, &id), pt(c, &id));
                let scale = (pb[0] - pa[0]).abs() + (pb[1] - pa[1]).abs() + (pc[0] - pb[0]).abs() + (pc[1] - pb[1]).abs();
                if cross2(pa, pb, pc).abs() <= 1e-12 * scale * scale {
                    next[a] = c;
                    prev[c] = a;
                    count -= 1;
                    ear = c;
                    stop = c;
                    dropped = true;
                    break;
                }
                p = c;
                if p == ear {
                    break;
                }
            }
            if !dropped {
                return Vec::new();
            }
        }
    }
    if count == 3 {
        let (a, c) = (prev[ear], next[ear]);
        if cross2(pt(a, &id), pt(ear, &id), pt(c, &id)) > 0.0 {
            tris.push([id[a], id[ear], id[c]]);
        }
    }
    let got: f64 = tris.iter().map(|t| cross2(pts[t[0]], pts[t[1]], pts[t[2]]) / 2.0).sum();
    if (got - want).abs() > 1e-6 * want.abs() + 1e-18 {
        return Vec::new();
    }
    tris
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(pts: &mut Vec<P2>, ps: &[P2]) -> Vec<usize> {
        let base = pts.len();
        pts.extend_from_slice(ps);
        (base..pts.len()).collect()
    }

    fn area_of(pts: &[P2], tris: &[[usize; 3]]) -> f64 {
        tris.iter().map(|t| cross2(pts[t[0]], pts[t[1]], pts[t[2]]) / 2.0).sum()
    }

    #[test]
    fn ear_clipping_with_holes_and_collinear_points() {
        let mut pts = Vec::new();
        // a 4x4 square with points along its edges, and two square holes
        let outer = ring(&mut pts, &[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0], [4.0, 2.0], [4.0, 4.0], [0.0, 4.0], [0.0, 3.0]]);
        let h1 = ring(&mut pts, &[[1.0, 1.0], [1.0, 2.0], [2.0, 2.0], [2.0, 1.0]]);
        let h2 = ring(&mut pts, &[[2.5, 2.5], [2.5, 3.5], [3.5, 3.5], [3.5, 2.5]]);
        let tris = triangulate(&pts, &[outer.clone(), h1, h2]);
        assert!((area_of(&pts, &tris) - 14.0).abs() < 1e-12, "{tris:?}");
        assert!(tris.iter().all(|t| cross2(pts[t[0]], pts[t[1]], pts[t[2]]) > 0.0));
        // every outer point is used: no T-junction with what shares the boundary
        assert!(outer.iter().all(|i| tris.iter().any(|t| t.contains(i))));
        // an L shape (concave)
        let mut pts = Vec::new();
        let l = ring(&mut pts, &[[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]]);
        let tris = triangulate(&pts, &[l]);
        assert_eq!(tris.len(), 4);
        assert!((area_of(&pts, &tris) - 3.0).abs() < 1e-12);
        // a self-crossing bow tie gives nothing rather than overlapping triangles
        let mut pts = Vec::new();
        let bow = ring(&mut pts, &[[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]]);
        assert!(triangulate(&pts, &[bow]).is_empty());
    }

    #[test]
    fn voronoi_vertex_is_equidistant_and_order_free() {
        let seeds = [[0.0f32, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 1.0, 0.1], [0.1, 0.3, 1.0]];
        let p = voronoi_vertex(&seeds, [0, 1, 2, 3]).unwrap();
        let d: Vec<f64> = seeds.iter().map(|s| len(sub(p, p64(*s)))).collect();
        assert!(d.iter().all(|x| (x - d[0]).abs() < 1e-6), "{d:?}");
        assert_eq!(voronoi_vertex(&seeds, [3, 1, 0, 2]).unwrap(), p);
    }
}
