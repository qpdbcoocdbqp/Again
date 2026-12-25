//! Port of the Voronoi shell fracture (fracture.js `fracture`) and the seeded RNG (rng.js), plus cap faces
//! (cap.rs) where the cuts cross a closed chunk, so its fragments are closed solids.
use crate::cap::{self, CapTri, Seg, NONE};
use crate::geom::{measure, Geom, Measure};

/// Mulberry32, same stream as rng.js.
pub struct Rng(u32);

impl Rng {
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b79f5);
        let a = self.0;
        let mut t = (a ^ (a >> 15)).wrapping_mul(1 | a);
        t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    }
}

fn hash_string(s: &str, mut h: u32) -> u32 {
    for c in s.encode_utf16() {
        h ^= c as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

/// Independent stream per (seed, key), as rngFor in rng.js.
pub fn rng_for(seed: u32, key: &str) -> Rng {
    Rng(hash_string(key, hash_string(&seed.to_string(), 0x811c9dc5)))
}

/// A clipped vertex: position, normal, UV (zero when the mesh has none); clipping interpolates all of them.
type V8 = [f32; 8];

fn sample_seeds(g: &Geom, blast: [f32; 3], k: usize, rng: &mut Rng, m: &Measure) -> Vec<[f32; 3]> {
    let nt = g.idx.len() / 3;
    let r0sq = (0.15 * m.radius as f64).powi(2) + 1e-6;
    let mut cum = vec![0.0f64; nt];
    let mut acc = 0.0f64;
    for (t, slot) in cum.iter_mut().enumerate() {
        let (a, b, c) = (g.vertex(g.idx[3 * t] as usize), g.vertex(g.idx[3 * t + 1] as usize), g.vertex(g.idx[3 * t + 2] as usize));
        let u = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64, (b[2] - a[2]) as f64];
        let v = [(c[0] - a[0]) as f64, (c[1] - a[1]) as f64, (c[2] - a[2]) as f64];
        let q = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let area = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() / 2.0;
        let d: Vec<f64> = (0..3).map(|i| (a[i] + b[i] + c[i]) as f64 / 3.0 - blast[i] as f64).collect();
        acc += area / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + r0sq);
        *slot = acc;
    }
    let mut seeds: Vec<[f32; 3]> = Vec::new();
    for _ in 0..k {
        if acc <= 0.0 {
            break;
        }
        let u = rng.next_f64() * acc;
        let t = cum.partition_point(|&x| x < u).min(nt - 1);
        let (a, b, c) = (g.vertex(g.idx[3 * t] as usize), g.vertex(g.idx[3 * t + 1] as usize), g.vertex(g.idx[3 * t + 2] as usize));
        let r1 = rng.next_f64().sqrt();
        let r2 = rng.next_f64();
        let (wa, wb, wc) = (1.0 - r1, r1 * (1.0 - r2), r1 * r2);
        let q: [f32; 3] = std::array::from_fn(|i| (wa * a[i] as f64 + wb * b[i] as f64 + wc * c[i] as f64) as f32);
        if !seeds.iter().any(|o| (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2) + (o[2] - q[2]).powi(2) < 1e-12) {
            seeds.push(q);
        }
    }
    seeds
}

fn nearest(seeds: &[[f32; 3]], p: &[f32]) -> usize {
    let (mut best, mut bd) = (0, f32::INFINITY);
    for (i, s) in seeds.iter().enumerate() {
        let d = (s[0] - p[0]).powi(2) + (s[1] - p[1]).powi(2) + (s[2] - p[2]).powi(2);
        if d < bd {
            bd = d;
            best = i;
        }
    }
    best
}

/// The bisector plane of seeds `sc` (|sc|^2 = `sc2`) and `sj`: `side` is <= 0 on sc's side.
fn bisector(sc: [f32; 3], sc2: f32, sj: &[f32; 3]) -> ([f32; 3], f32) {
    ([sj[0] - sc[0], sj[1] - sc[1], sj[2] - sc[2]], (sj[0] * sj[0] + sj[1] * sj[1] + sj[2] * sj[2] - sc2) / 2.0)
}

fn side(v: &[f32], d: [f32; 3], off: f32) -> f32 {
    v[0] * d[0] + v[1] * d[1] + v[2] * d[2] - off
}

/// Vertex `p` of cell `c` lies strictly inside it by the very test `clip_to_cell` makes, so a triangle of such vertices
/// is left whole there and is wholly outside every other cell (`nearest` alone can say c a hair across a plane).
fn strictly_inside(p: &[f32], c: usize, seeds: &[[f32; 3]]) -> bool {
    let sc = seeds[c];
    let sc2 = sc[0] * sc[0] + sc[1] * sc[1] + sc[2] * sc[2];
    seeds.iter().enumerate().all(|(j, sj)| j == c || { let (d, off) = bisector(sc, sc2, sj); side(p, d, off) < 0.0 })
}

/// Part of polygon `poly` inside Voronoi cell `c` (Sutherland-Hodgman against the bisector planes), and the label of
/// each of its edges i -> i + 1: the seed whose bisector plane it lies on, or `NONE` for a piece of `poly`'s own edge.
fn clip_to_cell(poly: &[V8], c: usize, seeds: &[[f32; 3]]) -> (Vec<V8>, Vec<u32>) {
    let sc = seeds[c];
    let sc2 = sc[0] * sc[0] + sc[1] * sc[1] + sc[2] * sc[2];
    let mut out = poly.to_vec();
    let mut lab = vec![NONE; out.len()];
    for (j, sj) in seeds.iter().enumerate() {
        if out.len() < 3 {
            break;
        }
        if j == c {
            continue;
        }
        let (d, off) = bisector(sc, sc2, sj);
        let f = |v: &V8| side(v, d, off);
        let (inp, il) = (std::mem::take(&mut out), std::mem::take(&mut lab));
        for i in 0..inp.len() {
            let ip = (i + inp.len() - 1) % inp.len();
            let (cur, prev) = (inp[i], inp[ip]);
            let (fc, fp) = (f(&cur), f(&prev));
            if (fc <= 0.0) != (fp <= 0.0) {
                let t = fp / (fp - fc);
                out.push(std::array::from_fn(|k| prev[k] + (cur[k] - prev[k]) * t));
                // leaving the cell: the edge from here to where the polygon comes back runs along plane j
                lab.push(if fp <= 0.0 { j as u32 } else { il[ip] });
            }
            if fc <= 0.0 {
                out.push(cur);
                lab.push(il[i]);
            }
        }
    }
    if out.len() >= 3 { (out, lab) } else { (Vec::new(), Vec::new()) }
}

fn push_vert(g: &mut Geom, v: &V8, uv: bool) {
    let l = (v[3] * v[3] + v[4] * v[4] + v[5] * v[5]).sqrt();
    let l = if l > 0.0 { l } else { 1.0 };
    g.idx.push((g.pos.len() / 3) as u32);
    g.pos.extend_from_slice(&v[..3]);
    g.nrm.extend_from_slice(&[v[3] / l, v[4] / l, v[5] / l]);
    if uv {
        g.uv.extend_from_slice(&v[6..]);
    }
}

/// Signed volume of `g` (positive when it faces out), about `o`.
fn volume(g: &Geom, o: [f32; 3]) -> f64 {
    g.idx.chunks_exact(3).map(|t| {
        let [a, b, c] = [0, 1, 2].map(|i| { let p = g.vertex(t[i] as usize); [0, 1, 2].map(|k| (p[k] - o[k]) as f64) });
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    }).sum::<f64>() / 6.0
}

/// What one Voronoi cell got: the clipped outer surface, the clipped cap faces of `g` (when `g` is itself a capped
/// fragment), and the new cap faces, each on the bisector plane of seed `plane`.
struct Cell {
    shell: Geom,
    inner: Geom,
    caps: Vec<CapTri>,
}

/// One fragment from the cells `ids`: their surfaces in order, then their cap faces (`Geom::inner`), less the caps
/// between two of these cells (inside the fragment).
fn assemble(cells: &[Cell], ids: &[usize], uv: bool) -> (Geom, Measure) {
    let mut g = Geom::default();
    for &i in ids {
        crate::asset::append(&mut g, &cells[i].shell);
    }
    let outer = g.idx.len() / 3;
    for &i in ids {
        crate::asset::append(&mut g, &cells[i].inner);
    }
    for &i in ids {
        for t in cells[i].caps.iter().filter(|t| !ids.contains(&(t.plane as usize))) {
            for (p, w) in t.p.iter().zip(&t.uv) {
                push_vert(&mut g, &[p[0], p[1], p[2], t.n[0], t.n[1], t.n[2], w[0], w[1]], uv);
            }
        }
    }
    let tris = g.idx.len() / 3;
    g.inner = if tris > outer { (0..tris).map(|t| t >= outer).collect() } else { Vec::new() };
    let m = measure(&g);
    (g, m)
}

/// Split `g` into up to `k` pieces around local point `blast`; shards under 2% of the area join the nearest large piece.
/// The pieces keep `g`'s UVs (interpolated where a triangle is cut) when it has them.
///
/// `closed`: `g` is watertight and faces out (a closed chunk, or a fragment of one): each piece then gets cap faces
/// where the cuts crossed it, so it is a closed solid too (see cap.rs; flagged in `Geom::inner`, after the surface,
/// flat normals, planar UVs in metres when `g` has UVs). Without, the pieces are open shells, as in fracture.js, bit for
/// bit. The capped pieces' surface is the shell fracture's too, except that a triangle with a corner within float
/// noise of a cut is cut there rather than left whole (so the cut outlines close), which can move a sliver of it.
pub fn fracture(g: &Geom, blast: [f32; 3], k: usize, closed: bool, rng: &mut Rng) -> Vec<(Geom, Measure)> {
    let m = measure(g);
    // inside out (it never should be): no caps rather than caps on the wrong side
    let closed = closed && volume(g, m.centroid) > 0.0;
    let seeds = sample_seeds(g, blast, k, rng, &m);
    if seeds.len() < 2 {
        return vec![(g.clone(), m)];
    }
    let n = seeds.len();
    let (mut shells, mut inners): (Vec<Geom>, Vec<Geom>) = (vec![Geom::default(); n], vec![Geom::default(); n]);
    let mut segs: Vec<Vec<Seg>> = vec![Vec::new(); n];
    let uv = g.has_uv();
    // each vertex's cell; a closed chunk's triangle is only left uncut when its corners are clearly inside one, so that
    // its cut outlines join up exactly
    let cell_of: Vec<usize> = (0..g.vertex_count()).map(|i| nearest(&seeds, &g.vertex(i))).collect();
    let whole: Vec<bool> = if closed { (0..g.vertex_count()).map(|i| strictly_inside(&g.vertex(i), cell_of[i], &seeds)).collect() } else { Vec::new() };
    for (ti, t) in g.idx.chunks_exact(3).enumerate() {
        let tri: [V8; 3] = std::array::from_fn(|i| {
            let (p, n) = (g.vertex(t[i] as usize), g.normal(t[i] as usize));
            let (u, v) = if uv { (g.uv[2 * t[i] as usize], g.uv[2 * t[i] as usize + 1]) } else { (0.0, 0.0) };
            [p[0], p[1], p[2], n[0], n[1], n[2], u, v]
        });
        let cells = if g.is_inner(ti) { &mut inners } else { &mut shells };
        let cs: [usize; 3] = std::array::from_fn(|i| cell_of[t[i] as usize]);
        if cs[0] == cs[1] && cs[1] == cs[2] && (!closed || t.iter().all(|&i| whole[i as usize])) {
            for v in &tri {
                push_vert(&mut cells[cs[0]], v, uv);
            }
            continue;
        }
        for (c, cell) in cells.iter_mut().enumerate() {
            let (poly, lab) = clip_to_cell(&tri, c, &seeds);
            for i in 1..poly.len().saturating_sub(1) {
                push_vert(cell, &poly[0], uv);
                push_vert(cell, &poly[i], uv);
                push_vert(cell, &poly[i + 1], uv);
            }
            if closed {
                cap::cut_edges(&poly, &lab, &mut segs[c]);
            }
        }
    }
    let cells: Vec<Cell> = shells.into_iter().zip(inners).zip(segs).enumerate().map(|(c, ((shell, inner), segs))| {
        let caps = if closed && !(shell.pos.is_empty() && inner.pos.is_empty()) { cap::caps(g, m.lo, m.hi, &seeds, c, &segs) } else { Vec::new() };
        Cell { shell, inner, caps }
    }).collect();
    // a cell with only cap faces of `g` (no outer surface) is a shard of no area, placed where those are
    let pieces: Vec<(usize, Measure)> = (0..n).filter(|&c| !cells[c].shell.pos.is_empty() || !cells[c].inner.pos.is_empty())
        .map(|c| (c, if cells[c].shell.pos.is_empty() { Measure { area: 0.0, ..measure(&cells[c].inner) } } else { measure(&cells[c].shell) }))
        .collect();
    let (big, small): (Vec<_>, Vec<_>) = pieces.into_iter().partition(|(_, pm)| pm.area >= 0.02 * m.area);
    let mut groups: Vec<Vec<(usize, Measure)>> = if big.is_empty() || small.is_empty() {
        big.into_iter().chain(small).map(|b| vec![b]).collect()
    } else {
        let mut groups: Vec<Vec<(usize, Measure)>> = big.into_iter().map(|b| vec![b]).collect();
        for s in small {
            let c = s.1.centroid;
            let bi = (0..groups.len())
                .min_by(|&a, &b| {
                    let d = |i: usize| { let bc = groups[i][0].1.centroid; (bc[0] - c[0]).powi(2) + (bc[1] - c[1]).powi(2) + (bc[2] - c[2]).powi(2) };
                    d(a).partial_cmp(&d(b)).unwrap()
                })
                .unwrap();
            groups[bi].push(s);
        }
        groups
    };
    groups.iter_mut().map(|gs| assemble(&cells, &gs.iter().map(|x| x.0).collect::<Vec<_>>(), uv)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry_matches_js() {
        // rng.js: mulberry32(1)() === 0.6270739405881613
        let mut r = Rng(1);
        assert_eq!(r.next_f64(), 0.6270739405881613);
        assert_eq!(r.next_f64(), 0.002735721180215478);
        assert_eq!(rng_for(42, "tv1").next_f64(), 0.7306583072058856);  // rngFor(42, 'tv1')()
    }

    /// A flat grid in the xz plane with u = x, v = z: any point of it, cut or not, must keep that mapping.
    fn uv_grid(n: usize) -> Geom {
        let mut g = Geom::default();
        for j in 0..=n {
            for i in 0..=n {
                let (x, z) = (i as f32 / n as f32, j as f32 / n as f32);
                g.pos.extend([x, 0.0, z]);
                g.nrm.extend([0.0, 1.0, 0.0]);
                g.uv.extend([x, z]);
            }
        }
        let w = (n + 1) as u32;
        for j in 0..n as u32 {
            for i in 0..n as u32 {
                let a = j * w + i;
                g.idx.extend([a, a + w, a + 1, a + 1, a + w, a + w + 1]);
            }
        }
        g
    }

    #[test]
    fn fracture_keeps_uvs() {
        let g = uv_grid(6);
        let pieces = fracture(&g, [0.5, 0.0, 0.5], 8, false, &mut rng_for(3, "uv"));
        assert!(pieces.len() > 2, "{} pieces", pieces.len());
        let mut cut = 0;
        for (p, _) in &pieces {
            assert_eq!(p.uv.len(), 2 * p.vertex_count());
            for i in 0..p.vertex_count() {
                let v = p.vertex(i);
                assert!((p.uv[2 * i] - v[0]).abs() < 1e-5 && (p.uv[2 * i + 1] - v[2]).abs() < 1e-5, "uv of {v:?}");
                let on_grid = |x: f32| ((x * 6.0) - (x * 6.0).round()).abs() < 1e-4;
                cut += usize::from(!on_grid(v[0]) || !on_grid(v[2]));
            }
        }
        assert!(cut > 0, "some vertices are new cut points");
        let mut plain = g.clone();
        plain.uv.clear();
        assert!(fracture(&plain, [0.5, 0.0, 0.5], 8, false, &mut rng_for(3, "uv")).iter().all(|(p, _)| p.uv.is_empty()));
    }

    /// Indexed closed mesh from a vertex function on a (u, v) grid; `wrap_u` / `wrap_v` join the last row to the first,
    /// `pole_v` collapses the first and last rows to one point each. Outward, with UVs (u, v).
    fn grid_mesh(nu: usize, nv: usize, wrap_u: bool, pole_v: bool, f: impl Fn(f32, f32) -> [f32; 3]) -> Geom {
        let mut g = Geom::default();
        let mut id = std::collections::HashMap::new();
        let mut vid = |i: usize, j: usize, g: &mut Geom| -> u32 {
            let i = if wrap_u { i % nu } else { i };
            let key = if pole_v && (j == 0 || j == nv) { (0, j) } else { (i, j) };
            *id.entry(key).or_insert_with(|| {
                let (u, v) = (i as f32 / nu as f32, j as f32 / nv as f32);
                let p = f(u, v);
                g.pos.extend(p);
                let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
                g.nrm.extend([p[0] / l, p[1] / l, p[2] / l]);
                g.uv.extend([u, v]);
                (g.pos.len() / 3 - 1) as u32
            })
        };
        for j in 0..nv {
            for i in 0..nu {
                let (a, b, c, d) = (vid(i, j, &mut g), vid(i + 1, j, &mut g), vid(i + 1, j + 1, &mut g), vid(i, j + 1, &mut g));
                for t in [[a, b, c], [a, c, d]] {
                    if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                        g.idx.extend(t);
                    }
                }
            }
        }
        if volume(&g) < 0.0 {
            for t in g.idx.chunks_exact_mut(3) {
                t.swap(1, 2);
            }
        }
        g
    }

    fn sphere() -> Geom {
        grid_mesh(24, 12, true, true, |u, v| {
            let (th, ph) = (u * std::f32::consts::TAU, v * std::f32::consts::PI);
            [0.5 * ph.sin() * th.cos(), 0.5 * ph.cos(), 0.5 * ph.sin() * th.sin()]
        })
    }

    fn torus() -> Geom {
        let mut g = grid_mesh(32, 12, true, false, |u, v| {
            let (a, b) = (u * std::f32::consts::TAU, v * std::f32::consts::TAU);
            let r = 0.4 + 0.15 * b.cos();
            [r * a.cos(), 0.15 * b.sin(), r * a.sin()]
        });
        // the v direction wraps too: weld the last ring onto the first
        let n = g.vertex_count();
        let mut map: Vec<u32> = (0..n as u32).collect();
        for i in 0..n {
            for k in 0..i {
                let (p, q) = (g.vertex(i), g.vertex(k));
                if (0..3).all(|c| (p[c] - q[c]).abs() < 1e-6) {
                    map[i] = map[k];
                    break;
                }
            }
        }
        for x in g.idx.iter_mut() {
            *x = map[*x as usize];
        }
        g
    }

    /// A box made of a 4 x 4 grid on each side (flat sides: the cuts' outlines have points in a row).
    fn cube() -> Geom {
        let mut g = Geom::default();
        let mut id: std::collections::HashMap<[i32; 3], u32> = std::collections::HashMap::new();
        let n = 4i32;
        for axis in 0..3 {
            for side in [0, n] {
                let mut v = |a: i32, b: i32, g: &mut Geom| -> u32 {
                    let mut k = [0; 3];
                    k[axis] = side;
                    k[(axis + 1) % 3] = a;
                    k[(axis + 2) % 3] = b;
                    *id.entry(k).or_insert_with(|| {
                        let p = k.map(|x| x as f32 * 0.6 / n as f32 - 0.3);
                        g.pos.extend(p);
                        g.nrm.extend(p);
                        g.uv.extend([p[0] + p[2], p[1]]);
                        (g.pos.len() / 3 - 1) as u32
                    })
                };
                for a in 0..n {
                    for b in 0..n {
                        let q = [v(a, b, &mut g), v(a + 1, b, &mut g), v(a + 1, b + 1, &mut g), v(a, b + 1, &mut g)];
                        let (t1, t2) = if side == 0 { ([q[0], q[2], q[1]], [q[0], q[3], q[2]]) } else { ([q[0], q[1], q[2]], [q[0], q[2], q[3]]) };
                        g.idx.extend(t1);
                        g.idx.extend(t2);
                    }
                }
            }
        }
        assert!(volume(&g) > 0.0);
        g
    }

    fn volume(g: &Geom) -> f64 {
        g.idx.chunks_exact(3).map(|t| {
            let [a, b, c] = [0, 1, 2].map(|i| g.vertex(t[i] as usize).map(|x| x as f64));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        }).sum()
    }

    /// Edges used other than by exactly one triangle each way, after merging points within `eps` of each other
    /// (transitively) and dropping the triangles that collapse: none for a watertight, consistently oriented mesh.
    fn open_edges(g: &Geom, eps: f32) -> usize {
        let n = g.vertex_count();
        let mut rep: Vec<usize> = (0..n).collect();
        fn find(rep: &mut [usize], mut i: usize) -> usize {
            while rep[i] != i {
                rep[i] = rep[rep[i]];
                i = rep[i];
            }
            i
        }
        let mut cells: std::collections::HashMap<[i64; 3], Vec<usize>> = std::collections::HashMap::new();
        for i in 0..n {
            let p = g.vertex(i);
            let k = p.map(|x| (x / eps).floor() as i64);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for &j in cells.get(&[k[0] + dx, k[1] + dy, k[2] + dz]).into_iter().flatten() {
                            let q = g.vertex(j);
                            if (0..3).all(|c| (p[c] - q[c]).abs() <= eps) {
                                let (a, b) = (find(&mut rep, i), find(&mut rep, j));
                                rep[a.max(b)] = a.min(b);
                            }
                        }
                    }
                }
            }
            cells.entry(k).or_default().push(i);
        }
        let rep: Vec<usize> = (0..n).map(|i| find(&mut rep, i)).collect();
        let mut edges: std::collections::HashMap<(usize, usize), i64> = std::collections::HashMap::new();
        for t in g.idx.chunks_exact(3) {
            let v = [0, 1, 2].map(|i| rep[t[i] as usize]);
            if v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
                continue;
            }
            for i in 0..3 {
                let (a, b) = (v[i], v[(i + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { 1 << 20 };
            }
        }
        edges.values().filter(|&&n| n != 1 + (1 << 20)).count()
    }

    fn check_pieces(name: &str, g: &Geom, pieces: &[(Geom, Measure)]) {
        let v0 = volume(g);
        let mut vs = 0.0;
        for (i, (p, pm)) in pieces.iter().enumerate() {
            let tris = p.idx.len() / 3;
            assert_eq!(p.inner.len(), tris, "{name} piece {i}: one flag per triangle");
            let outer = p.inner.iter().take_while(|&&b| !b).count();
            assert!(outer < tris && p.inner[outer..].iter().all(|&b| b), "{name} piece {i}: caps, after the surface");
            assert_eq!(p.uv.len(), 2 * p.vertex_count(), "{name} piece {i}: a UV per vertex");
            assert_eq!(p.nrm.len(), p.pos.len());
            assert_eq!(open_edges(p, 1e-5), 0, "{name} piece {i} of {}: watertight", pieces.len());
            // cap normals: flat, unit, the triangle's own (counter-clockwise seen from outside)
            for t in outer..tris {
                let [a, b, c] = [0, 1, 2].map(|k| p.vertex(p.idx[3 * t + k] as usize));
                let (u, w) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
                let q = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
                let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                let nn = p.normal(p.idx[3 * t] as usize);
                if l > 1e-4 {
                    assert!((0..3).all(|k| (q[k] / l - nn[k]).abs() < 1e-3), "{name} piece {i}: cap normal {nn:?} vs {q:?}");
                }
            }
            assert!((pm.area - measure(&Geom { inner: vec![], idx: p.idx[..3 * outer].to_vec(), ..p.clone() }).area).abs() < 1e-9);
            vs += volume(p);
        }
        assert!((vs - v0).abs() < 1e-4 * v0, "{name}: volumes {vs} vs {v0}");
    }

    #[test]
    fn closed_chunks_break_into_closed_solids() {
        let meshes = [("cube", cube()), ("sphere", sphere()), ("torus", torus())];
        let mut runs = 0;
        for (name, g) in &meshes {
            assert_eq!(open_edges(g, 1e-5), 0, "{name} itself is closed");
            for (s, k) in [(1u32, 2usize), (2, 4), (3, 7), (4, 10), (5, 10), (6, 24)] {
                for blast in [[0.0f32, 0.0, 0.0], [0.3, 0.1, -0.2], [0.45, 0.0, 0.05]] {
                    let key = format!("{name}{s}");
                    let pieces = fracture(g, blast, k, true, &mut rng_for(s, &key));
                    let tag = format!("{name} seed {s} k {k} blast {blast:?}");
                    if pieces.len() < 2 {
                        continue;
                    }
                    check_pieces(&tag, g, &pieces);
                    // the surface is the shell fracture's, here bit for bit (no corner lies within float noise of a cut)
                    let shell = fracture(g, blast, k, false, &mut rng_for(s, &key));
                    assert_eq!(shell.len(), pieces.len(), "{tag}");
                    for ((a, am), (b, bm)) in pieces.iter().zip(&shell) {
                        assert!(b.inner.is_empty());
                        let n = b.idx.len();
                        assert_eq!((&a.idx[..n], &a.pos[..b.pos.len()], &a.nrm[..b.nrm.len()], &a.uv[..b.uv.len()]), (&b.idx[..], &b.pos[..], &b.nrm[..], &b.uv[..]), "{tag}");
                        assert_eq!((am.area, am.centroid, am.normal), (bm.area, bm.centroid, bm.normal));
                    }
                    // and the fragments break into closed solids again
                    let (big, _) = pieces.iter().max_by(|a, b| a.1.area.total_cmp(&b.1.area)).unwrap();
                    let again = fracture(big, blast, 5, true, &mut rng_for(s + 100, &key));
                    if again.len() > 1 {
                        check_pieces(&format!("{tag}, again"), big, &again);
                    }
                    runs += 1;
                }
            }
        }
        assert!(runs > 40, "{runs} runs");
    }

    #[test]
    fn open_chunks_get_no_caps() {
        let g = uv_grid(6);
        for closed in [false, true] {
            let pieces = fracture(&g, [0.5, 0.0, 0.5], 8, closed, &mut rng_for(3, "uv"));
            assert!(pieces.len() > 2);
            assert!(pieces.iter().all(|(p, _)| p.inner.is_empty() || !closed), "an open chunk fractured as open");
        }
        // half a sphere: open
        let mut half = sphere();
        let keep: Vec<u32> = half.idx.chunks_exact(3).filter(|t| t.iter().all(|&i| half.vertex(i as usize)[1] >= -1e-6)).flatten().copied().collect();
        half.idx = keep;
        let pieces = fracture(&half, [0.0, 0.5, 0.0], 6, false, &mut rng_for(1, "half"));
        assert!(pieces.len() > 2 && pieces.iter().all(|(p, _)| p.inner.is_empty() && p.uv.len() == 2 * p.vertex_count()));
        // a closed mesh turned inside out gets none either (they would be on the wrong side)
        let mut flipped = sphere();
        for t in flipped.idx.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
        let pieces = fracture(&flipped, [0.0, 0.5, 0.0], 6, true, &mut rng_for(1, "flip"));
        assert!(pieces.len() > 2 && pieces.iter().all(|(p, _)| p.inner.is_empty()));
    }

    #[test]
    fn capped_fracture_is_deterministic() {
        let g = torus();
        let run = || fracture(&g, [0.3, 0.1, -0.2], 10, true, &mut rng_for(9, "det"));
        let (a, b) = (run(), run());
        assert_eq!(a.len(), b.len());
        for ((x, _), (y, _)) in a.iter().zip(&b) {
            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!((bits(&x.pos), bits(&x.nrm), bits(&x.uv), &x.idx, &x.inner), (bits(&y.pos), bits(&y.nrm), bits(&y.uv), &y.idx, &y.inner));
        }
    }
}
