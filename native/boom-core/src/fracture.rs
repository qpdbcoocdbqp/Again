//! Port of the Voronoi shell fracture (fracture.js `fracture`) and the seeded RNG (rng.js).
use crate::geom::{measure, Geom, Measure};

/// Mulberry32, same stream as rng.js.
pub struct Rng(u32);

impl Rng {
    pub fn next(&mut self) -> f64 {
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
    for t in 0..nt {
        let (a, b, c) = (g.vertex(g.idx[3 * t] as usize), g.vertex(g.idx[3 * t + 1] as usize), g.vertex(g.idx[3 * t + 2] as usize));
        let u = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64, (b[2] - a[2]) as f64];
        let v = [(c[0] - a[0]) as f64, (c[1] - a[1]) as f64, (c[2] - a[2]) as f64];
        let q = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let area = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() / 2.0;
        let d: Vec<f64> = (0..3).map(|i| (a[i] + b[i] + c[i]) as f64 / 3.0 - blast[i] as f64).collect();
        acc += area / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + r0sq);
        cum[t] = acc;
    }
    let mut seeds: Vec<[f32; 3]> = Vec::new();
    for _ in 0..k {
        if acc <= 0.0 {
            break;
        }
        let u = rng.next() * acc;
        let t = cum.partition_point(|&x| x < u).min(nt - 1);
        let (a, b, c) = (g.vertex(g.idx[3 * t] as usize), g.vertex(g.idx[3 * t + 1] as usize), g.vertex(g.idx[3 * t + 2] as usize));
        let r1 = rng.next().sqrt();
        let r2 = rng.next();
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

/// Part of polygon `poly` inside Voronoi cell `c` (Sutherland-Hodgman against the bisector planes).
fn clip_to_cell(poly: &[V8], c: usize, seeds: &[[f32; 3]]) -> Vec<V8> {
    let sc = seeds[c];
    let sc2 = sc[0] * sc[0] + sc[1] * sc[1] + sc[2] * sc[2];
    let mut out = poly.to_vec();
    for (j, sj) in seeds.iter().enumerate() {
        if out.len() < 3 {
            break;
        }
        if j == c {
            continue;
        }
        let d = [sj[0] - sc[0], sj[1] - sc[1], sj[2] - sc[2]];
        let off = (sj[0] * sj[0] + sj[1] * sj[1] + sj[2] * sj[2] - sc2) / 2.0;
        let f = |v: &V8| v[0] * d[0] + v[1] * d[1] + v[2] * d[2] - off;
        let inp = std::mem::take(&mut out);
        for i in 0..inp.len() {
            let (cur, prev) = (inp[i], inp[(i + inp.len() - 1) % inp.len()]);
            let (fc, fp) = (f(&cur), f(&prev));
            if (fc <= 0.0) != (fp <= 0.0) {
                let t = fp / (fp - fc);
                out.push(std::array::from_fn(|k| prev[k] + (cur[k] - prev[k]) * t));
            }
            if fc <= 0.0 {
                out.push(cur);
            }
        }
    }
    if out.len() >= 3 { out } else { Vec::new() }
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

fn merged(gs: &[(Geom, Measure)]) -> (Geom, Measure) {
    let mut g = Geom::default();
    for (x, _) in gs {
        crate::asset::append(&mut g, x);
    }
    let m = measure(&g);
    (g, m)
}

/// Split `g` into up to `k` pieces around local point `blast`; shards under 2% of the area join the nearest large piece.
/// The pieces keep `g`'s UVs (interpolated where a triangle is cut) when it has them.
pub fn fracture(g: &Geom, blast: [f32; 3], k: usize, rng: &mut Rng) -> Vec<(Geom, Measure)> {
    let m = measure(g);
    let seeds = sample_seeds(g, blast, k, rng, &m);
    if seeds.len() < 2 {
        return vec![(g.clone(), m)];
    }
    let mut cells: Vec<Geom> = vec![Geom::default(); seeds.len()];
    let uv = g.has_uv();
    for t in g.idx.chunks_exact(3) {
        let tri: [V8; 3] = std::array::from_fn(|i| {
            let (p, n) = (g.vertex(t[i] as usize), g.normal(t[i] as usize));
            let (u, v) = if uv { (g.uv[2 * t[i] as usize], g.uv[2 * t[i] as usize + 1]) } else { (0.0, 0.0) };
            [p[0], p[1], p[2], n[0], n[1], n[2], u, v]
        });
        let cs: [usize; 3] = std::array::from_fn(|i| nearest(&seeds, &tri[i]));
        if cs[0] == cs[1] && cs[1] == cs[2] {
            for v in &tri {
                push_vert(&mut cells[cs[0]], v, uv);
            }
            continue;
        }
        for (c, cell) in cells.iter_mut().enumerate() {
            let poly = clip_to_cell(&tri, c, &seeds);
            for i in 1..poly.len().saturating_sub(1) {
                push_vert(cell, &poly[0], uv);
                push_vert(cell, &poly[i], uv);
                push_vert(cell, &poly[i + 1], uv);
            }
        }
    }
    let pieces: Vec<(Geom, Measure)> = cells.into_iter().filter(|c| !c.pos.is_empty()).map(|c| { let mm = measure(&c); (c, mm) }).collect();
    let (big, small): (Vec<_>, Vec<_>) = pieces.into_iter().partition(|(_, pm)| pm.area >= 0.02 * m.area);
    if big.is_empty() {
        return small;
    }
    if small.is_empty() {
        return big;
    }
    let mut groups: Vec<Vec<(Geom, Measure)>> = big.into_iter().map(|b| vec![b]).collect();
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
    groups.into_iter().map(|gs| if gs.len() == 1 { gs.into_iter().next().unwrap() } else { merged(&gs) }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulberry_matches_js() {
        // rng.js: mulberry32(1)() === 0.6270739405881613
        let mut r = Rng(1);
        assert_eq!(r.next(), 0.6270739405881613);
        assert_eq!(r.next(), 0.002735721180215478);
        assert_eq!(rng_for(42, "tv1").next(), 0.7306583072058856);  // rngFor(42, 'tv1')()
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
        let pieces = fracture(&g, [0.5, 0.0, 0.5], 8, &mut rng_for(3, "uv"));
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
        assert!(fracture(&plain, [0.5, 0.0, 0.5], 8, &mut rng_for(3, "uv")).iter().all(|(p, _)| p.uv.is_empty()));
    }
}
