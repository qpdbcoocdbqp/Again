//! Ray picking against the settled scene (view.js pick / pickInside) and the charge helpers that go with it.
//! Everything works in the frame of the piece that was hit: its mesh frame, which is also the frame `Charge.point` uses.
use crate::sim::{Charge, Sim};
use rapier3d::prelude::*;

/// Hits closer together than this along one ray count as the same surface.
const SAME_SURFACE: f32 = 0.002;
/// Depth of an inside charge when nothing lies behind the entry point: min(this, a quarter of the scene diagonal).
const FALLBACK_DEPTH: f32 = 0.05;

#[derive(Debug, Clone)]
pub struct Hit {
    pub object: String,
    pub chunk: String,
    pub body: usize,
    /// Distance along the ray.
    pub dist: f32,
    /// Piece frame: the point, and the surface normal on the side the ray came from.
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub world: [f32; 3],
    pub inside: bool,
}

impl Hit {
    /// The charge this hit would place.
    pub fn charge(&self, kind: &str, yld: f32) -> Charge {
        Charge { object: self.object.clone(), chunk: self.chunk.clone(), point: self.point, normal: self.normal,
            kind: kind.into(), yld, inside: self.inside }
    }
}

fn arr(v: Vector) -> [f32; 3] {
    [v.x, v.y, v.z]
}

/// Moller-Trumbore, both sides: distance along `d` to triangle (a, b, c), if the ray crosses it ahead of `o`.
fn ray_triangle(o: Vector, d: Vector, a: Vector, b: Vector, c: Vector) -> Option<f32> {
    let (e1, e2) = (b - a, c - a);
    let p = d.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    let s = o - a;
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = d.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 1e-6).then_some(t)
}

/// Whether the ray touches the box (slab test).
fn ray_box(o: Vector, d: Vector, lo: [f32; 3], hi: [f32; 3]) -> bool {
    let (mut t0, mut t1) = (0.0f32, f32::INFINITY);
    for k in 0..3 {
        if d[k].abs() < 1e-12 {
            if o[k] < lo[k] || o[k] > hi[k] {
                return false;
            }
            continue;
        }
        let (a, b) = ((lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]);
        t0 = t0.max(a.min(b));
        t1 = t1.min(a.max(b));
    }
    t0 <= t1
}

/// Distance to a sphere along the ray, if it is hit ahead of `o`.
pub fn ray_sphere(o: [f32; 3], d: [f32; 3], centre: [f32; 3], r: f32) -> Option<f32> {
    let (o, d, c) = (Vector::from_array(o), Vector::from_array(d), Vector::from_array(centre));
    let m = o - c;
    let b = m.dot(d);
    let disc = b * b - (m.dot(m) - r * r);
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t >= 0.0 { Some(t) } else { (-b + disc.sqrt() >= 0.0).then_some(0.0) }
}

impl Sim {
    /// Every triangle the ray crosses, nearest first. Only meaningful while aiming (pieces are the original chunks).
    pub fn ray_hits(&self, o: [f32; 3], d: [f32; 3]) -> Vec<Hit> {
        let (o, d) = (Vector::from_array(o), Vector::from_array(d).normalize());
        let mut hits = vec![];
        for pc in self.pieces.values() {
            let w = &self.bodies[pc.body];
            let pose = *self.world.bodies[w.rb].position();
            let (lo_o, lo_d) = (pose.inverse_transform_point(o), pose.rotation.inverse() * d);
            if !ray_box(lo_o, lo_d, pc.m.lo, pc.m.hi) {
                continue;
            }
            let g = &pc.geom;
            let obj = &self.objects[pc.object].0;
            for t in g.idx.chunks_exact(3) {
                let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vector::from_array(g.vertex(i as usize)));
                let Some(dist) = ray_triangle(lo_o, lo_d, a, b, c) else { continue };
                let mut n = (b - a).cross(c - a).normalize_or_zero();
                if n.dot(lo_d) > 0.0 {
                    n = -n; // double-sided shells: the side facing the viewer
                }
                let p = lo_o + lo_d * dist;
                hits.push(Hit { object: obj.clone(), chunk: pc.chunk.clone(), body: pc.body, dist, point: arr(p), normal: arr(n),
                    world: arr(o + d * dist), inside: false });
            }
        }
        hits.sort_by(|a, b| a.dist.total_cmp(&b.dist).then_with(|| (&a.object, &a.chunk).cmp(&(&b.object, &b.chunk))));
        hits
    }

    /// The surface under the ray (a charge on the surface goes here).
    pub fn pick(&self, o: [f32; 3], d: [f32; 3]) -> Option<Hit> {
        self.ray_hits(o, d).into_iter().next()
    }

    /// Charge point inside the object: halfway between the entry hit and the next surface farther along the ray, or a
    /// small depth if there is none. Anchored on the entry piece; `normal` is the reversed ray direction (a shaped
    /// charge fires along the view ray).
    pub fn pick_inside(&self, o: [f32; 3], d: [f32; 3]) -> Option<Hit> {
        let hits = self.ray_hits(o, d);
        let first = hits.first()?;
        let depth = match hits.iter().find(|h| h.dist > first.dist + SAME_SURFACE) {
            Some(next) => (next.dist - first.dist) / 2.0,
            None => FALLBACK_DEPTH.min(self.bounds_diagonal() / 4.0),
        };
        let (o, d) = (Vector::from_array(o), Vector::from_array(d).normalize());
        let world = o + d * (first.dist + depth);
        let pose = *self.world.bodies[self.bodies[first.body].rb].position();
        let local = pose.inverse_transform_point(world);
        let normal = pose.rotation.inverse() * -d;
        Some(Hit { point: arr(local), normal: arr(normal), world: arr(world), dist: first.dist + depth, inside: true, ..first.clone() })
    }

    /// Diagonal of the box around every piece (world frame).
    pub fn bounds_diagonal(&self) -> f32 {
        let (mut lo, mut hi) = (Vector::splat(f32::INFINITY), Vector::splat(f32::NEG_INFINITY));
        for pc in self.pieces.values() {
            let pose = *self.world.bodies[self.bodies[pc.body].rb].position();
            for i in 0..8 {
                let c = |k: usize| if i >> k & 1 == 1 { pc.m.hi[k] } else { pc.m.lo[k] };
                let p = pose.transform_point(Vector::new(c(0), c(1), c(2)));
                lo = lo.min(p);
                hi = hi.max(p);
            }
        }
        if lo.x > hi.x { 0.0 } else { (hi - lo).length() }
    }

    /// World position of a charge (its piece's body pose applied to the charge point); None if the piece is gone.
    pub fn charge_world(&self, c: &Charge) -> Option<[f32; 3]> {
        let id = format!("{}/{}", c.object, c.chunk);
        let pc = self.pieces.values().find(|p| p.id == id)?;
        let pose = *self.world.bodies[self.bodies[pc.body].rb].position();
        Some(arr(pose.transform_point(Vector::from_array(c.point))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset::Asset;
    use crate::sim::{Phase, Scene};
    use std::collections::HashMap;
    use std::path::PathBuf;

    fn setup(scene: &str) -> Sim {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(root.join("scenes").join(scene)).unwrap();
        let scene: Scene = serde_json::from_str(&text).unwrap();
        let mut assets = HashMap::new();
        for o in &scene.objects {
            assets.entry(o.asset.clone()).or_insert_with(|| Asset::load(&root.join("../../data").join(&o.asset)).unwrap());
        }
        Sim::new(&scene, &assets)
    }

    fn above(sim: &Sim) -> ([f32; 3], [f32; 3]) {
        let w = sim.charge_world(&sim.charge_at(&sim.objects[0].0, &first_chunk(sim), "blast", 0.5)).unwrap();
        ([w[0], w[1] + 3.0, w[2]], [0.0, -1.0, 0.0])
    }

    fn first_chunk(sim: &Sim) -> String {
        let mut v: Vec<_> = sim.pieces.values().filter(|p| p.object == 0).map(|p| p.chunk.clone()).collect();
        v.sort();
        v.swap_remove(0)
    }

    #[test]
    fn surface_hit_is_the_nearest_and_faces_the_viewer() {
        let sim = setup("stack4.json");
        let (o, d) = above(&sim);
        let hits = sim.ray_hits(o, d);
        assert!(!hits.is_empty(), "a ray straight down onto an object must hit it");
        assert!(hits.windows(2).all(|w| w[0].dist <= w[1].dist));
        let h = sim.pick(o, d).unwrap();
        assert_eq!(h.dist, hits[0].dist);
        assert!((h.world[1] - (o[1] - h.dist)).abs() < 1e-4);
        let pose = *sim.world.bodies[sim.bodies[h.body].rb].position();
        let n = pose.rotation * Vector::from_array(h.normal);
        assert!(n.dot(Vector::from_array(d)) <= 0.0, "normal must face the ray origin");
    }

    #[test]
    fn inside_point_lies_between_the_surfaces() {
        let sim = setup("stack4.json");
        let (o, d) = above(&sim);
        let hits = sim.ray_hits(o, d);
        let first = hits[0].dist;
        let h = sim.pick_inside(o, d).unwrap();
        assert!(h.inside && h.dist > first);
        if let Some(next) = hits.iter().find(|x| x.dist > first + SAME_SURFACE) {
            assert!((h.dist - (first + next.dist) / 2.0).abs() < 1e-5);
        } else {
            assert!(h.dist - first <= FALLBACK_DEPTH + 1e-6);
        }
        // the stored local point maps back to the world point, and the normal is the reversed ray in the piece frame
        let c = h.charge("shaped", 1.0);
        let w = sim.charge_world(&c).unwrap();
        assert!((0..3).all(|k| (w[k] - h.world[k]).abs() < 1e-4), "{w:?} vs {:?}", h.world);
    }

    #[test]
    fn a_miss_picks_nothing() {
        let sim = setup("stack4.json");
        assert!(sim.pick([0.0, 50.0, 0.0], [0.0, 1.0, 0.0]).is_none());
        assert!(sim.pick_inside([0.0, 50.0, 0.0], [0.0, 1.0, 0.0]).is_none());
    }

    #[test]
    fn picked_charges_detonate() {
        let sim = setup("stack4.json");
        let (o, d) = above(&sim);
        let mut a = sim.snapshot();
        let ch = vec![sim.pick(o, d).unwrap().charge("blast", 0.5), sim.pick_inside(o, d).unwrap().charge("shaped", 0.5)];
        a.detonate(&ch);
        assert_eq!(a.phase, Phase::Live);
        assert!(a.alive_bodies() > 1);
    }

    #[test]
    fn sphere_test() {
        assert_eq!(ray_sphere([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 1.0), Some(4.0));
        assert_eq!(ray_sphere([0.0, 2.0, -5.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 1.0), None);
        assert_eq!(ray_sphere([0.0, 0.0, 5.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 1.0), None);
    }
}
