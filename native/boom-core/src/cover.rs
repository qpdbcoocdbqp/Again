//! Colliders hidden inside their rigid body (coveredHulls of fracture.js): their surface lies wholly within the body's
//! other colliders, so nothing can touch them from outside. Leaving them out of contacts makes a step cheaper.
use rapier3d::prelude::*;

const TOL: f32 = 0.002; // m
const STEP: f32 = 0.01; // m between samples on a face
const MAX_SPLIT: f32 = 32.0; // most samples along a face edge

/// A convex collider as planes (outward normal, offset), triangles and a box.
pub struct Solid {
    planes: Vec<(Vector, f32)>,
    tris: Vec<[Vector; 3]>,
    lo: Vector,
    hi: Vector,
}

/// None for a shape that is not a convex polyhedron (a degenerate collider neither covers nor is covered).
pub fn solid(shape: &dyn Shape) -> Option<Solid> {
    let p = shape.as_convex_polyhedron()?;
    let (mut planes, mut tris) = (vec![], vec![]);
    for f in p.faces() {
        let ids = &p.vertices_adj_to_face()[f.first_vertex_or_edge as usize..(f.first_vertex_or_edge + f.num_vertices_or_edges) as usize];
        let at = |k: usize| p.points()[ids[k] as usize];
        planes.push((f.normal, f.normal.dot(at(0))));
        tris.extend((1..ids.len() - 1).map(|k| [at(0), at(k), at(k + 1)]));
    }
    let (lo, hi) = p.points().iter().fold((Vector::splat(f32::INFINITY), Vector::splat(f32::NEG_INFINITY)), |(lo, hi), q| (lo.min(*q), hi.max(*q)));
    Some(Solid { planes, tris, lo, hi })
}

/// Whether every sample of `i`'s surface lies inside one of the solids `cover`.
fn is_covered(cols: &[Option<Solid>], i: usize, cover: &[usize]) -> bool {
    let Some(me) = &cols[i] else { return false };
    let near: Vec<&Solid> = cover.iter().filter(|&&j| j != i).filter_map(|&j| cols[j].as_ref())
        .filter(|o| (0..3).all(|k| me.lo[k] <= o.hi[k] + TOL && o.lo[k] <= me.hi[k] + TOL))
        .collect();
    !near.is_empty() && me.tris.iter().all(|t| {
        let edge = (t[1] - t[0]).length().max((t[2] - t[0]).length()).max((t[2] - t[1]).length());
        let n = (edge / STEP).ceil().clamp(1.0, MAX_SPLIT) as usize;
        (0..=n).all(|a| (0..=n - a).all(|b| {
            let (u, v) = (a as f32 / n as f32, b as f32 / n as f32);
            let x = t[0] * (1.0 - u - v) + t[1] * u + t[2] * v;
            near.iter().any(|o| o.planes.iter().all(|(normal, d)| normal.dot(x) - d <= TOL))
        }))
    })
}

/// For the colliders of one rigid body: which are covered by the others. Without `active`, greedy from the smallest,
/// and only colliders that stay in contacts count as cover (so two can never cover each other). With `active` (in
/// contacts now, after the body lost chunks) only the others are checked, largest first, against the active ones and
/// the ones that turn out bare: a returned `false` for an inactive one means it is bared.
pub fn covered(cols: &[Option<Solid>], active: Option<&[bool]>) -> Vec<bool> {
    let size = |i: usize| cols[i].as_ref().map_or(0.0, |s| (s.hi - s.lo).length());
    let mut solids: Vec<usize> = (0..cols.len()).filter(|&i| cols[i].is_some()).collect();
    let mut out = vec![false; cols.len()];
    match active {
        None => {
            solids.sort_by(|&a, &b| size(a).total_cmp(&size(b)).then(a.cmp(&b)));
            for &i in &solids {
                let cover: Vec<usize> = solids.iter().copied().filter(|&j| !out[j]).collect();
                out[i] = is_covered(cols, i, &cover);
            }
        }
        Some(active) => {
            let mut cover: Vec<usize> = solids.iter().copied().filter(|&i| active[i]).collect();
            let mut rest: Vec<usize> = solids.into_iter().filter(|&i| !active[i]).collect();
            rest.sort_by(|&a, &b| size(b).total_cmp(&size(a)).then(a.cmp(&b)));
            for i in rest {
                if is_covered(cols, i, &cover) {
                    out[i] = true;
                } else {
                    cover.push(i);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(half: f32, at: f32) -> Option<Solid> {
        let pts: Vec<Vector> = (0..8).map(|i| Vector::new(if i & 1 == 0 { -half } else { half } + at, if i & 2 == 0 { -half } else { half }, if i & 4 == 0 { -half } else { half })).collect();
        solid(SharedShape::convex_hull(&pts).unwrap().as_ref())
    }

    #[test]
    fn only_what_is_hidden_is_covered() {
        // a big cube, a small one inside it, one sticking out, and a twin of the big one (they must not hide each other)
        let cols = [cube(0.5, 0.0), cube(0.1, 0.0), cube(0.2, 0.45), cube(0.5, 0.0)];
        let c = covered(&cols, None);
        assert!(c[1] && !c[2], "{c:?}");
        assert!(c[0] != c[3], "exactly one of the twins stays: {c:?}");
    }

    #[test]
    fn losing_the_cover_bares_what_was_inside() {
        let cols = [cube(0.1, 0.0)]; // its big cube is gone
        assert_eq!(covered(&cols, Some(&[false])), vec![false]);
    }
}
