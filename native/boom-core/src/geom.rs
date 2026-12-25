//! Pure geometry helpers (measure, hull points), first ported from the former web version's fracture.js.

/// Minimum collider thickness for thin shells (see fracture.js).
pub const MIN_COLLIDER_THICKNESS: f32 = 0.008;

/// Indexed triangle mesh: xyz per vertex, normals, 3 indices per triangle, and optionally texture coordinates.
#[derive(Default, Clone, Debug)]
pub struct Geom {
    pub pos: Vec<f32>,
    pub nrm: Vec<f32>,
    pub idx: Vec<u32>,
    /// glTF TEXCOORD (u, v) per vertex, or empty when the mesh has none.
    pub uv: Vec<f32>,
    /// One flag per triangle: true for a cap face, the inside of the solid that fracture.rs bared where a cut crossed a
    /// closed chunk (flat, its normal pointing out). Empty when no triangle is one. In a fragment the cap faces come
    /// after all the others. `measure` leaves them out: area, centroid and normal are those of the outer surface.
    pub inner: Vec<bool>,
}

impl Geom {
    pub fn vertex(&self, i: usize) -> [f32; 3] {
        [self.pos[3 * i], self.pos[3 * i + 1], self.pos[3 * i + 2]]
    }
    pub fn normal(&self, i: usize) -> [f32; 3] {
        [self.nrm[3 * i], self.nrm[3 * i + 1], self.nrm[3 * i + 2]]
    }
    pub fn has_uv(&self) -> bool {
        !self.uv.is_empty()
    }
    pub fn vertex_count(&self) -> usize {
        self.pos.len() / 3
    }
    /// Triangle `t` is a cap face (see `inner`).
    pub fn is_inner(&self, t: usize) -> bool {
        self.inner.get(t).copied().unwrap_or(false)
    }
}

#[derive(Clone, Debug)]
pub struct Measure {
    pub area: f32,
    pub centroid: [f32; 3],
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub radius: f32,
    pub normal: [f32; 3],
    pub planarity: f32,
}

/// Area, area-weighted centroid, bounding box, radius (half diagonal), mean normal and planarity. Area, centroid,
/// normal and planarity are of the outer surface (cap faces, `Geom::inner`, left out); the box is of every vertex.
pub fn measure(g: &Geom) -> Measure {
    let (mut area, mut c, mut n) = (0.0f32, [0.0f32; 3], [0.0f32; 3]);
    for (ti, t) in g.idx.chunks_exact(3).enumerate() {
        if g.is_inner(ti) {
            continue;
        }
        let (a, b, d) = (g.vertex(t[0] as usize), g.vertex(t[1] as usize), g.vertex(t[2] as usize));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
        let q = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let aa = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt() / 2.0;
        area += aa;
        for k in 0..3 {
            n[k] += q[k] / 2.0;
            c[k] += aa * (a[k] + b[k] + d[k]) / 3.0;
        }
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for i in 0..g.vertex_count() {
        let p = g.vertex(i);
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let centroid = if area > 0.0 { [c[0] / area, c[1] / area, c[2] / area] } else { [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0] };
    let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    Measure {
        area,
        centroid,
        lo,
        hi,
        radius: (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / 2.0,
        normal: if nl > 0.0 { [n[0] / nl, n[1] / nl, n[2] / nl] } else { [0.0, 1.0, 0.0] },
        planarity: if area > 0.0 { nl / area } else { 0.0 },
    }
}

const DIRS: [[f32; 3]; 13] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 0.], [1., -1., 0.], [1., 0., 1.], [1., 0., -1.], [0., 1., 1.],
    [0., 1., -1.], [1., 1., 1.], [1., 1., -1.], [1., -1., 1.], [-1., 1., 1.]];
const SAMPLES: usize = 40;

/// Points for a convex-hull collider: extreme vertices along 26 directions plus strided samples; a flat patch is
/// thickened by a copy `thickness` behind its surface. Same selection and order as fracture.js hullPoints.
pub fn hull_points(g: &Geom, m: &Measure, thickness: f32) -> Vec<[f32; 3]> {
    let n = g.vertex_count();
    let mut pick: Vec<usize> = Vec::new();
    let add = |i: usize, pick: &mut Vec<usize>| if !pick.contains(&i) { pick.push(i) };
    for d in DIRS {
        let (mut lo, mut hi, mut il, mut ih) = (f32::INFINITY, f32::NEG_INFINITY, 0, 0);
        for i in 0..n {
            let p = g.vertex(i);
            let s = p[0] * d[0] + p[1] * d[1] + p[2] * d[2];
            if s < lo { lo = s; il = i; }
            if s > hi { hi = s; ih = i; }
        }
        add(il, &mut pick);
        add(ih, &mut pick);
    }
    let stride = (n / SAMPLES).max(1);
    for i in (0..n).step_by(stride) {
        add(i, &mut pick);
    }
    let mut out: Vec<[f32; 3]> = pick.iter().map(|&i| g.vertex(i)).collect();
    if m.planarity > 0.3 {
        let o = [-m.normal[0] * thickness, -m.normal[1] * thickness, -m.normal[2] * thickness];
        let k = out.len();
        for i in 0..k {
            let p = out[i];
            out.push([p[0] + o[0], p[1] + o[1], p[2] + o[2]]);
        }
    }
    out
}
