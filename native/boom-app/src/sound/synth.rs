//! Sound synthesis: every sound is computed into a mono f32 buffer at RATE (no audio files).
use super::*;

/// splitmix64
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn unit(&mut self) -> f32 {
        unit(self.next())
    }

    pub(crate) fn noise(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }
}

/// 0..1 from the top 24 bits.
pub(crate) fn unit(x: u64) -> f32 {
    (x >> 40) as f32 / (1u64 << 24) as f32
}

pub fn hash(a: u64, b: u64) -> u64 {
    Rng::new(a.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ b.rotate_left(29)).next()
}

/// One-pole low-pass; `x - run(x)` is the matching high-pass.
pub(crate) struct Lp {
    a: f32,
    y: f32,
}

impl Lp {
    pub(crate) fn new(fc: f32) -> Lp {
        Lp { a: 1.0 - (-TAU * fc / RATE as f32).exp(), y: 0.0 }
    }

    pub(crate) fn run(&mut self, x: f32) -> f32 {
        self.y += self.a * (x - self.y);
        self.y
    }
}

/// Biquad band-pass (RBJ, 0 dB peak).
pub(crate) struct Bp {
    b0: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Bp {
    pub(crate) fn new(fc: f32, q: f32) -> Bp {
        let w0 = TAU * fc.min(RATE as f32 * 0.45) / RATE as f32;
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Bp { b0: alpha / a0, b2: -alpha / a0, a1: -2.0 * w0.cos() / a0, a2: (1.0 - alpha) / a0, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }

    pub(crate) fn run(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        (self.x2, self.x1, self.y2, self.y1) = (self.x1, x, self.y1, y);
        y
    }
}

/// TPT state-variable filter (Simper): stays stable while its cutoff moves.
pub(crate) struct Svf {
    ic1: f32,
    ic2: f32,
}

impl Svf {
    pub(crate) fn new() -> Svf {
        Svf { ic1: 0.0, ic2: 0.0 }
    }

    /// (low, band, high) of `x` at cutoff `fc` with resonance `q`.
    pub(crate) fn run(&mut self, x: f32, fc: f32, q: f32) -> (f32, f32, f32) {
        let g = (PI * fc.clamp(10.0, RATE as f32 * 0.45) / RATE as f32).tan();
        let k = 1.0 / q;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let (a2, v3) = (g * a1, x - self.ic2);
        let v1 = a1 * self.ic1 + a2 * v3;
        let v2 = self.ic2 + a2 * self.ic1 + g * a2 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, v1, x - k * v1 - v2)
    }
}

/// Smooth random wobble in -1..1: cosine-interpolated values every `step` seconds (turbulence of a fireball).
pub(crate) struct Wobble {
    step: usize,
    a: f32,
    b: f32,
}

impl Wobble {
    pub(crate) fn new(step: f32, rng: &mut Rng) -> Wobble {
        Wobble { step: samples(step).max(1), a: rng.noise(), b: rng.noise() }
    }

    pub(crate) fn at(&mut self, i: usize, rng: &mut Rng) -> f32 {
        if i.is_multiple_of(self.step) && i > 0 {
            (self.a, self.b) = (self.b, rng.noise());
        }
        let f = (i % self.step) as f32 / self.step as f32;
        self.a + (self.b - self.a) * 0.5 * (1.0 - (PI * f).cos())
    }
}

pub(crate) fn peak(buf: &[f32]) -> f32 {
    buf.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

/// Scale to a peak of 1 (silence stays silence).
pub(crate) fn unit_peak(mut buf: Vec<f32>) -> Vec<f32> {
    let m = peak(&buf);
    if m > 0.0 {
        buf.iter_mut().for_each(|x| *x /= m);
    }
    buf
}

/// out += gain * layer
pub(crate) fn mix(out: &mut [f32], layer: &[f32], gain: f32) {
    out.iter_mut().zip(layer).for_each(|(o, l)| *o += gain * l);
}

/// Soft saturation of a unit-peak buffer: denser, punchier, still within -1..1.
pub(crate) fn saturate(buf: &mut [f32], drive: f32) {
    let m = peak(buf).max(1e-9);
    let norm = drive.tanh();
    buf.iter_mut().for_each(|x| *x = (drive * *x / m).tanh() / norm);
}

/// The room, about 12 x 12 x 4 m: early reflections off floor, ceiling and walls (lowpassed at `lp` Hz), then an
/// 8-line feedback delay network (Householder mixing, highs damped in the loop) with the given RT60, `late` of it.
/// Adds `wet` of it all to `buf`.
#[allow(clippy::needless_range_loop, reason = "eight delay lines advanced in lock step")]
pub(crate) fn room(buf: &mut [f32], wet: f32, rt60: f32, lp: f32, late_gain: f32) {
    const TAPS: [(f32, f32); 8] = [(0.0031, 0.62), (0.0079, 0.48), (0.0117, 0.42), (0.0173, 0.36), (0.0239, 0.30), (0.0298, 0.26),
        (0.0361, 0.22), (0.0437, 0.18)];
    const LINES: [usize; 8] = [1297, 1571, 1823, 2089, 2381, 2621, 2903, 3167];
    let n = buf.len();
    let mut early = vec![0.0f32; n];
    for (d, g) in TAPS {
        let k = samples(d);
        let mut wall = Lp::new(lp); // walls absorb some highs
        for i in k..n {
            early[i] += g * wall.run(buf[i - k]);
        }
    }
    let gains = LINES.map(|l| 10f32.powf(-3.0 * l as f32 / (RATE as f32 * rt60)));
    let a = 1.0 - (-TAU * lp * (5.0 / 6.0) / RATE as f32).exp();
    let mut lines: Vec<Vec<f32>> = LINES.iter().map(|&l| vec![0.0; l]).collect();
    let (mut pos, mut damp) = ([0usize; 8], [0.0f32; 8]);
    for i in 0..n {
        let mut y = [0.0f32; 8];
        for j in 0..8 {
            y[j] = lines[j][pos[j]];
        }
        let sum = y.iter().sum::<f32>() * 0.25; // Householder: y - (2 / N) sum
        let input = 0.3 * buf[i] + 0.7 * early[i];
        let mut late = 0.0;
        for j in 0..8 {
            late += if j % 2 == 0 { y[j] } else { -y[j] };
            let fb = (y[j] - sum) * gains[j];
            damp[j] += a * (fb - damp[j]);
            lines[j][pos[j]] = if j % 2 == 0 { input } else { -input } * 0.5 + damp[j];
            pos[j] = (pos[j] + 1) % LINES[j];
        }
        buf[i] += wet * (early[i] + late_gain * late);
    }
}

/// Remove DC, fade the last `fade` seconds to exact silence, scale the peak to `peak`.
pub(crate) fn finish(buf: &mut [f32], peak_to: f32, fade: f32) {
    let mut dc = Lp::new(20.0);
    for x in buf.iter_mut() {
        *x -= dc.run(*x);
    }
    let n = buf.len();
    let k = ((fade * RATE as f32) as usize).clamp(1, n.max(1));
    for i in 0..k.min(n) {
        buf[n - k + i] *= 0.5 * (1.0 + (PI * (i + 1) as f32 / k as f32).cos());
    }
    let m = peak(buf);
    if m > 0.0 {
        let s = peak_to / m;
        buf.iter_mut().for_each(|x| *x *= s);
    }
}

pub(crate) fn samples(dur: f32) -> usize {
    (dur * RATE as f32) as usize
}

/// A Friedlander pulse: the pressure of a blast wave passing, an instant rise to 1, a fall through zero at `t_pos`
/// and a shallow negative phase (the N-wave heard up close).
pub(crate) fn friedlander(t: f32, t_pos: f32) -> f32 {
    if t < 0.0 { 0.0 } else { (1.0 - t / t_pos) * (-1.8 * t / t_pos).exp() }
}

/// Parallel ("New York") compression: adds `amount` of a hard-compressed copy (ratio 4 above -20 dB, 2 ms attack,
/// 100 ms release, scaled back to the input's peak), which raises the quieter parts of the body: density.
pub(crate) fn parallel_compress(buf: &mut [f32], amount: f32) {
    let m = peak(buf).max(1e-9);
    let thr = 0.1 * m;
    let (att, rel) = (1.0 - (-1.0 / (0.002 * RATE as f32)).exp(), 1.0 - (-1.0 / (0.1 * RATE as f32)).exp());
    let mut lev = 0.0f32;
    let squashed: Vec<f32> = buf
        .iter()
        .map(|&x| {
            let a = x.abs();
            lev += if a > lev { att } else { rel } * (a - lev);
            x * if lev > thr { (thr / lev).powf(0.75) } else { 1.0 }
        })
        .collect();
    let squashed = unit_peak(squashed);
    mix(buf, &squashed, amount * m);
}

/// Presence: a broad lift around 3.5 kHz.
pub(crate) fn presence(buf: &mut [f32]) {
    let mut f = Svf::new();
    for x in buf.iter_mut() {
        let (_, band, _) = f.run(*x, 3500.0, 0.8);
        *x += 0.3 * band;
    }
}

/// The explosion, layered the way recorded blasts are (Farnell, Designing Sound, practical 31: shock wave, fireball,
/// blast noise; game-audio layering: transient, body, low end, debris, room), heard close by in a room:
/// - a shock, the N-wave heard up close (Friedlander pulse: instant rise, positive phase a fraction of a millisecond);
/// - a crack, broadband noise highpassed near 1.5 kHz, rising in 0.1 ms and gone in some 30 ms: the snap that tells a
///   charge from a thump; it and the shock go on top of the body so the onset stays the loudest moment;
/// - a sub thump, the pressure wave as a kick: a few cycles dropping from about 160 to 50 Hz with noise in them;
/// - a low-mid body (80 - 400 Hz noise), full within 10 ms and held for 100 - 240 ms: the boom that hits the chest;
/// - a roar, noise whose lowpass opens near 10 kHz and sweeps down as it holds and dies (turbulent, never a clean
///   envelope), debris grains, and a darker fireball rumble that carries the tail;
/// - the low band saturated hard on its own, so its weight is heard as 150 - 500 Hz harmonics on small speakers; the
///   bright band saturated gently; parallel compression on the sum for density; a 2 - 5 kHz presence lift; then a
///   bright, short room.
///
/// Scales go with the cube root of the yield (blast scaling): bigger has more and longer body and is darker and lower
/// in the tail, while every size keeps the crack; shaped charges are sharpest (shorter shock, brighter crack and roar,
/// less body). Tuned against CC0 recordings (firecrackers indoors and out, 4 kg TNT, dynamite): peak within a
/// millisecond of the onset, the level 50 - 250 ms in within 10 dB of it, -40 dB after 0.5 - 1.3 s indoors.
pub fn explosion(b: Blast) -> Vec<f32> {
    let c = b.rel().cbrt(); // 0.46 (0.05) .. 2.5 (8 full charges)
    let s = b.shaped.clamp(0.0, 1.0);
    let mut rng = Rng::new(hash((b.yld * 1000.0) as u64, (s * 100.0) as u64));
    let dur = (1.5 + 0.7 * c).min(4.0);
    let n = samples(dur);
    // 1. shock: positive phase 0.3 - 0.6 ms
    let t_pos = 0.0004 * c.sqrt() * (1.0 - 0.4 * s);
    let shock: Vec<f32> = (0..samples(12.0 * t_pos).min(n)).map(|i| friedlander(i as f32 / RATE as f32, t_pos)).collect();
    // 2. crack: a 0.6 ms spike, then a 7 - 19 ms tail
    let crack_tau = (0.004 + 0.006 * c) * (1.0 - 0.3 * s);
    let crack_hp = 1500.0 * (1.0 + 0.5 * s) / c.powf(0.2);
    let (mut hp1, mut hp2) = (Svf::new(), Svf::new());
    let crack: Vec<f32> = (0..samples(8.0 * crack_tau).min(n))
        .map(|i| {
            let t = i as f32 / RATE as f32;
            let (_, _, h) = hp1.run(rng.noise(), crack_hp, 0.7);
            let (_, _, h) = hp2.run(h, crack_hp, 0.7);
            h * (1.0 - (-t / 0.0001).exp()) * (0.6 * (-t / 0.0006).exp() + 0.4 * (-t / crack_tau).exp())
        })
        .collect();
    // 3. sub thump (a few cycles dropping from about 160 to 50 Hz, with noise in them, 50 - 110 ms decay) and
    // 4. low-mid body (80 - 400 Hz noise, full within 10 ms, held for 100 - 240 ms, less when shaped)
    let thump_tau = (0.03 + 0.03 * c) * (1.0 - 0.3 * s);
    let body_hold = (0.06 + 0.07 * c).min(0.25) * (1.0 - 0.4 * s);
    let body_tau = (0.06 + 0.08 * c) * (1.0 - 0.3 * s);
    let (f_top, f_bot) = (160.0 / c.powf(0.2), 50.0 / c.powf(0.2));
    let (mut sub_bp, mut b1, mut b2, mut b_hp) = (Svf::new(), Svf::new(), Svf::new(), Svf::new());
    let mut wob_body = Wobble::new(0.02, &mut rng);
    let (mut thump, mut body) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut ph = 0.0f32;
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let f = f_bot + (f_top - f_bot) * (-t / 0.025).exp();
        ph += TAU * f / RATE as f32;
        let (_, nb, _) = sub_bp.run(rng.noise(), f, 1.5);
        let env = (1.0 - (-t / 0.001).exp()) * (-t / thump_tau).exp();
        thump[i] = (ph.sin() + 1.5 * nb) * env;
        let (l, _, _) = b1.run(rng.noise(), 400.0 / c.powf(0.15), 0.7);
        let (l, _, _) = b2.run(l, 400.0 / c.powf(0.15), 0.7);
        let (_, _, l) = b_hp.run(l, 80.0, 0.7);
        let env = (1.0 - (-t / 0.005).exp()) * if t < body_hold { 1.0 } else { (-(t - body_hold) / body_tau).exp() };
        body[i] = l * env * (1.0 + 0.35 * wob_body.at(i, &mut rng));
    }
    // 5. roar (lowpass from about 10 kHz down to 250 - 1300 Hz in 60 - 160 ms) and 6. fireball rumble (swells in
    // over 20 - 50 ms, carries the tail)
    let hold = (0.015 + 0.06 * c * c) * (1.0 - 0.4 * s);
    let tau = (0.06 + 0.10 * c.powf(1.5)) * (1.0 - 0.35 * s);
    let f_hi = 10000.0 * (1.0 + 0.2 * s);
    let f_lo = (900.0 / c.powf(0.6)).clamp(250.0, 2000.0) * (1.0 + 0.5 * s);
    let sweep = 0.035 + 0.05 * c;
    let (mut roar_f, mut roar_hp, mut low1, mut low2, mut low_hp) = (Svf::new(), Svf::new(), Svf::new(), Svf::new(), Svf::new());
    let (mut wob, mut wob_low) = (Wobble::new(0.03, &mut rng), Wobble::new(0.05, &mut rng));
    let mut roar = vec![0.0f32; n];
    let mut low = vec![0.0f32; n];
    let low_rise = 0.03 * c.sqrt();
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let attack = 1.0 - (-t / 0.002).exp();
        let env = attack * if t < hold { 1.0 } else { (-(t - hold) / tau).exp() };
        let fc = f_lo + (f_hi - f_lo) * (-t / sweep).exp();
        let (lp, _, _) = roar_f.run(rng.noise(), fc, 0.75);
        let (_, _, lp) = roar_hp.run(lp, 140.0, 0.7);
        roar[i] = lp * (f_hi / fc).powf(0.15) * env * (1.0 + 0.5 * wob.at(i, &mut rng)).max(0.15);
        let fl = 120.0 / c.powf(0.2);
        let (l1, _, _) = low1.run(rng.noise(), fl, 0.8);
        let (l2, _, _) = low2.run(l1, fl, 0.8);
        let (_, _, l2) = low_hp.run(l2, 45.0, 0.7);
        let env_low = (1.0 - (-t / low_rise).exp()).powi(2) * (-t / (0.08 + 0.14 * c)).exp();
        low[i] = l2 * env_low * (1.0 + 0.4 * wob_low.at(i, &mut rng));
    }
    // 7. debris: short band-passed grains, dense at first, then sparse
    let mut debris = vec![0.0f32; n];
    let mut t = 0.008f32;
    loop {
        let rate = 320.0 * c * (-t / 0.45).exp() + 4.0;
        t += -(1.0 - rng.unit()).max(1e-6).ln() / rate;
        if t > 0.35 + 0.35 * c {
            break;
        }
        let (i0, len) = (samples(t), samples(0.002 + 0.010 * rng.unit()));
        let f = 1200.0 / c.powf(0.3) * 8.0f32.powf(rng.unit());
        let amp = rng.unit().powi(3) * (-t / 0.25).exp();
        let mut bp = Bp::new(f, 2.0 + 4.0 * rng.unit());
        for k in 0..len.min(n.saturating_sub(i0)) {
            debris[i0 + k] += amp * bp.run(rng.noise()) * (-(k as f32) / (len as f32 * 0.3)).exp();
        }
    }
    let (shock, crack, roar, low, debris) = (unit_peak(shock), unit_peak(crack), unit_peak(roar), unit_peak(low), unit_peak(debris));
    let (thump, body) = (unit_peak(thump), unit_peak(body));
    // the low band, saturated on its own: harmonics carry its weight to small speakers
    let mut lows = vec![0.0f32; n];
    mix(&mut lows, &thump, (0.4 + 0.1 * c.min(2.5)) * (1.0 - 0.3 * s));
    mix(&mut lows, &body, (0.2 + 0.4 * c.min(2.5)) * (1.0 - 0.4 * s));
    mix(&mut lows, &low, (0.15 + 0.2 * c.min(2.5)) * (1.0 - 0.5 * s));
    saturate(&mut lows, 2.5 + 0.5 * c);
    let mut tame = Svf::new();
    lows.iter_mut().for_each(|x| *x = tame.run(*x, 1800.0, 0.7).0);
    // the bright band
    let mut out = vec![0.0f32; n];
    mix(&mut out, &roar, 0.7 + 0.1 * s);
    mix(&mut out, &debris, 0.15);
    mix(&mut out, &crack, 0.2); // some of the crack through the saturation, for grit
    saturate(&mut out, 1.4 + 0.5 * c);
    mix(&mut out, &unit_peak(lows), (0.3 + 0.45 * c.min(2.0)) * (1.0 - 0.4 * s));
    parallel_compress(&mut out, 0.8);
    presence(&mut out);
    room(&mut out, 0.4, 0.6, 11000.0, 0.25);
    // the body, room and all, limited: dense, and never above 1
    saturate(&mut out, 2.9 + 0.8 * c);
    out.iter_mut().for_each(|x| *x *= 0.8);
    // the crack and shock go on top of it (with their own room), so the onset stays sharp and the loudest
    let mut onset = vec![0.0f32; samples(0.5).min(n)];
    let grow = 0.85 + 0.12 * c; // a bigger charge has a bigger crack, over its bigger body
    mix(&mut onset, &crack, 0.9 * grow * (1.0 + 0.2 * s));
    mix(&mut onset, &shock, 1.2 * grow * (1.0 + 0.3 * s));
    presence(&mut onset);
    room(&mut onset, 0.4, 0.6, 11000.0, 0.25);
    mix(&mut out, &onset, 1.0);
    finish(&mut out, 0.95, 0.25 * dur);
    out
}

/// Adds ringing modes (frequency Hz, decay s, amplitude) struck at `t0`, by a rotating phasor per mode.
pub(crate) fn add_modes(out: &mut [f32], t0: f32, modes: &[(f32, f32, f32)], rng: &mut Rng) {
    let start = samples(t0);
    for &(f, decay, amp) in modes.iter().filter(|m| m.0 < RATE as f32 * 0.45) {
        let (w, r) = (TAU * f / RATE as f32, (-1.0 / (decay * RATE as f32)).exp());
        let (cw, sw) = (w.cos(), w.sin());
        let ph = rng.unit() * TAU;
        let (mut re, mut im) = (ph.cos() * amp, ph.sin() * amp);
        let len = samples(decay * 7.0);
        for o in out.iter_mut().skip(start).take(len) {
            *o += im;
            (re, im) = ((re * cw - im * sw) * r, (re * sw + im * cw) * r);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Pass {
    Low,
    Band,
    High,
}

/// Adds a burst of filtered noise at `t0`: exponential decay `decay` s.
#[allow(clippy::too_many_arguments, reason = "the burst's whole recipe")]
pub(crate) fn add_burst(out: &mut [f32], t0: f32, decay: f32, band: Pass, fc: f32, q: f32, amp: f32, rng: &mut Rng) {
    let mut f = Svf::new();
    let start = samples(t0);
    let len = samples(decay * 7.0);
    for (k, o) in out.iter_mut().skip(start).take(len).enumerate() {
        let (l, b, h) = f.run(rng.noise(), fc, q);
        let x = match band { Pass::Low => l, Pass::Band => b, Pass::High => h };
        *o += amp * x * (-(k as f32) / (decay * RATE as f32)).exp() * (k as f32 / 20.0).min(1.0);
    }
}

pub(crate) fn log_uniform(rng: &mut Rng, lo: f32, hi: f32) -> f32 {
    lo * (hi / lo).powf(rng.unit())
}

/// Inharmonic modes of a struck plate or shell: `n` from `f0`, spaced by k^`spread`, higher ones decaying faster.
pub(crate) fn shell_modes(rng: &mut Rng, n: usize, f0: f32, stretch: f32, spread: f32, decay0: f32, damp: f32) -> Vec<(f32, f32, f32)> {
    (0..n).map(|k| {
        let f = f0 * (1.0 + stretch * (k as f32).powf(spread)) * (1.0 + 0.04 * rng.noise());
        let d = decay0 * (f0 / f).powf(damp) * (1.0 + 0.25 * rng.noise());
        let a = (0.35 + 0.65 * rng.unit()) / (1.0 + 0.1 * k as f32);
        (f, d, a)
    }).collect()
}

/// One recording of a hit on `m`; variants differ in pitch, modes and bounces. Modal synthesis struck by a noise
/// burst, as recorded hits are: metal rings with many inharmonic partials up to 10 kHz and rattles, glass cracks and
/// tinkles with short high shards, plastic clicks bright and dies fast, wood knocks, rubber and soft things thud.
pub fn impact(m: Material, variant: usize) -> Vec<f32> {
    let mut rng = Rng::new(hash(m as u64 + 1, variant as u64));
    let v = variant as f32 / (VARIANTS - 1) as f32; // 0..1
    let (dur, wet) = match m {
        Material::Metal => (1.0, 0.16),
        Material::Glass => (0.7, 0.14),
        Material::Plastic | Material::Wood => (0.45, 0.12),
        Material::Rubber | Material::Soft => (0.35, 0.1),
    };
    let mut out = vec![0.0f32; samples(dur)];
    match m {
        Material::Metal => {
            let f0 = 1100.0 * (1.0 + 0.7 * v) * (1.0 + 0.05 * rng.noise());
            // each mode with a slightly detuned twin (a shell's mode pairs), so the ring beats instead of a clean decay
            let modes: Vec<(f32, f32, f32)> = shell_modes(&mut rng, 16, f0, 0.35, 1.35, 0.13, 0.0).into_iter().filter(|m| m.0 < 11000.0)
                .flat_map(|(f, d, a)| [(f, d, 0.1 * a), (f * (1.0 + 0.002 + 0.006 * unit(hash(f.to_bits() as u64, 7))), d * 0.8, 0.06 * a)]).collect();
            add_burst(&mut out, 0.0, 0.0015, Pass::High, 2500.0, 0.7, 1.0, &mut rng);
            add_burst(&mut out, 0.0, 0.018, Pass::Band, 4500.0, 0.8, 1.2, &mut rng); // the clang
            add_modes(&mut out, 0.0, &modes, &mut rng);
            // it bounces: re-strikes closer and closer together, each quieter, exciting the modes differently
            let (mut t, mut gap, mut g) = (0.0f32, 0.05 + 0.08 * rng.unit(), 0.6f32);
            for _ in 0..2 + variant % 3 {
                t += gap;
                gap *= 0.55 + 0.2 * rng.unit();
                g *= 0.45 + 0.25 * rng.unit();
                let again: Vec<(f32, f32, f32)> = modes.iter().map(|&(f, d, a)| (f, d * 0.7, a * g * rng.unit())).collect();
                add_burst(&mut out, t, 0.0012, Pass::High, 2500.0, 0.7, g, &mut rng);
                add_burst(&mut out, t, 0.012, Pass::Band, 4500.0, 0.8, 1.2 * g, &mut rng);
                add_modes(&mut out, t, &again, &mut rng);
            }
            out = unit_peak(out);
            saturate(&mut out, 1.3);
        }
        Material::Glass => {
            add_burst(&mut out, 0.0, 0.006, Pass::High, 900.0, 0.7, 4.0, &mut rng);
            add_burst(&mut out, 0.0, 0.01, Pass::Band, 800.0, 1.0, 12.0, &mut rng); // the thunk of the hit itself
            let modes: Vec<(f32, f32, f32)> = (0..10).map(|_| {
                let f = log_uniform(&mut rng, 1600.0, 10000.0) * (1.0 + 0.15 * (v - 0.5));
                (f, 0.12 * (1600.0 / f).powf(0.6) * (0.6 + 0.8 * rng.unit()), 0.1 + 0.25 * rng.unit())
            }).collect();
            add_modes(&mut out, 0.0, &modes, &mut rng);
            // shards: tiny high pings scattered after the break
            let mut t = 0.003f32;
            for _ in 0..12 + 3 * variant {
                t += -(1.0 - rng.unit()).max(1e-6).ln() * 0.035;
                if t > dur * 0.6 {
                    break;
                }
                let g = (0.15 + 0.5 * rng.unit()) * (-t / 0.25).exp();
                let f = log_uniform(&mut rng, 3000.0, 12000.0);
                add_modes(&mut out, t, &[(f, 0.006 + 0.025 * rng.unit(), g), (f * (1.4 + 0.8 * rng.unit()), 0.008, 0.5 * g)], &mut rng);
                add_burst(&mut out, t, 0.0008, Pass::High, 4000.0, 0.7, 0.6 * g, &mut rng);
            }
        }
        Material::Plastic => {
            let f0 = 420.0 * (1.0 + 0.6 * v);
            for (t, g) in [(0.0, 1.0), (0.02 + 0.05 * rng.unit(), 0.3), (0.08 + 0.06 * rng.unit(), 0.12)] {
                add_burst(&mut out, t, 0.003, Pass::High, 6500.0, 0.7, 5.0 * g, &mut rng);
                add_burst(&mut out, t, 0.02, Pass::Band, 2200.0 + 1500.0 * rng.unit(), 1.5, 4.0 * g, &mut rng);
                let modes = shell_modes(&mut rng, 5, f0, 1.3, 1.2, 0.035, 0.6);
                add_modes(&mut out, t, &modes.iter().map(|&(f, d, a)| (f, d, 0.1 * a * g)).collect::<Vec<_>>(), &mut rng);
            }
        }
        Material::Wood => {
            let f0 = 230.0 * (1.0 + 0.8 * v);
            add_burst(&mut out, 0.0, 0.0015, Pass::Band, 2500.0, 0.9, 0.9, &mut rng);
            add_burst(&mut out, 0.0, 0.012, Pass::Low, 300.0, 0.7, 1.2, &mut rng);
            let modes: Vec<(f32, f32, f32)> = [1.0, 2.5, 4.3, 6.1, 8.4, 11.0].iter()
                .map(|r| (f0 * r * (1.0 + 0.04 * rng.noise()), 0.07 / r.powf(0.8), 0.5 / r.sqrt())).collect();
            add_modes(&mut out, 0.0, &modes, &mut rng);
        }
        Material::Rubber => {
            add_burst(&mut out, 0.0, 0.018, Pass::Low, 400.0, 0.7, 1.0, &mut rng);
            // a low mode whose pitch falls as the rubber relaxes
            let (f0, mut ph) = (120.0 * (1.0 + 0.5 * v), 0.0f32);
            for (i, o) in out.iter_mut().enumerate() {
                let t = i as f32 / RATE as f32;
                ph += TAU * f0 * (1.0 + 0.4 * (-t / 0.015).exp()) / RATE as f32;
                *o += 0.8 * ph.sin() * (-t / 0.05).exp() * (t / 0.001).min(1.0);
            }
        }
        Material::Soft => {
            add_burst(&mut out, 0.0, 0.022, Pass::Low, 700.0 * (1.0 + 0.4 * v), 0.7, 1.0, &mut rng);
            add_burst(&mut out, 0.002, 0.035, Pass::Band, 2500.0, 1.0, 0.15, &mut rng);
        }
    }
    let mut out = unit_peak(out);
    room(&mut out, wet, 0.8, 6000.0, 0.35);
    finish(&mut out, 0.9, 0.3 * dur);
    out
}

/// A short tone gliding from `f0` to `f1` with a touch of noise: the UI sounds.
pub(crate) fn blip(f0: f32, f1: f32, dur: f32, decay: f32, noise: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut hp = Lp::new(3000.0);
    let (n, mut phase) = (samples(dur), 0.0f32);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / RATE as f32;
        let f = f1 + (f0 - f1) * (-t / (dur * 0.3)).exp();
        phase = (phase + TAU * f / RATE as f32) % TAU;
        let w = rng.noise();
        let env = (-t / decay).exp() * (t / 0.0005).min(1.0);
        out.push((phase.sin() + noise * (w - hp.run(w))) * env);
    }
    finish(&mut out, 0.9, 0.3 * dur);
    out
}

pub fn ui_click() -> Vec<f32> {
    blip(2600.0, 2400.0, 0.035, 0.006, 0.6, 1)
}

pub fn ui_place() -> Vec<f32> {
    blip(700.0, 1250.0, 0.09, 0.025, 0.3, 2)
}

pub fn ui_remove() -> Vec<f32> {
    blip(1250.0, 650.0, 0.09, 0.025, 0.3, 3)
}

/// 16-bit PCM mono WAV, to listen to the sounds outside the game.
#[cfg(test)]
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let data = (samples.len() * 2) as u32;
    let mut b = Vec::with_capacity(44 + data as usize);
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes()); // PCM
    b.extend_from_slice(&1u16.to_le_bytes()); // mono
    b.extend_from_slice(&RATE.to_le_bytes());
    b.extend_from_slice(&(RATE * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    b
}
