// Procedural sound (WebAudio, no audio files): the boom of a detonation and the impacts of debris, plus the mute
// toggle (button next to Speed, key V, remembered in localStorage). The AudioContext is only created by a user gesture
// (browsers keep audio started without one suspended). Counting is separate from playing: a muted game still counts
// the sounds it would have made, so the test hooks see the same numbers either way.
import { mulberry32 } from "./rng.js";

const STORE = "boom.muted";
const MAX_VOICES = 10;          // impact voices sounding at once; more are dropped (a pile of shards must not roar)
const TYPING = ["INPUT", "SELECT", "TEXTAREA"];

export function createSound() {
  let ac = null, master = null, white = null, brown = null, muted = false;
  try { muted = localStorage.getItem(STORE) === "1"; } catch { /* storage blocked: not remembered */ }
  const counts = { booms: 0, impacts: 0 };
  const voices = [];  // end times (audio clock) of the impact voices still sounding

  /** Create (or resume) the AudioContext: only from a user gesture. */
  function unlock() {
    if (ac) { if (ac.state === "suspended") ac.resume().catch(() => {}); return; }
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    try { ac = new AC(); } catch { ac = null; return; }
    const comp = ac.createDynamicsCompressor();  // a boom plus a burst of thuds must not clip
    comp.threshold.value = -16; comp.knee.value = 10; comp.ratio.value = 8; comp.attack.value = 0.002; comp.release.value = 0.3;
    master = ac.createGain();
    master.gain.value = muted ? 0 : 0.9;
    master.connect(comp).connect(ac.destination);
    const n = ac.sampleRate * 2, r = mulberry32(0x5eed);
    white = ac.createBuffer(1, n, ac.sampleRate);
    brown = ac.createBuffer(1, n, ac.sampleRate);
    const w = white.getChannelData(0), b = brown.getChannelData(0);
    let last = 0;
    for (let i = 0; i < n; i++) {
      w[i] = r() * 2 - 1;
      last = (last + 0.02 * w[i]) / 1.02;  // integrated noise: the deep rumble
      b[i] = last * 3.5;
    }
  }
  for (const ev of ["pointerdown", "keydown"]) window.addEventListener(ev, unlock, { capture: true });

  const live = () => ac && master && !muted && ac.state === "running";

  /** Gain node with an exponential attack / decay envelope starting at t0 (audio clock). */
  function env(t0, peak, attack, decay) {
    const g = ac.createGain();
    g.gain.setValueAtTime(0.0001, t0);
    g.gain.exponentialRampToValueAtTime(Math.max(peak, 0.0002), t0 + attack);
    g.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + decay);
    g.connect(master);
    return g;
  }
  function noise(buf, t0, dur, offset, ...chain) {
    const s = ac.createBufferSource();
    s.buffer = buf; s.loop = true;
    let node = s;
    for (const n of chain) { node.connect(n); node = n; }
    s.start(t0, offset % buf.duration);
    s.stop(t0 + dur + 0.05);
    return node;
  }
  function filter(type, f, q = 0.7) {
    const b = ac.createBiquadFilter();
    b.type = type; b.frequency.value = f; b.Q.value = q;
    return b;
  }
  function tone(type, t0, f0, f1, glide, dur, out) {
    const o = ac.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(f0, t0);
    o.frequency.exponentialRampToValueAtTime(f1, t0 + glide);
    o.connect(out);
    o.start(t0); o.stop(t0 + dur + 0.05);
  }

  /** The detonation: a low thump, a noise blast that darkens as it decays and a long rumble, all bigger with the total
   *  yield; a shaped charge adds a sharp crack and has less body. */
  function boom(totalYield, shapedShare) {
    counts.booms++;
    if (!live()) return;
    const t0 = ac.currentTime + 0.01, Y = Math.min(totalYield, 4), g = Math.min(1, 0.45 + 0.3 * Math.sqrt(Y));
    const len = 0.8 + 0.5 * Math.sqrt(Y), body = 1 - 0.45 * shapedShare;
    tone("sine", t0, 78, 26, 0.45, 1.2 * len, env(t0, 1.1 * g * body, 0.004, 0.7 * len));
    const lp = filter("lowpass", 3200 + 2500 * shapedShare, 0.6);
    lp.frequency.setValueAtTime(3200 + 2500 * shapedShare, t0);
    lp.frequency.exponentialRampToValueAtTime(160, t0 + 0.7 * len);
    noise(white, t0, 1.6 * len, 0.13, lp).connect(env(t0, 0.9 * g, 0.002, 1.0 * len));
    noise(brown, t0, 3.2 * len, 0.71, filter("lowpass", 140)).connect(env(t0 + 0.02, 0.8 * g * body, 0.05, 2.4 * len));
    const crack = 0.25 + 0.75 * shapedShare;
    noise(white, t0, 0.15, 1.37, filter("highpass", 1700)).connect(env(t0, crack * g, 0.001, 0.05 + 0.05 * shapedShare));
  }

  /** One debris impact of loudness `s` (0..1): a thud (lower and longer for heavy pieces), a clack for hard plastic
   *  and metal, a tinkle of high partials for glass. `rnd` is a seeded stream: a replay sounds the same. */
  function impact(s, kind, heavy, rnd) {
    counts.impacts++;
    if (!live()) return;
    const now = ac.currentTime;
    while (voices.length && voices[0] < now) voices.shift();
    if (voices.length >= MAX_VOICES) return;
    const t0 = now + 0.005 + rnd() * 0.01;
    let end = t0 + 0.2;
    if (kind === "glass") {
      const f0 = 2300 + rnd() * 2800, ratios = [1, 1.47 + rnd() * 0.3, 2.31 + rnd() * 0.5];
      ratios.forEach((k, i) => {
        const d = 0.08 + rnd() * 0.22;
        tone("sine", t0, f0 * k, f0 * k * 0.995, d, d, env(t0, (0.05 + 0.16 * s) / (i + 1), 0.002, d));
        end = Math.max(end, t0 + d);
      });
      noise(white, t0, 0.04, rnd() * 2, filter("highpass", 4500)).connect(env(t0, 0.06 + 0.12 * s, 0.001, 0.02));
    } else {
      const f = (95 + 170 * (1 - heavy)) * (0.85 + rnd() * 0.3), d = 0.07 + 0.14 * heavy;
      tone("sine", t0, f, f * 0.55, d, d, env(t0, 0.08 + 0.35 * s * (0.5 + heavy), 0.003, d));
      const bp = filter("bandpass", (kind === "metal" ? 1400 : 500 + 900 * (1 - heavy)) * (0.8 + rnd() * 0.4), 1.1);
      noise(white, t0, d, rnd() * 2, bp).connect(env(t0, 0.05 + 0.3 * s, 0.002, 0.04 + 0.05 * heavy));
      if (kind === "metal") {  // a short ring
        const fm = 700 + rnd() * 900;
        tone("triangle", t0, fm, fm, 0.3, 0.3, env(t0, 0.03 + 0.08 * s, 0.002, 0.25));
      }
      end = t0 + d + 0.1;
    }
    voices.push(end);
    voices.sort((a, b) => a - b);
  }

  // ------------------------------------------------------------ mute toggle: button next to Speed, key V
  // An icon, not a label: the replay column is only ~170 px wide at 900-1000 px windows (tests/test_boom_banner_browser.py)
  const btn = Object.assign(document.createElement("button"), { type: "button", id: "sound" });
  btn.style.marginLeft = "auto";
  btn.style.padding = "2px 6px";
  document.getElementById("speed")?.closest("label")?.append(btn);
  const SPEAKER = '<path d="M2 6h3l4-3v10l-4-3H2z" fill="currentColor"/>';
  const ICON = {
    on: `${SPEAKER}<path d="M11 5.5a3.5 3.5 0 0 1 0 5M12.5 3.5a6 6 0 0 1 0 9" fill="none" stroke="currentColor" stroke-width="1.3"/>`,
    off: `${SPEAKER}<path d="M11 6l4 4M15 6l-4 4" stroke="currentColor" stroke-width="1.3"/>`,
  };
  function setMuted(m) {
    muted = !!m;
    try { localStorage.setItem(STORE, muted ? "1" : "0"); } catch { /* not remembered */ }
    if (master) master.gain.setTargetAtTime(muted ? 0 : 0.9, ac.currentTime, 0.02);
    btn.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" style="display:block">${ICON[muted ? "off" : "on"]}</svg>`;
    btn.setAttribute("aria-label", muted ? "Sound off" : "Sound on");
    btn.title = muted ? "Sound is off: click or press V to turn it on" : "Sound is on: click or press V to mute";
    btn.classList.toggle("off", muted);
    btn.setAttribute("aria-pressed", String(!muted));
  }
  btn.onclick = () => { unlock(); setMuted(!muted); btn.blur(); };  // blurred: Space detonates, not toggles again
  window.addEventListener("keydown", (e) => {
    if (TYPING.includes(e.target.tagName) || e.target.closest?.("dialog") || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.code === "KeyV") setMuted(!muted);
  });
  setMuted(muted);

  return {
    boom, impact, setMuted,
    get muted() { return muted; },
    get state() { return ac ? ac.state : "none"; },
    counts,
  };
}
