// Goals, stars and progress (round-1 playtests: a flat win, a score without meaning, failures without direction, no
// progression). After each run a result card in the status line gives the verdict, the stars, a one-line summary,
// "New best!" and Next level; #goal gets the star criteria and, for each failed goal, the last try and a hint.
// Best stars / score per level and the best score per sandbox layout persist in localStorage; the Level dropdown shows
// the stars. Reads the results only: nothing here touches the simulation.
import { pieceId } from "./scene.js";

const KEY = "again.progress.v1";  // a new shape gets a new key: old data is then ignored, never misread
const SANDBOX_LAYOUTS = 50;  // sandbox bests kept (most recent layouts)
const HINT_AFTER = 2;  // the level's own `hint:` shows from this many failed tries on
const EPS = 1e-9;  // yields are sums of 0.05 steps: 0.1 + 0.05 must count as 0.15

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pct = (x) => `${Math.round(x * 100)}%`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const starsText = (n, max) => "★".repeat(n) + "☆".repeat(Math.max(0, max - n));
const needless = (text) => text.replace(/ \(need [^)]*\)$/, "");  // "9 glass pieces (need 10)" -> "9 glass pieces"
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const num = (x) => (Number.isFinite(x) ? x : undefined);  // stored values may be hand-edited: never compute with junk

function load() {
  try {
    const p = JSON.parse(localStorage.getItem(KEY) || "{}");
    const obj = (x) => (x && typeof x === "object" && !Array.isArray(x) ? x : {});
    return { levels: obj(p.levels), sandbox: obj(p.sandbox) };
  } catch {
    return { levels: {}, sandbox: {} };  // unreadable (hand-edited, another version): start over rather than break
  }
}

function save(p) {
  try { localStorage.setItem(KEY, JSON.stringify(p)); } catch { /* storage off or full: progress lasts for this page */ }
}

/** A goal's measured value as the goal text writes it (66%, 2.40 m, 9). */
function fmt(goal, v) {
  if (typeof v !== "number") return "?";
  if (goal.type === "mass_outside" || goal.type === "mass_inside") return pct(v);
  if (goal.type === "body_distance") return `${v.toFixed(2)} m`;
  return `${v}`;
}

// Results that measure 0 everywhere: evaluate() gives a goal of a known type a value on it, an unknown type none.
const PROBE_OBJECT = { massOutside: () => 0 };
const PROBE = { massOutside: () => 0, partPieces: () => 0, bodyDistance: () => 0, objects: new Proxy({}, { get: () => PROBE_OBJECT }) };

/** One extra-star criterion of levels.yaml `stars:` -> {text, check(run) -> {ok, v}}, or null if not understood. */
function criterion(s, evaluate) {
  if (!s || typeof s !== "object") return null;
  const text = typeof s.text === "string" && s.text ? s.text : null;
  if (Number.isFinite(s.charges_at_most)) {
    const n = s.charges_at_most;
    return { text: text || `${plural(n, "charge")} or fewer`, check: (r) => ({ ok: r.charges <= n, v: plural(r.charges, "charge") }) };
  }
  if (Number.isFinite(s.yield_at_most)) {
    const y = s.yield_at_most;
    return { text: text || `Total yield ${y} or less`, check: (r) => ({ ok: r.yieldTotal <= y + EPS, v: `yield ${r.yieldTotal.toFixed(2)}` }) };
  }
  if (Number.isFinite(s.score_at_least)) {
    const n = s.score_at_least;
    return { text: text || `Score ${n} or more`, check: (r) => ({ ok: r.st.score >= n, v: `score ${r.st.score}` }) };
  }
  if (s.goal && typeof s.goal === "object" && evaluate({ goals: [s.goal] }, PROBE)[0].v !== undefined) {
    return {
      text: text || `Extra goal: ${s.goal.type}`,
      check: (r) => {
        const g = evaluate({ goals: [s.goal] }, r.st)[0];
        return { ok: g.ok && g.v !== undefined, v: needless(g.text) };
      },
    };
  }
  return null;
}

export function install(ctx) {
  const { G, ui } = ctx;
  const status = document.querySelector("#panel .status");
  const card = Object.assign(document.createElement("div"), { id: "result" });
  card.setAttribute("role", "status");
  status.insertBefore(card, document.getElementById("hint"));

  const warned = new Set();
  /** The star criteria of a level; entries this version does not understand are skipped (a typo costs a star, not
   *  the level) with one console warning. */
  function criteria(level) {
    const out = [];
    (Array.isArray(level.stars) ? level.stars : []).forEach((s, i) => {
      const c = criterion(s, ctx.evaluate);
      if (c) out.push(c);
      else if (!warned.has(`${level.id}/${i}`)) {
        warned.add(`${level.id}/${i}`);
        console.warn(`levels.yaml ${level.id}: star criterion ${i + 1} not understood, skipped`, s);
      }
    });
    return out;
  }

  // ------------------------------------------------------------ level dropdown: "★★☆ 2. Shatter the screen"
  function levelIds() { return [...ui.level.options].map((o) => o.value).filter(Boolean); }
  function relabel() {
    const p = load();
    levelIds().forEach((id, i) => {
      const lv = G.levels.find((l) => l.id === id), opt = [...ui.level.options].find((o) => o.value === id);
      const max = 1 + criteria(lv).length, got = Math.min(max, num(p.levels[id]?.stars) || 0);
      opt.textContent = `${starsText(got, max)} ${i + 1}. ${lv.title}`;
      opt.title = got ? `${lv.title}: best ${got} of ${max} stars` : `${lv.title}: not cleared yet`;
    });
  }
  function nextLevel(level) {
    const ids = levelIds(), i = ids.indexOf(level.id);
    return i >= 0 && i + 1 < ids.length ? G.levels.find((l) => l.id === ids[i + 1]) : null;
  }

  // ------------------------------------------------------------ charges: which part kind each one sits on
  let chargeKinds = [];  // read while aiming: after the blast the chunks are split into fragments
  ctx.on("charges", () => {
    chargeKinds = (G.scene?.charges || []).map((c) => G.sim?.pieceById(pieceId(c.object, c.chunk))?.part?.kind);
  });

  // ------------------------------------------------------------ hints
  /** A short hint for a failed goal, from its type and the numbers of this run (null if there is nothing to say). */
  function goalHint(g, run) {
    const level = G.level, of = g.object ? ` of ${g.object}` : "", M = level.max_yield;
    const y = run.maxYield.toFixed(2), atMax = run.maxYield >= M - EPS;
    const more = atMax ? `at the maximum yield (${M}) already: try another spot` : `try more yield (now ${y}, max ${M}) or another spot`;
    const other = `try another spot or yield (now ${y}, max ${M})`;  // distance: more yield is not always farther
    const addOne = run.charges < level.max_charges ? ", or add a charge" : "";
    if (g.type === "mass_outside" || g.type === "body_distance") return `${other}${addOne}`;
    if (g.type === "mass_inside") {
      return g.object ? `too much push on ${g.object}: lower the yield (now ${y}) or move the charge away from it`
        : `too much moved: lower the yield (now ${y})`;
    }
    if (g.type === "part_pieces") {
      const on = G.scene.charges.some((c, i) => chargeKinds[i] === g.kind && (!g.object || c.object === g.object));
      if (!on) return `no charge sits on the ${g.kind}${of}: place one right on it`;
      return atMax ? `at the maximum yield (${M}) already: try another spot on the ${g.kind} or a shaped charge (T)`
        : `try more yield (now ${y}, max ${M}) or another spot on the ${g.kind}`;
    }
    if (g.type === "objects_cleared") return `the blast must reach all ${g.n}: ${more}`;
    return null;
  }

  // ------------------------------------------------------------ recording a run
  function runInfo(st) {
    const cs = G.scene.charges;
    return { st, charges: cs.length, yieldTotal: cs.reduce((s, c) => s + c.yield, 0), maxYield: Math.max(0, ...cs.map((c) => c.yield)) };
  }

  function recordLevel(level, st) {
    const res = ctx.evaluate(level, st), win = res.every((r) => r.ok), run = runInfo(st);
    const crit = criteria(level).map((c) => ({ text: c.text, ...c.check(run) }));
    const stars = win ? 1 + crit.filter((c) => c.ok).length : 0, max = 1 + crit.length;
    const p = load(), rec = p.levels[level.id] || {};
    const oldStars = num(rec.stars) || 0, oldScore = num(rec.score);
    // the badge: more stars than ever (also the first clear), else a higher score than any clear before
    const newBest = !win ? "" : stars > oldStars ? "New best!" : !(st.score <= oldScore) ? "New best score!" : "";
    const fails = (num(rec.fails) || 0) + (win ? 0 : 1);
    p.levels[level.id] = {
      stars: Math.max(stars, oldStars), score: win ? Math.max(st.score, oldScore ?? 0) : oldScore,
      tries: (num(rec.tries) || 0) + 1, fails, last: res.map((r) => (typeof r.v === "number" ? r.v : null)),
    };
    save(p);
    return { level, res, win, crit, stars, max, newBest, fails, best: p.levels[level.id], last: Array.isArray(rec.last) ? rec.last : null, run };
  }

  function layoutKey(scene) {
    const r = (x) => Math.round((Number(x) || 0) * 100) / 100;
    return JSON.stringify([scene.objects.map((o) => [o.asset, (o.pose?.pos || []).map(r), r(o.pose?.yaw), (o.pose?.rot || []).map(r)]),
      scene.charges.length]);
  }

  function recordSandbox(st) {
    const p = load(), key = layoutKey(G.scene), prev = num(p.sandbox[key]?.score);
    const score = Math.max(st.score, prev ?? -Infinity);
    p.sandbox[key] = { score, t: Date.now() };
    const keys = Object.keys(p.sandbox);
    if (keys.length > SANDBOX_LAYOUTS) {
      keys.sort((a, b) => (p.sandbox[a].t || 0) - (p.sandbox[b].t || 0));
      for (const k of keys.slice(0, keys.length - SANDBOX_LAYOUTS)) delete p.sandbox[k];
    }
    save(p);
    return { st, prev, newBest: prev !== undefined && st.score > prev };
  }

  // ------------------------------------------------------------ rendering
  const starsSpan = (n, max) => `<span class="pg-stars" title="${n} of ${max} stars">${starsText(n, max)}</span>`;

  function levelCard(o) {
    const { level, res, win, crit, stars, max, newBest, fails, best, last, run } = o;
    let head = `<b class="pg-verdict ${win ? "win" : "lose"}">${win ? "Level cleared" : "Not yet"}</b>${starsSpan(stars, max)}`;
    if (newBest) head += `<span class="pg-new">${newBest}</span>`;
    const next = win && nextLevel(level);
    if (next) head += `<button type="button" id="next-level" title="${esc(next.title)}">Next level</button>`;
    let sum;
    if (win) {
      const unmet = crit.find((c) => !c.ok);
      sum = `${cap(res.map((r) => needless(r.text)).join(" · "))}; ${plural(run.charges, "charge")}, yield ${run.yieldTotal.toFixed(2)}. ` +
        (unmet ? `Next star: ${unmet.text}. ` : stars === max && max > 1 ? "All stars! " : "") +
        `Score ${run.st.score}${best.score > run.st.score ? ` (best ${best.score})` : ""}.`;
    } else {
      const i = res.findIndex((r) => !r.ok), r = res[i], g = level.goals[i];
      const lastTry = last && typeof last[i] === "number" ? ` · last try ${fmt(g, last[i])}` : "";
      const hint = goalHint(g, run);
      sum = `${r.text}${lastTry}${hint ? ` \u2192 ${hint}` : ""}.`;
      if (fails >= HINT_AFTER && typeof level.hint === "string" && level.hint) sum += ` Tip: ${level.hint}`;
    }
    return `${head}<span class="pg-sum">${esc(sum)}</span>`;
  }

  /** #goal (built by game.js): stars after the verdict, the last try and a hint under each failed goal, the star
   *  criteria and the level's tip. */
  function decorateGoals(o) {
    const { level, res, win, crit, stars, max, fails, last, run } = o;
    const rows = [...ui.goal.children];
    if (rows.length !== res.length + 1) return;  // not the layout this was written for: leave it as it is
    rows[0].insertAdjacentHTML("beforeend", ` ${starsSpan(stars, max)}`);
    res.forEach((r, i) => {
      if (r.ok) return;
      const g = level.goals[i];
      if (last && typeof last[i] === "number") rows[i + 1].insertAdjacentHTML("beforeend", `<span class="pg-last"> · last try ${esc(fmt(g, last[i]))}</span>`);
      const hint = goalHint(g, run);
      if (hint) rows[i + 1].insertAdjacentHTML("afterend", `<div class="pg-hint">→ ${esc(hint)}</div>`);
    });
    const extra = crit.map((c) => `<div class="pg-star ${win && c.ok ? "ok" : "no"}">${win && c.ok ? "★" : "☆"} ${esc(c.text)}` +
      ` <span>(${esc(c.v)}${win || !c.ok ? "" : ", needs the goals too"})</span></div>`);
    if (!win && fails >= HINT_AFTER && typeof level.hint === "string" && level.hint) extra.push(`<div class="pg-hint tip">Tip: ${esc(level.hint)}</div>`);
    ui.goal.insertAdjacentHTML("beforeend", extra.join(""));
  }

  function sandboxCard(o) {
    const { st, prev, newBest } = o;
    let head = `<b class="pg-verdict">Score ${st.score}</b>`;
    if (newBest) head += `<span class="pg-new">New best!</span>`;
    const chase = prev === undefined ? "First score for this layout: Again replays it, New seed breaks it differently"
      : newBest ? `You beat your best for this layout (${prev}) by ${st.score - prev}`
        : `Your best for this layout is ${prev}: beat your best by ${prev - st.score + 1}`;
    const why = `Score = 100 × spread ${st.spread_rms_m.toFixed(2)} m × log2(1 + ${st.effective_pieces.toFixed(1)} effective pieces): ` +
      "throw the pieces farther or break it into more sizeable pieces";
    return `${head}<span class="pg-sum">${esc(`${chase}. ${why}.`)}</span>`;
  }

  // ------------------------------------------------------------ the result of a run
  // sim -> {html, level outcome}: a run counts once (Again replays it; finish() after the natural end calls onDone again)
  const recorded = new WeakMap();
  function onMode(mode) {
    if (mode !== "done" || !G.sim || !G.results) {
      card.innerHTML = "";
      return;
    }
    let entry = recorded.get(G.sim);
    if (!entry) {
      if (G.level) {
        const o = recordLevel(G.level, G.results);
        entry = { html: levelCard(o), level: o };
        relabel();
      } else {
        entry = { html: sandboxCard(recordSandbox(G.results)) };
      }
      recorded.set(G.sim, entry);
    }
    if (entry.level && !ui.goal.querySelector(".pg-stars")) decorateGoals(entry.level);  // game.js (re)built #goal
    card.innerHTML = entry.html;
  }
  ctx.on("mode", onMode);
  card.addEventListener("click", (e) => {
    if (!e.target.closest("#next-level") || !G.level) return;
    const next = nextLevel(G.level);
    if (next) ctx.openLevel(next);
  });

  relabel();
  ctx.expose({ progress: () => load() });
}
