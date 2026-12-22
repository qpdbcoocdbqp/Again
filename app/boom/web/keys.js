// Keyboard shortcuts and the F1 help / debug panel (the native version's key list: native/boom-app/src/main.rs `keys`, `hud`).
//   Space detonate / replay   R again   N new seed   Backspace reset   T blast / shaped   [ ] yield   Del clear charges / remove object
//   K inner colliders on / off   L library   F1 help   (C, M, I, Ctrl+Z, Esc: charges.js, move.js; V sound: sound.js)
import { CHARGE_TYPES } from "./scene.js";
import { MAX_SETTLE_STEPS } from "./physics.js";

const TYPING = ["INPUT", "SELECT", "TEXTAREA"];
const YIELD_STEP = 0.05;

export function install(ctx) {
  const { G, view, ui } = ctx;
  const hud = Object.assign(document.createElement("div"), { id: "hud" });
  document.getElementById("stage").append(hud);
  let help = false, fps = 0, frames = 0, t0 = performance.now(), settleSteps = 0;

  const skipsCovered = () => G.scene?.skip_covered !== false;

  function gpu() {
    const gl = view.renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
    return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : "?";
  }

  function render() {
    const state = {
      loading: "loading…", live: "exploding…",
      aim: G.tool === "move" ? "moving: drag objects, then Detonate (C: back to charges)" : "aiming: place charges, then Detonate",
      done: `done: Replay, Again, New seed or Reset${G.replay?.playing ? ` (replay ${G.replay.t.toFixed(2)} s)` : ""}`,
    }[G.mode];
    const name = G.level ? G.level.title : (G.scene?.objects.map((o) => o.asset).join(", ") || "empty room");
    let text = `${name}   seed ${G.scene?.seed ?? "?"}   ${state}   [F1: help]`;
    if (help) {
      const limit = settleSteps >= MAX_SETTLE_STEPS ? " (hit its step limit: something is still moving)" : "";
      text += "\n\nSpace detonate / replay    R again (same seed)    N new seed    Backspace reset to before the explosion\n" +
        "C charge tool    M move tool    L library    Del remove object (Move tool) / clear charges    K inner colliders on / off    V sound on / off    F1 this help\n" +
        "Charge tool: click an object to place a charge, click a charge (or its list entry) to remove it, right click too.\n" +
        "I surface / inside    T blast / shaped    [ ] yield (Shift: bigger steps)    Ctrl+Z undo    Del clear charges\n" +
        "Move tool: drag an object, Shift+drag turns / tips it, Esc or click the floor deselects, Ctrl+Z undoes a move.\n" +
        "Camera: left drag orbit, right drag pan, wheel zoom.\n\n" +
        `${gpu()}   ${fps.toFixed(0)} fps   ${G.sim?.bodies.size ?? 0} bodies   physics ${(G.stepMs ?? 0).toFixed(2)} ms/step   ` +
        `settled in ${settleSteps} steps${limit}   inner colliders ${skipsCovered() ? "off (skipped)" : "on"}`;
    }
    if (hud.textContent !== text) hud.textContent = text;
  }

  function toggleHelp() { help = !help; hud.classList.toggle("help", help); render(); }

  /** Colliders hidden inside their body take part in contacts or not (faster without; explosions come out slightly differently). */
  async function toggleInnerColliders() {
    if (G.mode === "loading" || G.mode === "live") return false;
    const before = G.scene.skip_covered;
    G.scene.skip_covered = !skipsCovered();
    const ok = await ctx.run(async () => { await ctx.build(G.scene, false); ctx.setMode("aim"); });
    if (!ok) { G.scene.skip_covered = before; return false; }
    ctx.message(skipsCovered() ? "Inner colliders off: hidden colliders are skipped (faster; explosions come out slightly differently)."
      : "Inner colliders on: every collider takes part in contacts.");
    return true;
  }

  function stepYield(n) {
    const el = ui.yield, v = Math.min(Math.max(Number(el.value) + n * YIELD_STEP, Number(el.min)), Number(el.max));
    el.value = v.toFixed(2);
    el.dispatchEvent(new Event("input"));
  }

  window.addEventListener("keydown", (e) => {
    if (TYPING.includes(e.target.tagName) || e.target.closest?.("dialog") || e.altKey || e.ctrlKey || e.metaKey) return;
    const aim = G.mode === "aim", done = G.mode === "done";
    switch (e.code) {
      case "F1": e.preventDefault(); toggleHelp(); break;
      case "KeyR": if (done || G.mode === "live") ctx.again(); break;
      case "KeyN": if ((aim || done) && G.scene?.charges.length) ctx.newSeed(); break;
      case "Backspace": e.preventDefault(); if (aim || done || G.mode === "live") ctx.reset(); break;
      case "KeyT": ui.ctype.value = CHARGE_TYPES[(CHARGE_TYPES.indexOf(ui.ctype.value) + 1) % CHARGE_TYPES.length]; ui.ctype.dispatchEvent(new Event("change")); break;
      case "BracketLeft": stepYield(e.shiftKey ? -5 : -1); break;
      case "BracketRight": stepYield(e.shiftKey ? 5 : 1); break;
      case "Delete": if (G.tool !== "move" && G.scene?.charges.length) ctx.clearCharges(); break;
      case "KeyK": toggleInnerColliders(); break;
      case "KeyL": e.preventDefault(); document.getElementById("library-open")?.click(); break;
    }
  });

  ctx.on("built", () => { settleSteps = G.sim.steps; render(); });
  ctx.on("mode", render);
  ctx.on("charges", render);
  ctx.on("tool", render);
  (function tick(now) {  // frame rate for the help panel
    frames++;
    if (now - t0 >= 500) { fps = (frames * 1000) / (now - t0); frames = 0; t0 = now; if (help) render(); }
    requestAnimationFrame(tick);
  })(t0);

  ctx.expose({ toggleHelp, toggleInnerColliders, helpText: () => hud.textContent, skipsCovered });
  render();
}
