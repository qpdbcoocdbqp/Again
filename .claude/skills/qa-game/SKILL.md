---
name: qa-game
description: QA loop for the explosion game (app.boom.serve) - a cheap subagent (Haiku) plays it in a real browser and collects bugs and hard-to-operate UI, then Claude reproduces each finding, fixes it with a regression test, and plays another round. Use when asked to playtest, QA, dogfood or collect feedback on the game, or to fix playtest findings; or when the user says 試玩、QA、測試遊戲、蒐集 bug、UI 操作回饋、qa-game.
---

# qa-game: playtest -> triage -> fix -> replay

The loop has four steps. Repeat it until a round finds nothing new, or after 3 rounds, whichever is first; then report.

## 0. Before the first round
- Python is always `C:\Users\qpdbc\.venv\Scripts\python.exe` (never create a `.venv`).
- The game needs `data/monitor_c01` and `data/misc_pole_bamboo_a01` (`python -m app.boom.library_cli download <name>`).
- `git status`: other sessions may have uncommitted work in `app/boom/web/*.js`. Edit only the lines a fix needs and never commit files you did not change.
- Pick a free port per run (7880-7890 are taken by the test files; 7891 is `tests/test_boom_qa_browser.py`, 7893-7899 are free for playtests and probes).
- Scripts and screenshots go to the scratchpad directory, never into the project.

## 1. Playtest (delegate to Haiku)
Spawn one agent with `model: "haiku"`, `subagent_type: "general-purpose"`, using the prompt template below. It must not edit project files and must stop only the server it started. Its report is evidence to check, not a verdict: Haiku mixes up intended behaviour with bugs and says "works" for things it did not verify.

Prompt template (fill `<PORT>`, `<FOCUS>`, `<SCRATCH>`):

> You are a playtester. Do NOT edit any project file. Play the browser game served by `python -m app.boom.serve` and report bugs and anything a player would find hard to operate.
> Project: c:\Users\siao\iloveit\again. Python: C:\Users\qpdbc\.venv\Scripts\python.exe.
> 1. Start `C:/Users/qpdbc/.venv/Scripts/python.exe -m app.boom.serve --port <PORT>` in the background; remember its pid; stop only that process at the end.
> 2. Drive http://127.0.0.1:<PORT>/ with Playwright + system Edge: `chromium.launch(channel="msedge", headless=True, args=["--use-gl=swiftshader","--enable-unsafe-swiftshader"])`, viewport 1280x800. Scripts and screenshots in <SCRATCH>. LOOK at screenshots with the Read tool.
> 3. Use real mouse and keyboard events, not `boom.*` shortcuts, wherever possible. `window.boom` is for inspection only (`boom.mode`, `boom.scene`, `boom.goals()`, `boom.bodies()`).
> 4. Cover: <FOCUS>. Always also: console errors (`page.on("console")`, `pageerror`), failed requests, window 800x600.
> 5. Budget about 40 tool calls.
> Report in English, ranked: BUGS / UI-OPERATION DIFFICULTIES / WORKED WELL / NOT VERIFIED. For each finding: what you did, what happened vs. what a player expects, severity, evidence (screenshot path or console text). Never claim something works unless you saw it.

Coverage checklist for `<FOCUS>` (round 1 = everything; later rounds = items that were NOT VERIFIED plus the areas just fixed):
- charges: place on every object, type and yield, Surface/Inside, Undo (button and Ctrl+Z), remove by click, the 8-charge cap and each level's cap;
- detonate, Again, New seed, Reset, Clear charges, timeline drag, Play and speed; keys during the explosion (Space, R, N, Backspace, Delete);
- Move tool: drag, Shift+drag, Turn, Flip, Reset pose, mount (Floor/Wall/Ceiling), Add and Remove object;
- Library dialog: open, search, Download, Load, close with Esc / backdrop / X;
- every level: is the goal text understandable, is it clearable, does failing show why;
- help overlay (F1), tool/mode status text, truncated labels, overlaps at 800x600.

## 2. Triage (do not trust the report)
For every finding, before touching code:
1. Reproduce it yourself with a short Playwright script. Reuse `tests.test_boom_browser.with_page(checks, port)`: it starts the server, opens the page, and fails on page errors.
2. Check whether it is intended: `git grep` the behaviour in `tests/` and `app/boom/web/`. A test that asserts the behaviour means "by design" (example: New seed detonates at once; `tests/test_boom_browser.py` waits for `live`). By design but confusing goes in the report as a usability note, not a fix.
3. Classify: BUG (fix), USABILITY (fix if cheap, else report), BY DESIGN, CANNOT REPRODUCE, NOT VERIFIED.
Probe browser behaviour, do not guess it (example: Chromium's `type=search` input clears its text on the first Esc, which was the real reason the Library dialog stayed open).

## 3. Fix with a regression test
- Add the failing check to `tests/test_boom_qa_browser.py` first (one test function, port 7891, one section per finding with a comment naming the symptom). Run it and see it fail for the reason you expect.
- Make the smallest change. Keep texts consistent: the F1 help, the bottom hint, the HUD line and the button labels must name things the same way.
- Look at a screenshot after any layout or CSS change (Read the PNG); sizes in assertions are not enough. Check 1000x700 and 800x600.
- Run the whole browser suite: `python -m pytest tests -q -p no:cacheprovider --deselect tests/test_boom_perf_browser.py` (about 4 minutes, needs the Edge browser). Tests that hard-code asset numbers belong to the asset, not to the game: update the numbers, say so.
- Do not commit unless asked; when asked, stage only the files you changed (use `git apply --cached` for a hunk in a shared file).

## 4. Next round and report
Start the next round with the findings listed NOT VERIFIED and the areas you changed. Stop when a round adds no new BUG, or after 3 rounds.
Final report to the user (Traditional Chinese, short): per round the findings with their classification (fixed / by design / not reproduced / not verified), the tests that now guard them, the command and result of the full suite, and what the playtester could not check. State plainly what you verified yourself and what only the playtester claimed.

## Gotchas
- Chromium here has no GPU in headless: the first screenshot right after `goto` may show an empty 3D area; wait for `boom.mode === 'aim'` plus about a second.
- The camera keeps gliding for several seconds after a pan (software GL is slow): compare rays with a 1e-5 tolerance before using sampled screen points (see `WAIT_STILL` in `tests/test_boom_charges_browser.py`).
- `monitor_c01` has a knob (`button_03`) on a frictionless joint that spins forever; "bodies still moving" checks must allow it.
- The upright monitor topples when stacked; stack tests use `consumable_absorbent_pad_stack_a01`.
- The old assets `TV_a01` and `IV_pole_b01` are gone from the catalog; use the names in `app/boom/levels.yaml`.
- Keys typed while a `<select>` or `<input>` has the focus never reach the game (`TYPING` guard in `keys.js`): `document.activeElement.blur()` before pressing Space or Backspace in a script.
- Layout claims need numbers: measure `bounding_box()` of `#detonate`, `#reset`, `#library-open` at 800x600, 1000x700 and 1280x800 (a button whose bottom is greater than the window height is below the fold). `tests/test_boom_qa_browser.py::test_small_window` guards 800x600.
- Haiku errors seen so far, so always reproduce: it reported "the yield slider max is 2.0 in glass_only" (it is 0.2), "Turn only rotates 36 deg" (it is 90 deg at once, it measured too early), "panel does not scroll" (it does; the real problem was a button below the fold), "the Library does not close on Esc" (true, but only with text in the box). It also tends to count its own script mistakes (clicks on existing charges remove them, buttons that are disabled) as game bugs.

## Time box (learned the hard way)
Round 1 took about 5 minutes, round 2 about 17, and round 3 (seven focus items, 40 tool calls, a Library download) ran so long the user asked to stop it. Haiku is slow at every Playwright step.
- At most 4 focus items and about 25 tool calls per round; tell the agent to stop and report when it has used them.
- Split a big checklist over several short rounds instead of one long one; put the cheap, measurable checks (layout numbers, key list) in `tests/test_boom_qa_browser.py` instead of asking a playtester.
- Do not start a round and wait idle: if it runs past about 10 minutes, stop it (TaskStop), then stop the server it left on its port (find the pid with `Get-NetTCPConnection -LocalPort <port> -State Listen`) and report what it found so far.
