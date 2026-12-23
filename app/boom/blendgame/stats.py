"""Results, goals and stars of a boom-sim run (result.json), in pure stdlib Python (also runs in Blender's Python).

Ports `Sim.stats()` of app/boom/web/physics.js, `evaluate()` of app/boom/web/game.js and the star criteria / hint
rule of app/boom/web/progress.js, with the same semantics and texts.

API:
    stats(result) -> Stats                 whole-scene Summary + .objects {id: Summary}, part_pieces(), body_distance()
    evaluate(level, st) -> [goal result]    one {"ok", "text", "v"} per level goal ("v" None for an unknown goal/object)
    criteria(level) -> [Criterion]          the understood `stars:` entries; Criterion.check(run) -> {"ok", "v"}
    stars(level, st, charges, yield_total) -> (got, max, rows)   rows: {"text", "ok", "v"} per criterion
    show_hint(level, failed_tries, win=False) -> str | None       the level's `hint:` after HINT_AFTER failed tries
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

HINT_AFTER = 2  # the level's own `hint:` shows from this many failed tries on
EPS = 1e-9  # yields are sums of 0.05 steps: 0.1 + 0.05 must count as 0.15


# ---------------------------------------------------------------- JS number formatting
def _num(x):
    """x if it is a finite number (JS Number.isFinite: bools are not numbers), else None."""
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    return x if ok else None


def js_round(x: float) -> int:
    return math.floor(x + 0.5)  # Math.round: halves round up, also for negatives


def _js(x) -> str:
    """`${x}` of a JS template string."""
    if isinstance(x, bool):
        return "true" if x else "false"
    if x is None:
        return "undefined"
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def _fixed(x: float, n: int = 2) -> str:
    """x.toFixed(n): exact decimal value, ties away from zero, no "-0.00"."""
    return str(
        Decimal(x or 0.0).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP)
    )


def _pct(x) -> str:
    return f"{js_round(x * 100)}%" if _num(x) is not None else "NaN%"


def _plural(n, word: str) -> str:
    return f"{_js(n)} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------- stats (physics.js)
class Summary:
    """Bodies, pieces, mass, effective_pieces, spread_rms_m, max_distance_m and score of some bodies."""

    def __init__(self, rows):
        self._rows = rows  # (body, mass, horizontal distance from its object's origin)
        m_sum = sum(m for _, m, _ in rows)
        m2 = sum(m * m for _, m, _ in rows)
        self.bodies = len(rows)
        self.pieces = sum(len(b["pieces"]) for b, _, _ in rows)
        self.mass = m_sum
        self.effective_pieces = (
            m_sum * m_sum / m2 if m2 > 0 else 0.0
        )  # mass-weighted count: dust does not inflate it
        self.spread_rms_m = (
            math.sqrt(sum(m * d * d for _, m, d in rows) / m_sum) if m_sum > 0 else 0.0
        )
        self.max_distance_m = max([0.0, *(d for _, _, d in rows)])
        self.score = js_round(
            100 * self.spread_rms_m * math.log2(1 + self.effective_pieces)
        )

    def mass_outside(self, radius) -> float:
        """Fraction of the mass farther than `radius` m (horizontal) from its object's origin."""
        if self.mass <= 0 or _num(radius) is None:
            return 0.0
        return sum(m for _, m, d in self._rows if d > radius) / self.mass


class Stats(Summary):
    """The whole scene, plus objects {id: Summary}, peak_kinetic_J, seconds, part_pieces(), body_distance()."""

    def __init__(self, result: dict):
        origin = {o["id"]: o["origin"] for o in result["objects"]}
        rows = []
        for b in result["bodies"]:
            o, c = origin[b["object"]], b["com"]
            rows.append((b, float(b["mass"]), math.hypot(c[0] - o[0], c[2] - o[2])))
        super().__init__(rows)
        self.objects = {
            oid: Summary([r for r in rows if r[0]["object"] == oid]) for oid in origin
        }
        self.peak_kinetic_J = result.get("peak_kinetic_J", 0.0)
        self.seconds = result["steps"] * result["dt"]
        self._pieces = result.get("pieces", [])

    def part_pieces(self, kind, object_id=None) -> int:
        return sum(
            1
            for p in self._pieces
            if p["kind"] == kind and (not object_id or p["object"] == object_id)
        )

    def body_distance(self, match, object_id=None) -> float:
        """Farthest distance of a body whose USD path contains `match` (0 if none)."""
        return max(
            [
                0.0,
                *(
                    d
                    for b, _, d in self._rows
                    if isinstance(match, str)
                    and match in b["path"]
                    and (not object_id or b["object"] == object_id)
                ),
            ]
        )


def stats(result: dict) -> Stats:
    return Stats(result)


# ---------------------------------------------------------------- goals (game.js)
def _ge(v, need) -> bool:
    return _num(need) is not None and v >= need


def _goal(g: dict, st) -> dict:
    obj = g.get("object")
    s, of = (st.objects.get(obj), f" of {obj}") if obj else (st, "")
    if s is None:
        return {"ok": False, "text": f"unknown object {obj}", "v": None}
    t, r, f = g.get("type"), g.get("radius_m"), g.get("fraction")
    if t in ("mass_outside", "mass_inside"):
        v = s.mass_outside(r) if t == "mass_outside" else 1 - s.mass_outside(r)
        where = "beyond" if t == "mass_outside" else "within"
        return {
            "ok": _ge(v, f),
            "v": v,
            "text": f"{_pct(v)} of the mass{of} {where} {_js(r)} m (need {_pct(f)})",
        }
    if t == "part_pieces":
        v = st.part_pieces(g.get("kind"), obj)
        return {
            "ok": _ge(v, g.get("n")),
            "v": v,
            "text": f"{v} {_js(g.get('kind'))} pieces{of} (need {_js(g.get('n'))})",
        }
    if t == "body_distance":
        v, need = st.body_distance(g.get("match"), obj), g.get("distance_m")
        return {
            "ok": _ge(v, need),
            "v": v,
            "text": f"{_fixed(v)} m for {_js(g.get('match'))}{of} (need {_js(need)} m)",
        }
    if (
        t == "objects_cleared"
    ):  # at least n objects each pushed `fraction` of their mass beyond radius_m
        hit = sum(1 for o in st.objects.values() if _ge(o.mass_outside(r), f))
        text = f"{hit} objects with {_pct(f)} of their mass beyond {_js(r)} m (need {_js(g.get('n'))})"
        return {"ok": _ge(hit, g.get("n")), "v": hit, "text": text}
    return {"ok": False, "text": f"unknown goal type {_js(t)}", "v": None}


def evaluate(level: dict, st) -> list[dict]:
    """One {"ok", "text", "v"} per goal; a goal with `object` looks at that object only, else at the whole scene."""
    return [_goal(g, st) for g in level.get("goals") or []]


# ---------------------------------------------------------------- stars (progress.js)
class _Probe:
    """Results that measure 0 everywhere: a goal of a known type gets a value on it, an unknown type none."""

    def mass_outside(self, radius):
        return 0.0

    def part_pieces(self, kind, object_id=None):
        return 0

    def body_distance(self, match, object_id=None):
        return 0.0


class _ProbeObjects:
    def get(self, key, default=None):
        return _PROBE

    def values(self):
        return []


_PROBE = _Probe()
_PROBE.objects = _ProbeObjects()


@dataclass(frozen=True)
class Criterion:
    text: str
    check: Callable[[dict], dict]  # run {"charges", "yield_total", "st"} -> {"ok", "v"}


def criterion(s) -> Criterion | None:
    """One `stars:` entry, or None if not understood."""
    if not isinstance(s, dict):
        return None
    text = s.get("text") if isinstance(s.get("text"), str) and s.get("text") else None
    if (n := _num(s.get("charges_at_most"))) is not None:
        return Criterion(
            text or f"{_plural(n, 'charge')} or fewer",
            lambda r: {"ok": r["charges"] <= n, "v": _plural(r["charges"], "charge")},
        )
    if (y := _num(s.get("yield_at_most"))) is not None:
        return Criterion(
            text or f"Total yield {_js(y)} or less",
            lambda r: {
                "ok": r["yield_total"] <= y + EPS,
                "v": f"yield {_fixed(r['yield_total'])}",
            },
        )
    if (n := _num(s.get("score_at_least"))) is not None:
        return Criterion(
            text or f"Score {_js(n)} or more",
            lambda r: {"ok": r["st"].score >= n, "v": f"score {r['st'].score}"},
        )
    goal = s.get("goal")
    if isinstance(goal, dict) and _goal(goal, _PROBE)["v"] is not None:

        def check(r):
            g = _goal(goal, r["st"])
            return {
                "ok": g["ok"] and g["v"] is not None,
                "v": re.sub(r" \(need [^)]*\)$", "", g["text"]),
            }

        return Criterion(text or f"Extra goal: {_js(goal.get('type'))}", check)
    return None


def criteria(level: dict) -> list[Criterion]:
    """The level's star criteria; entries not understood are skipped (a typo costs a star, not the level)."""
    stars_ = level.get("stars")
    return [c for c in map(criterion, stars_ if isinstance(stars_, list) else []) if c]


def stars(
    level: dict, st, charges: int, yield_total: float
) -> tuple[int, int, list[dict]]:
    """(stars got, max stars, rows {"text", "ok", "v"}): 0 unless every goal is met, then 1 + criteria met."""
    win = all(r["ok"] for r in evaluate(level, st))
    run = {"charges": charges, "yield_total": yield_total, "st": st}
    rows = [{"text": c.text, **c.check(run)} for c in criteria(level)]
    return (1 + sum(1 for r in rows if r["ok"]) if win else 0), 1 + len(rows), rows


def show_hint(level: dict, failed_tries: int, win: bool = False) -> str | None:
    """The level's `hint:` for a failed run once failed_tries (this run included) reaches HINT_AFTER."""
    hint = level.get("hint")
    return (
        hint
        if not win and failed_tries >= HINT_AFTER and isinstance(hint, str) and hint
        else None
    )
