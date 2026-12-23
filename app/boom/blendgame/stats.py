"""Results of a boom-sim run (result.json), in pure stdlib Python (also runs in Blender's Python): a port of
`Sim.stats()` of app/boom/web/physics.js with the same formulas (score = round(100 * rms spread * log2(1 + effective
pieces)), JS rounding).

    stats(result) -> Stats    whole-scene Summary + .objects {id: Summary}, .peak_kinetic_J, .seconds
"""

import math


def js_round(x: float) -> int:
    return math.floor(x + 0.5)  # Math.round: halves round up, also for negatives


# ---------------------------------------------------------------- stats (physics.js)
class Summary:
    """Bodies, pieces, mass, effective_pieces, spread_rms_m, max_distance_m and score of some bodies."""

    def __init__(self, rows):
        # rows: (body, mass, horizontal distance from its object's origin)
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


class Stats(Summary):
    """The whole scene, plus objects {id: Summary}, peak_kinetic_J and seconds."""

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


def stats(result: dict) -> Stats:
    return Stats(result)
