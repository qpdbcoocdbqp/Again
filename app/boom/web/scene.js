// Scene = list of object instances + charges. The sandbox uses a one-object scene; challenge levels and future
// multi-object scenes use the same format (game-plan.md section 6).
//
// {
//   seed: 42,
//   objects: [{id: "tv1", asset: "TV_a01", pose: {pos: [x, y, z], yaw: degrees, rot?: [x, y, z, w]}}],
//   charges: [{object: "tv1", chunk: "c12", point: [x, y, z], normal: [x, y, z], type: "blast", yield: 1.0}]
// }
// Optional charge.inside: true = the point is inside the object (normal = reversed view ray).
// Charge point and normal are in the asset's own frame (glTF Y-up, meters), on the chunk's surface.

export const CHARGE_TYPES = ["blast", "shaped"];
export const MAX_YIELD = 5;

/** Runtime id of a piece: object id + chunk node, so two instances of one asset never collide ("tv1/c12"). */
export const pieceId = (objectId, node) => `${objectId}/${node}`;

export function singleObjectScene(asset, seed) {
  return { seed, objects: [{ id: "obj1", asset, pose: { pos: [0, 0, 0], yaw: 0 } }], charges: [] };
}

const isVec3 = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);

/** Problems with a scene (empty list = valid). `assets`: names of the assets the server offers. */
export function validateScene(s, assets) {
  const errs = [];
  if (!s || typeof s !== "object") return ["scene must be an object"];
  if (!Number.isInteger(s.seed) || s.seed < 0 || s.seed >= 2 ** 32) errs.push("seed must be an integer in 0..4294967295");
  if (!Array.isArray(s.objects) || !s.objects.length) errs.push("scene needs at least one object");
  const ids = new Set();
  for (const o of s.objects || []) {
    if (typeof o.id !== "string" || !/^[A-Za-z0-9_-]+$/.test(o.id)) errs.push(`object id ${JSON.stringify(o.id)} must be letters, digits, _ or -`);
    else if (ids.has(o.id)) errs.push(`object id ${o.id} is used twice`);
    ids.add(o.id);
    if (!assets.includes(o.asset)) errs.push(`object ${o.id}: unknown asset ${o.asset}; available: ${assets.join(", ")}`);
    if (!o.pose || !isVec3(o.pose.pos) || !Number.isFinite(o.pose.yaw ?? 0)) errs.push(`object ${o.id}: pose needs pos [x, y, z] and yaw`);
    const r = o.pose?.rot;  // optional tilt, a unit quaternion [x, y, z, w]; orientation = q_yaw(yaw) * rot
    if (r !== undefined && !(Array.isArray(r) && r.length === 4 && r.every(Number.isFinite) && Math.abs(Math.hypot(...r) - 1) < 1e-3))
      errs.push(`object ${o.id}: pose.rot must be a unit quaternion [x, y, z, w]`);
  }
  for (const [i, c] of (s.charges || []).entries()) {
    if (!ids.has(c.object)) errs.push(`charge ${i}: unknown object ${c.object}`);
    if (!CHARGE_TYPES.includes(c.type)) errs.push(`charge ${i}: type must be one of ${CHARGE_TYPES.join(", ")}`);
    if (!(c.yield > 0 && c.yield <= MAX_YIELD)) errs.push(`charge ${i}: yield must be in (0, ${MAX_YIELD}]`);
    if (!isVec3(c.point) || !isVec3(c.normal)) errs.push(`charge ${i}: point and normal must be [x, y, z]`);
    if (c.inside !== undefined && typeof c.inside !== "boolean") errs.push(`charge ${i}: inside must be true or false`);
  }
  return errs;
}
