// Scene = list of object instances + charges. The sandbox uses a one-object scene; challenge levels and future
// multi-object scenes use the same format (game-plan.md section 6).
//
// {
//   seed: 42,
//   objects: [{id: "tv1", asset: "monitor_c01", pose: {pos: [x, y, z], yaw: degrees, rot?: [x, y, z, w]}}],
//   charges: [{object: "tv1", chunk: "c12", point: [x, y, z], normal: [x, y, z], type: "blast", yield: 1.0}]
// }
// Optional charge.inside: true = the point is inside the object (normal = reversed view ray).
// Optional pose.mount: "ceiling" | "wall" = the object hangs there (rigid until a blast tears it off). pos[1] is always the
// height of the object's lowest point (> 0 for stacked and hung objects).
// Optional room: {size_m: [x, z], height_m} = floor area and height of the walled room centred on the origin that keeps
// the debris in (default DEFAULT_ROOM). Every object's pose.pos must lie inside it.
// Charge point and normal are in the asset's own frame (glTF Y-up, meters), on the chunk's surface.

export const CHARGE_TYPES = ["blast", "shaped"];
export const MAX_YIELD = 5;
export const DEFAULT_ROOM = { size_m: [12, 12], height_m: 4 };
const ROOM_MIN = 1, ROOM_MAX = 100;  // m, any side

/** The scene's room (the default when the scene does not say). */
export const roomOf = (s) => s.room ?? DEFAULT_ROOM;

/** pos ([x, y, z]) moved so its horizontal distance to every wall is at least `margin` m. */
export function clampToRoom(scene, pos, margin) {
  const [sx, sz] = roomOf(scene).size_m, mx = Math.max(sx / 2 - margin, 0), mz = Math.max(sz / 2 - margin, 0);
  return [Math.min(Math.max(pos[0], -mx), mx), pos[1], Math.min(Math.max(pos[2], -mz), mz)];
}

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
  const room = roomOf(s), inRange = (v) => Number.isFinite(v) && v >= ROOM_MIN && v <= ROOM_MAX;
  const roomOk = room && Array.isArray(room.size_m) && room.size_m.length === 2 && room.size_m.every(inRange) && inRange(room.height_m);
  if (!roomOk) errs.push(`room needs size_m [x, z] and height_m, each ${ROOM_MIN}..${ROOM_MAX} m`);
  const ids = new Set();
  for (const o of s.objects || []) {
    if (typeof o.id !== "string" || !/^[A-Za-z0-9_-]+$/.test(o.id)) errs.push(`object id ${JSON.stringify(o.id)} must be letters, digits, _ or -`);
    else if (ids.has(o.id)) errs.push(`object id ${o.id} is used twice`);
    ids.add(o.id);
    if (!assets.includes(o.asset)) errs.push(`object ${o.id}: unknown asset ${o.asset}; available: ${assets.join(", ")}`);
    if (!o.pose || !isVec3(o.pose.pos) || !Number.isFinite(o.pose.yaw ?? 0)) errs.push(`object ${o.id}: pose needs pos [x, y, z] and yaw`);
    else if (roomOk && (Math.abs(o.pose.pos[0]) >= room.size_m[0] / 2 || Math.abs(o.pose.pos[2]) >= room.size_m[1] / 2)) errs.push(`object ${o.id}: pose.pos must be inside the room`);
    if (![undefined, "ceiling", "wall"].includes(o.pose?.mount)) errs.push(`object ${o.id}: pose.mount must be "ceiling" or "wall"`);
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
