// Seeded randomness. Every random choice in the game comes from here so that "Again" replays exactly.

/** Mulberry32: small, fast 32-bit PRNG returning floats in [0, 1). */
export function mulberry32(a) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** FNV-1a hash of a string, optionally continuing from `h`. */
export function hashString(s, h = 0x811c9dc5) {
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}

/** Independent stream per (seed, key): objects in a scene get their own stream, so adding or removing one object
 *  never changes how another object breaks. */
export const rngFor = (seed, key) => mulberry32(hashString(key, hashString(String(seed >>> 0))));
