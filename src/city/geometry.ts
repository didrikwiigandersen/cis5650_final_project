import type { Vec2 } from "./types";

export function pathLength(path: readonly Vec2[]): number {
  let length = 0;
  for (let i = 1; i < path.length; i++) {
    length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
  }
  return length;
}

export function samplePath(path: readonly Vec2[], distance: number) {
  let remaining = Math.max(0, distance);
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i];
    const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (remaining <= length || i === path.length - 1) {
      const t = Math.min(1, remaining / length);
      return { position: [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t] as Vec2,
        direction: [(b[0] - a[0]) / length, (b[1] - a[1]) / length] as Vec2 };
    }
    remaining -= length;
  }
  throw new RangeError("A path needs at least two distinct points.");
}

export function trimPath(path: readonly Vec2[], trim: number): Vec2[] {
  const total = pathLength(path);
  const result: Vec2[] = [samplePath(path, trim).position];
  let distance = 0;
  for (let i = 1; i < path.length - 1; i++) {
    distance += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
    if (distance > trim && distance < total - trim) result.push(path[i]);
  }
  result.push(samplePath(path, total - trim).position);
  return result;
}

// Bounded miter offsets keep lane centers continuous around polyline bends.
export function offsetPath(path: readonly Vec2[], offset: number): Vec2[] {
  return path.map((p, i) => {
    const a = path[Math.max(0, i - 1)], b = path[Math.min(path.length - 1, i + 1)];
    const before = i === 0 ? [b[0] - p[0], b[1] - p[1]] : [p[0] - a[0], p[1] - a[1]];
    const after = i === path.length - 1 ? before : [b[0] - p[0], b[1] - p[1]];
    const l0 = Math.hypot(...before), l1 = Math.hypot(...after);
    const nx = -before[1] / l0 - after[1] / l1;
    const nz = before[0] / l0 + after[0] / l1;
    const n = Math.hypot(nx, nz);
    if (n < 1e-6) throw new RangeError("Street paths cannot double back at a bend.");
    const scale = offset / Math.max(0.5, (nx / n) * (-after[1] / l1) + (nz / n) * (after[0] / l1));
    return [p[0] + nx / n * scale, p[1] + nz / n * scale];
  });
}

export function pointSegmentDistance(p: Vec2, a: Vec2, b: Vec2): number {
  const dx = b[0] - a[0], dz = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz)));
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dz);
}

export function pointInPolygon([x, z]: Vec2, polygon: readonly Vec2[]): boolean {
  let inside = false;
  for (let i = 0, previous = polygon.length - 1; i < polygon.length; previous = i++) {
    const [ax, az] = polygon[previous];
    const [bx, bz] = polygon[i];
    if ((az > z) !== (bz > z) && x < ax + (bx - ax) * (z - az) / (bz - az)) inside = !inside;
  }
  return inside;
}

export function segmentsIntersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2): boolean {
  const epsilon = 1e-6;
  if (Math.max(a[0], b[0]) + epsilon < Math.min(c[0], d[0]) || Math.max(c[0], d[0]) + epsilon < Math.min(a[0], b[0]) ||
      Math.max(a[1], b[1]) + epsilon < Math.min(c[1], d[1]) || Math.max(c[1], d[1]) + epsilon < Math.min(a[1], b[1])) return false;
  const cross = (p: Vec2, q: Vec2, r: Vec2) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  return cross(a, b, c) * cross(a, b, d) <= epsilon && cross(c, d, a) * cross(c, d, b) <= epsilon;
}
