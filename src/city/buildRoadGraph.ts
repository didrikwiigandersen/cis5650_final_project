import { offsetPath, pathLength, samplePath, trimPath, segmentsIntersect } from "./geometry";
import type { IntersectionMovement, NetworkInput, RoadGraph, RoadSegment, Street, Vec2 } from "./types";

// At-grade crossings must be split at an explicit node so traffic cannot pass
// through an unmodelled intersection. Elevation/grade separation is not modelled.
export function buildRoadGraph(input: NetworkInput): RoadGraph {
  if (!Number.isFinite(input.laneWidth) || input.laneWidth <= 0) throw new RangeError("Lane width must be positive.");
  if (input.nodes.length < 2 || input.streets.length === 0) throw new RangeError("A network needs nodes and streets.");
  const intersections = input.nodes.map((node, id) => {
    if (!node.position.every(Number.isFinite)) throw new RangeError("Node positions must be finite.");
    return { ...node, id, position: [...node.position] as Vec2, boundary: node.boundary ?? false };
  });
  const junctionRadius = input.laneWidth * 2;
  const streets: Street[] = [];
  const segments: RoadSegment[] = [];
  const outgoingSegmentIds = intersections.map((): number[] => []);
  for (const spec of input.streets) {
    const from = intersections[spec.fromNodeId], to = intersections[spec.toNodeId];
    if (!from || !to || from === to) throw new RangeError("Invalid street endpoints.");
    const centerline = (spec.centerline ?? [from.position, to.position]).map(p => [...p] as Vec2);
    if (centerline.length < 2 || centerline.some(p => !p.every(Number.isFinite))) throw new RangeError("Invalid street path.");
    if (Math.hypot(centerline[0][0] - from.position[0], centerline[0][1] - from.position[1]) > 1e-4 ||
        Math.hypot(centerline.at(-1)![0] - to.position[0], centerline.at(-1)![1] - to.position[1]) > 1e-4) throw new RangeError("Street paths must start and end at their nodes.");
    for (let i = 1; i < centerline.length; i++) {
      if (Math.hypot(centerline[i][0] - centerline[i - 1][0], centerline[i][1] - centerline[i - 1][1]) < 1e-4) throw new RangeError("Duplicate street path points.");
    }
    if (pathLength(centerline) <= 2 * junctionRadius + 8) throw new RangeError("Streets must leave at least 8m between intersection approaches.");
    const speedLimit = spec.speedLimit ?? 11.17;
    if (!Number.isFinite(speedLimit) || speedLimit <= 0 || speedLimit > 30) throw new RangeError("Speed limits must be in (0, 30] m/s.");
    const street: Street = { id: streets.length, fromNodeId: from.id, toNodeId: to.id, centerline, laneWidth: input.laneWidth, oneWay: spec.oneWay ?? false };
    streets.push(street);
    const trimmed = trimPath(centerline, junctionRadius);
    function addLane(reverse: boolean) {
      const path = offsetPath(reverse ? [...trimmed].reverse() : trimmed, street.oneWay ? 0 : input.laneWidth / 2);
      const lane: RoadSegment = { id: segments.length, streetId: street.id,
        fromNodeId: reverse ? to.id : from.id, toNodeId: reverse ? from.id : to.id,
        start: path[0], end: path.at(-1)!, path, length: pathLength(path), speedLimit, laneIndex: 0 };
      segments.push(lane);
      outgoingSegmentIds[lane.fromNodeId].push(lane.id);
    }
    addLane(false);
    if (!street.oneWay) addLane(true);
  }
  const movements: IntersectionMovement[] = [];
  validateCrossings(streets, intersections.map(node => node.position));
  const outgoingMovementIds = segments.map((): number[] => []);
  for (const incoming of segments) {
    const candidates = outgoingSegmentIds[incoming.toNodeId].map(id => segments[id]);
    const withoutUTurn = candidates.filter(lane => lane.streetId !== incoming.streetId);
    for (const outgoing of (withoutUTurn.length ? withoutUTurn : candidates)) {
      const a = incoming.end, b = outgoing.start;
      const inDir = samplePath(incoming.path, incoming.length).direction;
      const outDir = samplePath(outgoing.path, 0).direction;
      const handle = junctionRadius * 0.9;
      const c: Vec2 = [a[0] + inDir[0] * handle, a[1] + inDir[1] * handle];
      const d: Vec2 = [b[0] - outDir[0] * handle, b[1] - outDir[1] * handle];
      const path: Vec2[] = [];
      for (let step = 0; step <= 16; step++) {
        const t = step / 16, u = 1 - t;
        path.push([u ** 3 * a[0] + 3 * u * u * t * c[0] + 3 * u * t * t * d[0] + t ** 3 * b[0],
          u ** 3 * a[1] + 3 * u * u * t * c[1] + 3 * u * t * t * d[1] + t ** 3 * b[1]]);
      }
      const movement = { id: movements.length, nodeId: incoming.toNodeId, fromSegmentId: incoming.id, toSegmentId: outgoing.id, path, length: pathLength(path) };
      movements.push(movement);
      outgoingMovementIds[incoming.id].push(movement.id);
    }
  }
  return { intersections, streets, segments, outgoingSegmentIds, movements, outgoingMovementIds, junctionRadius };
}

function validateCrossings(streets: readonly Street[], nodes: readonly Vec2[]) {
  const same = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-5;
  for (let i = 0; i < streets.length; i++) {
    const a = streets[i];
    for (let j = i; j < streets.length; j++) {
      const b = streets[j];
      const shared = [a.fromNodeId, a.toNodeId].filter(id => id === b.fromNodeId || id === b.toNodeId);
      for (let p = 1; p < a.centerline.length; p++) for (let q = 1; q < b.centerline.length; q++) {
        if (i === j && Math.abs(p - q) <= 1) continue;
        const a0 = a.centerline[p - 1], a1 = a.centerline[p], b0 = b.centerline[q - 1], b1 = b.centerline[q];
        if (!segmentsIntersect(a0, a1, b0, b1)) continue;
        const validJunction = i !== j && shared.some(id => {
          const node = nodes[id];
          if (!(same(a0, node) || same(a1, node)) || !(same(b0, node) || same(b1, node))) return false;
          const endA = same(a0, node) ? a1 : a0, endB = same(b0, node) ? b1 : b0;
          const ax = endA[0] - node[0], az = endA[1] - node[1], bx = endB[0] - node[0], bz = endB[1] - node[1];
          return Math.abs(ax * bz - az * bx) > 1e-5 || ax * bx + az * bz < 0;
        });
        if (!validJunction) throw new RangeError("Street crossings/overlaps must be split into distinct streets at a shared intersection node.");
      }
    }
  }
}
