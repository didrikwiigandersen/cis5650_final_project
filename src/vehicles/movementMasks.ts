import type { RoadGraph } from "../city/types";
import { vehicleProfile } from "./profiles";
import {
  connectorParameterAtDistance,
  cubicDerivative,
  cubicPoint,
} from "./roadAdapter";
import {
  CONFLICT_GRID_SIZE,
  DEFAULT_MASK_SAMPLE_SPACING as SPACING,
  RESERVATION_SAFETY_MARGIN,
  conflictZoneMask,
  reservationFootprint,
  validateMovementMasks,
  type ConflictZoneGrid,
  type MovementMaskData,
  type MovementMaskTable,
} from "./reservations";
import type {
  Vec2,
  VehicleConnector,
  VehicleRoadData,
  VehicleRoadSegment,
  VehicleTypeId,
} from "./types";

const POSITION_PAD = 0.002;
const PROGRESS_PAD = 0.002;
const CURVE_SUBDIVISIONS = 4;

function difference(a: Vec2, b: Vec2): Vec2 {
  return [b[0] - a[0], b[1] - a[1]];
}

// Sizes one shared 4x4 gid junction
/**
 * 
 * All movements through a junction has to agree on where each bit is in world space otherwise two masks
 * could use the same bit to refer to different places of the road
 * 
 * @param graph 
 * @param roads 
 * @returns 
 */
function makeGrids(
  graph: RoadGraph,
  roads: VehicleRoadData,
): ConflictZoneGrid[] {
  const radii = graph.intersections.map(() => graph.junctionRadius);
  const bus = reservationFootprint(1);
  const bodyRadius = Math.hypot(bus.length / 2, bus.width / 2);

  for (const connector of roads.connectors) {
    const id = connector.junctionId;
    const [x, z] = graph.intersections[id].position;

    // The control-point hull contains the entire center trajectory
    for (const [px, pz] of connector.controlPoints) {
      const extent = Math.max(Math.abs(px - x), Math.abs(pz - z));
      radii[id] = Math.max(radii[id], extent + bodyRadius + POSITION_PAD);
    }
  }

  return graph.intersections.map(({ id, position: [x, z] }) => ({
    junctionId: id,
    minX: x - radii[id],
    minZ: z - radii[id],
    cellSize: (2 * radii[id]) / CONFLICT_GRID_SIZE,
  }));
}

/**
 *
 * Builds an aabb around every position the vehicles padded rectangle could occupy over a small path piece
 * => marks intersected grid cells. To avoid intersections, it also can include an extra corner cell, which
 * might be inefficient but prioritizes "safety"
 * 
 * @param grid 
 * @param centers 
 * @param tangents 
 * @param halfLength 
 * @param halfWidth 
 * @returns 
 */
function sweepMask(
  grid: ConflictZoneGrid,
  centers: readonly Vec2[],
  tangents: readonly Vec2[],
  halfLength: number,
  halfWidth: number,
): number {
  const radius = Math.hypot(halfLength, halfWidth);
  let extentX = radius;
  let extentZ = radius;

  const [dx, dz] = tangents[0];
  const tangentLength = Math.hypot(dx, dz);
  if (tangentLength > 1e-9) {
    const forwardX = dx / tangentLength;
    const forwardZ = dz / tangentLength;
    let maxAngle = 0;

    for (const [tx, tz] of tangents) {
      const dot = forwardX * tx + forwardZ * tz;
      if (dot <= 1e-9) {
        // Use the full body radius if the tangent cone is too wide
        maxAngle = Math.PI;
        break;
      }
      const cross = forwardX * tz - forwardZ * tx;
      maxAngle = Math.max(maxAngle, Math.abs(Math.atan2(cross, dot)));
    }

    const rotationPad = 2 * radius * Math.sin(maxAngle / 2);
    extentX = Math.min(
      radius,
      halfLength * Math.abs(forwardX) +
        halfWidth * Math.abs(forwardZ) +
        rotationPad,
    );
    extentZ = Math.min(
      radius,
      halfLength * Math.abs(forwardZ) +
        halfWidth * Math.abs(forwardX) +
        rotationPad,
    );
  }

  const minX = Math.min(...centers.map(([x]) => x)) - extentX - POSITION_PAD;
  const maxX = Math.max(...centers.map(([x]) => x)) + extentX + POSITION_PAD;
  const minZ = Math.min(...centers.map(([, z]) => z)) - extentZ - POSITION_PAD;
  const maxZ = Math.max(...centers.map(([, z]) => z)) + extentZ + POSITION_PAD;

  let mask = 0;
  for (let row = 0; row < CONFLICT_GRID_SIZE; row++) {
    const z = grid.minZ + row * grid.cellSize;
    if (maxZ < z || minZ > z + grid.cellSize) {
        continue
    };

    for (let column = 0; column < CONFLICT_GRID_SIZE; column++) {
      const x = grid.minX + column * grid.cellSize;
      if (maxX < x || minX > x + grid.cellSize) {
        continue
      };
      mask |= conflictZoneMask(row, column);
    }
  }
  return mask;
}

/**
 * .
 * [lo, hi] distance interval -> via connector arc length it converts path to bezier.
 * Then splits the interval into pieces to check along with better acc
 * 
 * @param grid 
 * @param connector 
 * @param lo 
 * @param hi 
 * @param halfLength 
 * @param halfWidth 
 * @returns 
 */
function connectorSweep(
  grid: ConflictZoneGrid,
  connector: VehicleConnector,
  lo: number,
  hi: number,
  halfLength: number,
  halfWidth: number,
): number {
  const curve = connector.controlPoints;
  const first = connectorParameterAtDistance(connector, lo);
  const last = connectorParameterAtDistance(connector, hi);
  const step = (last - first) / CURVE_SUBDIVISIONS;
  let mask = 0;

  for (let i = 0; i < CURVE_SUBDIVISIONS; i++) {
    const t0 = first + i * step;
    const t1 = i === CURVE_SUBDIVISIONS - 1 ? last : first + (i + 1) * step;
    const scale = (t1 - t0) / 3;
    const p0 = cubicPoint(curve, t0);
    const p3 = cubicPoint(curve, t1);
    const d0 = cubicDerivative(curve, t0);
    const d1 = cubicDerivative(curve, t1);
    const p1: Vec2 = [p0[0] + scale * d0[0], p0[1] + scale * d0[1]];
    const p2: Vec2 = [p3[0] - scale * d1[0], p3[1] - scale * d1[1]];

    // Center and tangent bounds cover the whole cubic piece.
    mask |= sweepMask(
      grid,
      [p0, p1, p2, p3],
      [difference(p0, p1), difference(p1, p2), difference(p2, p3)],
      halfLength,
      halfWidth,
    );
  }

  return mask;
}

function roadSweep(
  grid: ConflictZoneGrid,
  road: VehicleRoadSegment,
  lo: number,
  hi: number,
  halfLength: number,
  halfWidth: number,
): number {
  let distance = 0;
  let mask = 0;

  // Clip to each edge so a bend includes the footprints on both sides
  for (let i = 1; i < road.path.length; i++) {
    const a = road.path[i - 1];
    const b = road.path[i];
    const [dx, dz] = difference(a, b);
    const length = Math.hypot(dx, dz);
    if (length === 0) continue;

    const edgeEnd = distance + length;
    const start = Math.max(lo, distance);
    const end = Math.min(hi, edgeEnd);
    if (start <= end) {
      const u = (start - distance) / length;
      const v = (end - distance) / length;
      mask |= sweepMask(
        grid,
        [
          [a[0] + u * dx, a[1] + u * dz],
          [a[0] + v * dx, a[1] + v * dz],
        ],
        [[dx, dz]],
        halfLength,
        halfWidth,
      );
    }

    if (edgeEnd > hi) break;
    distance = edgeEnd;
  }
  return mask;
}

/**
 * 
 * Generates the reservation masks for one vehicle type crossing a junction.
 * At each step along the path, store the junction cells the vehicle
 * could still touch -> release each cell after the whole vehicle clears it.
 * 
 * @param roads 
 * @param grid 
 * @param connector 
 * @param typeId 
 * @returns 
 */
function remainingMasks(
  roads: VehicleRoadData,
  grid: ConflictZoneGrid,
  connector: VehicleConnector,
  typeId: VehicleTypeId,
): Uint32Array {
  const incoming = roads.segments[connector.incomingSegmentId];
  const outgoing = roads.segments[connector.outgoingSegmentId];
  const footprint = reservationFootprint(typeId);
  const halfLength = footprint.length / 2;
  const halfWidth = footprint.width / 2;
  const connectorEnd = connector.arcLength;
  const exitStart = roads.laneWidth;
  const nextEntrance = connectorEnd + outgoing.length - 2 * exitStart;
  const swept = new Uint32Array(Math.ceil(nextEntrance / SPACING));

  for (let i = 0; i < swept.length; i++) {
    const lo = Math.max(0, i * SPACING - PROGRESS_PAD);
    const hi = Math.min(nextEntrance, (i + 1) * SPACING + PROGRESS_PAD);

    if (lo < connectorEnd) {
      swept[i] |= connectorSweep(
        grid,
        connector,
        lo,
        Math.min(hi, connectorEnd),
        halfLength,
        halfWidth,
      );
    }
    if (hi >= connectorEnd) {
      swept[i] |= roadSweep(
        grid,
        outgoing,
        exitStart + Math.max(0, lo - connectorEnd),
        exitStart + hi - connectorEnd,
        halfLength,
        halfWidth,
      );
    }
  }

  // A grant can happen up to one metre before the stop line
  // Negative connector progress reads sample zero in the shader
  // Idea: firstGrant is the EARLIEST vehicle-center posiition along the incoming lane where that permission can be given.
  // Rule: vehicle can request permission when its front bumper is within 1 meter of the stop line
  // scheduler grants permission to enter the intersection based on these
  const firstGrant =
    incoming.length -
    roads.guardDistance -
    vehicleProfile(typeId).length / 2 -
    1;
  swept[0] |= roadSweep(
    grid,
    incoming,
    Math.max(0, firstGrant - PROGRESS_PAD),
    incoming.length - roads.laneWidth,
    halfLength,
    halfWidth,
  );

  let zeroIndex = swept.length;
  while (zeroIndex > 0 && swept[zeroIndex - 1] === 0){
     zeroIndex--;
  }

  if (
    zeroIndex * SPACING < connectorEnd ||
    zeroIndex * SPACING >= nextEntrance
  ) {
    throw new RangeError(
      `Connector ${connector.id}, class ${typeId} has no valid clearance sample.`,
    );
  }

  const remaining = new Uint32Array(zeroIndex + 1);
  for (let i = zeroIndex - 1; i >= 0; i--) {
    remaining[i] = swept[i] | remaining[i + 1];
  }
  return remaining;
}

export function buildMovementMaskData(
  graph: RoadGraph,
  roads: VehicleRoadData,
): MovementMaskData {
  const grids = makeGrids(graph, roads);
  const tables: MovementMaskTable[] = [];
  const chunks: Uint32Array[] = [];
  let maskCount = 0;

  for (const connector of roads.connectors) {
    for (const typeId of [0, 1] as const) {
      const masks = remainingMasks(
        roads,
        grids[connector.junctionId],
        connector,
        typeId,
      );
      tables[connector.id * 2 + typeId] = {
        junctionId: connector.junctionId,
        maskOffset: maskCount,
        sampleCount: masks.length,
        progressStart: 0,
        sampleSpacing: SPACING,
        clearanceProgress: (masks.length - 1) * SPACING,
      };
      chunks.push(masks);
      maskCount += masks.length;
    }
  }

  const masks = new Uint32Array(maskCount);
  let offset = 0;
  for (const chunk of chunks) {
    masks.set(chunk, offset);
    offset += chunk.length;
  }

  const data = {
    grids,
    tables,
    masks,
    safetyMargin: RESERVATION_SAFETY_MARGIN,
  };
  validateMovementMasks(data, roads);
  return data;
}
