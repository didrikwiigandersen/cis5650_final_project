import { offsetPath, pathLength, samplePath } from "../city/geometry";
import type { RoadGraph } from "../city/types";
import { MINIMUM_GAP, VEHICLE_PROFILES } from "./profiles";
import type {
  Vec2,
  VehicleInitialState,
  VehiclePose,
  VehicleRoadData,
  VehicleRoadSegment,
  VehicleConnector,
} from "./types";

/** Number of equal-t intervals used by each cumulative cubic arc-length table. */
export const CONNECTOR_ARC_LUT_INTERVALS = 32;
export const ROAD_GPU_STRIDE = 64;
export const VEHICLE_BIN_SIZE = 12;
export const CONNECTOR_GPU_STRIDE = 208;

const CONNECTOR_LUT_PACKED_FLOATS = 36;
const GEOMETRY_EPSILON = 1e-4;
const MINIMUM_LENGTH_EPSILON = 1e-3;
const TURN_HANDLE_FRACTION = 2 / 3;

export interface PackedVehicleRoadData {
  /** One 64-byte record per road: 8 f32, 4 route IDs, 4 path/bin indices. */
  readonly roads: ArrayBuffer;
  readonly points: ArrayBuffer;
  readonly spatialBinCount: number;
  /** One 208-byte record per connector: 12 f32, 4 u32, then 36 f32. */
  readonly connectors: ArrayBuffer;
  /** Connector IDs flattened in the order described by each road record. */
  /** Packed u32 connector IDs, ready for a storage-buffer upload. */
  readonly transitionConnectorIds: ArrayBuffer;
}

function assertFinite(value: number, label: string): void {
  if (!Number.isFinite(value)) {
    throw new RangeError(`${label} must be finite.`);
  }
}

function assertIndex(value: number, length: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 0 || value >= length) {
    throw new RangeError(`${label} must be an integer in [0, ${length}).`);
  }
}

function assertVec2(value: readonly number[], label: string): void {
  if (value.length !== 2) {
    throw new TypeError(`${label} must contain exactly two coordinates.`);
  }
  assertFinite(value[0]!, `${label}[0]`);
  assertFinite(value[1]!, `${label}[1]`);
}

function closeEnough(a: number, b: number): boolean {
  return Math.abs(a - b) <= GEOMETRY_EPSILON * Math.max(1, Math.abs(a), Math.abs(b));
}

export function cubicPoint(controlPoints: readonly [Vec2, Vec2, Vec2, Vec2], t: number): Vec2 {
  const oneMinusT = 1 - t;
  const b0 = oneMinusT * oneMinusT * oneMinusT;
  const b1 = 3 * oneMinusT * oneMinusT * t;
  const b2 = 3 * oneMinusT * t * t;
  const b3 = t * t * t;
  return [
    b0 * controlPoints[0][0] +
      b1 * controlPoints[1][0] +
      b2 * controlPoints[2][0] +
      b3 * controlPoints[3][0],
    b0 * controlPoints[0][1] +
      b1 * controlPoints[1][1] +
      b2 * controlPoints[2][1] +
      b3 * controlPoints[3][1],
  ];
}

export function cubicDerivative(
  controlPoints: readonly [Vec2, Vec2, Vec2, Vec2],
  t: number,
): Vec2 {
  const oneMinusT = 1 - t;
  return [
    3 * oneMinusT * oneMinusT * (controlPoints[1][0] - controlPoints[0][0]) +
      6 * oneMinusT * t * (controlPoints[2][0] - controlPoints[1][0]) +
      3 * t * t * (controlPoints[3][0] - controlPoints[2][0]),
    3 * oneMinusT * oneMinusT * (controlPoints[1][1] - controlPoints[0][1]) +
      6 * oneMinusT * t * (controlPoints[2][1] - controlPoints[1][1]) +
      3 * t * t * (controlPoints[3][1] - controlPoints[2][1]),
  ];
}

function makeArcLengthLut(
  controlPoints: readonly [Vec2, Vec2, Vec2, Vec2],
): Float32Array<ArrayBuffer> {
  const lut = new Float32Array(CONNECTOR_ARC_LUT_INTERVALS + 1);
  let previous = controlPoints[0];
  let cumulative = 0;
  for (let sample = 1; sample <= CONNECTOR_ARC_LUT_INTERVALS; sample++) {
    const point = cubicPoint(controlPoints, sample / CONNECTOR_ARC_LUT_INTERVALS);
    cumulative += Math.hypot(point[0] - previous[0], point[1] - previous[1]);
    lut[sample] = cumulative;
    previous = point;
  }
  return lut;
}

function validateControlPoint(point: Vec2, center: Vec2, laneWidth: number): void {
  if (
    Math.abs(point[0] - center[0]) > laneWidth + GEOMETRY_EPSILON ||
    Math.abs(point[1] - center[1]) > laneWidth + GEOMETRY_EPSILON
  ) {
    throw new RangeError(
      "Road lane endpoints cannot be connected inside the destination junction square.",
    );
  }
}

/**
 * Validates the city graph and derives simulation-only roads, routing adjacency,
 * and constant-distance cubic junction connectors. Input lane endpoints are used
 * verbatim; they are already right-hand offset by the city generator.
 */
export function buildVehicleRoadData(graph: RoadGraph, laneWidth: number): VehicleRoadData {
  assertFinite(laneWidth, "laneWidth");
  const widestProfile = Math.max(...VEHICLE_PROFILES.map((profile) => profile.width));
  if (laneWidth < widestProfile) {
    throw new RangeError(
      `laneWidth (${laneWidth}) must fit the widest vehicle (${widestProfile}).`,
    );
  }
  if (graph.intersections.length === 0) {
    throw new RangeError("Road graph must contain at least one intersection.");
  }
  if (graph.segments.length === 0) {
    throw new RangeError("Road graph must contain at least one directed segment.");
  }
  if (graph.outgoingSegmentIds.length !== graph.intersections.length) {
    throw new RangeError(
      "outgoingSegmentIds must contain exactly one list per intersection.",
    );
  }

  for (let index = 0; index < graph.intersections.length; index++) {
    const node = graph.intersections[index]!;
    if (node.id !== index) {
      throw new RangeError(`Intersection ID ${node.id} must equal its array index ${index}.`);
    }
    assertVec2(node.position, `intersection ${index} position`);
  }

  const complex = graph.segments.some(segment => segment.path.length > 2 ||
    Math.abs(segment.end[0] - segment.start[0]) > GEOMETRY_EPSILON && Math.abs(segment.end[1] - segment.start[1]) > GEOMETRY_EPSILON);
  // Preserve grid behavior. Extra radial clearance protects rotated bus bodies
  // on diagonal/bent approaches as well as the larger connector envelope.
  const guardDistance = laneWidth + Math.hypot(6, 1.25) + MINIMUM_GAP + (complex ? 2 : 0);
  const longestVehicle = Math.max(...VEHICLE_PROFILES.map((profile) => profile.length));
  const minimumSegmentLength = 2 * guardDistance + longestVehicle + MINIMUM_LENGTH_EPSILON;
  const sourceMembership = new Uint8Array(graph.segments.length);
  const validatedSegments: Omit<
    VehicleRoadSegment,
    "connectorOffset" | "connectorCount"
  >[] = [];

  for (let index = 0; index < graph.segments.length; index++) {
    const segment = graph.segments[index]!;
    if (segment.id !== index) {
      throw new RangeError(`Segment ID ${segment.id} must equal its array index ${index}.`);
    }
    assertIndex(segment.fromNodeId, graph.intersections.length, `segment ${index} fromNodeId`);
    assertIndex(segment.toNodeId, graph.intersections.length, `segment ${index} toNodeId`);
    if (segment.fromNodeId === segment.toNodeId) {
      throw new RangeError(`Segment ${index} cannot begin and end at the same node.`);
    }
    assertVec2(segment.start, `segment ${index} start`);
    assertVec2(segment.end, `segment ${index} end`);
    assertFinite(segment.length, `segment ${index} length`);
    assertFinite(segment.speedLimit, `segment ${index} speedLimit`);
    if (segment.speedLimit <= 0) {
      throw new RangeError(`Segment ${index} speedLimit must be positive.`);
    }

    if (!closeEnough(segment.length, pathLength(segment.path))) {
      throw new RangeError(`Segment ${index} length does not match its polyline.`);
    }
    // City lanes stop at junction approaches. The vehicle engine uses full-road
    // coordinates for its guards, so reconstruct the untrimmed physical lane.
    const street = graph.streets[segment.streetId];
    if (!street) throw new RangeError(`Segment ${index} references a missing street.`);
    const centerline = segment.fromNodeId === street.fromNodeId ? street.centerline : [...street.centerline].reverse();
    const path = offsetPath(centerline, street.oneWay ? 0 : laneWidth / 2);
    const length = pathLength(path);
    if (length < minimumSegmentLength) {
      throw new RangeError(`Segment ${index} is too short (${length}); vehicle simulation requires at least ${minimumSegmentLength} m for two guards and a bus.`);
    }
    const direction = samplePath(path, length - laneWidth).direction;
    validatedSegments.push({ id: index, fromNodeId: segment.fromNodeId, toNodeId: segment.toNodeId,
      start: path[0], path, direction, length, speedLimit: segment.speedLimit });
  }

  for (let nodeId = 0; nodeId < graph.outgoingSegmentIds.length; nodeId++) {
    const outgoing = graph.outgoingSegmentIds[nodeId]!;
    if (!Array.isArray(outgoing)) {
      throw new TypeError(`outgoingSegmentIds[${nodeId}] must be an array.`);
    }
    const local = new Set<number>();
    for (const segmentId of outgoing) {
      assertIndex(segmentId, graph.segments.length, `outgoing segment at node ${nodeId}`);
      if (local.has(segmentId)) {
        throw new RangeError(`Node ${nodeId} lists segment ${segmentId} more than once.`);
      }
      local.add(segmentId);
      if (graph.segments[segmentId]!.fromNodeId !== nodeId) {
        throw new RangeError(
          `Node ${nodeId} lists segment ${segmentId}, whose source is node ${graph.segments[segmentId]!.fromNodeId}.`,
        );
      }
      sourceMembership[segmentId]++;
    }
  }
  for (let segmentId = 0; segmentId < sourceMembership.length; segmentId++) {
    if (sourceMembership[segmentId] !== 1) {
      throw new RangeError(
        `Segment ${segmentId} must occur exactly once in outgoingSegmentIds.`,
      );
    }
  }

  const connectors: VehicleConnector[] = [];
  const transitionConnectorIds: number[] = [];
  const segments: VehicleRoadSegment[] = [];
  const handleLength = laneWidth * TURN_HANDLE_FRACTION;

  for (const incoming of validatedSegments) {
    // Reuse the city's legal movement adjacency, including explicit dead-end turns.
    const candidates = graph.outgoingMovementIds[incoming.id].map(id => graph.movements[id].toSegmentId);
    const connectorOffset = transitionConnectorIds.length;

    for (const outgoingId of candidates) {
      const outgoing = validatedSegments[outgoingId]!;
      const entrance = samplePath(incoming.path, incoming.length - laneWidth);
      const exit = samplePath(outgoing.path, laneWidth);
      const p0 = entrance.position;
      const p1: Vec2 = [p0[0] + entrance.direction[0] * handleLength, p0[1] + entrance.direction[1] * handleLength];
      const p3 = exit.position;
      const p2: Vec2 = [p3[0] - exit.direction[0] * handleLength, p3[1] - exit.direction[1] * handleLength];
      const controlPoints: readonly [Vec2, Vec2, Vec2, Vec2] = [p0, p1, p2, p3];
      const center = graph.intersections[incoming.toNodeId]!.position;
      for (const point of controlPoints) {
        validateControlPoint(point, center, laneWidth * (complex ? 1.5 : 1));
      }
      const arcLengthLut = makeArcLengthLut(controlPoints);
      const arcLength = arcLengthLut[CONNECTOR_ARC_LUT_INTERVALS]!;
      if (!(arcLength > 0)) {
        throw new RangeError(
          `Transition from segment ${incoming.id} to ${outgoing.id} has zero length.`,
        );
      }

      const connector: VehicleConnector = {
        id: connectors.length,
        incomingSegmentId: incoming.id,
        outgoingSegmentId: outgoing.id,
        junctionId: incoming.toNodeId,
        controlPoints,
        arcLength,
        arcLengthLut,
      };
      connectors.push(connector);
      transitionConnectorIds.push(connector.id);
    }

    segments.push({
      ...incoming,
      connectorOffset,
      connectorCount: candidates.length,
    });
  }

  const carLength = VEHICLE_PROFILES[0].length;
  let maximumPopulation = 0;
  for (const segment of segments) {
    const usableLength = segment.length - 2 * guardDistance;
    maximumPopulation += Math.max(
      0,
      Math.floor((usableLength + MINIMUM_GAP + GEOMETRY_EPSILON) / (carLength + MINIMUM_GAP)),
    );
  }

  return {
    laneWidth,
    guardDistance,
    junctionCount: graph.intersections.length,
    segments,
    connectors,
    transitionConnectorIds: new Uint32Array(transitionConnectorIds),
    maximumPopulation,
  };
}

export function connectorParameterAtDistance(connector: VehicleConnector, distance: number): number {
  const clamped = Math.min(Math.max(distance, 0), connector.arcLength);
  if (clamped <= 0) return 0;
  if (clamped >= connector.arcLength) return 1;
  let sample = 0;
  while (
    sample + 1 < connector.arcLengthLut.length &&
    connector.arcLengthLut[sample + 1]! < clamped
  ) {
    sample++;
  }
  const before = connector.arcLengthLut[sample]!;
  const after = connector.arcLengthLut[sample + 1]!;
  const fraction = after > before ? (clamped - before) / (after - before) : 0;
  return (sample + fraction) / CONNECTOR_ARC_LUT_INTERVALS;
}

/** Pure host equivalent of the WGSL path-to-render-pose calculation. */
export function vehiclePoseAt(
  roadData: VehicleRoadData,
  state: Pick<VehicleInitialState, "typeId" | "segmentId" | "connectorId" | "phase" | "s">,
): VehiclePose {
  const profile = VEHICLE_PROFILES[state.typeId];
  if (!profile) throw new RangeError(`Unknown vehicle type ${state.typeId}.`);
  let x: number;
  let z: number;
  let dx: number;
  let dz: number;

  if (state.phase === 0) {
    const segment = roadData.segments[state.segmentId];
    if (!segment) throw new RangeError(`Unknown segment ${state.segmentId}.`);
    const sample = samplePath(segment.path, state.s);
    [x, z] = sample.position;
    [dx, dz] = sample.direction;
  } else {
    const connector = roadData.connectors[state.connectorId];
    if (!connector) throw new RangeError(`Unknown connector ${state.connectorId}.`);
    const t = connectorParameterAtDistance(connector, state.s);
    [x, z] = cubicPoint(connector.controlPoints, t);
    [dx, dz] = cubicDerivative(connector.controlPoints, t);
    if (Math.hypot(dx, dz) <= GEOMETRY_EPSILON) {
      dx = connector.controlPoints[3][0] - connector.controlPoints[0][0];
      dz = connector.controlPoints[3][1] - connector.controlPoints[0][1];
    }
  }

  return {
    x,
    y: 0.05 + profile.height / 2,
    z,
    heading: Math.atan2(dz, dx),
  };
}

/** Packs immutable road data into the exact compute-shader storage ABI. */
export function packVehicleRoadData(roadData: VehicleRoadData): PackedVehicleRoadData {
  const roads = new ArrayBuffer(roadData.segments.length * ROAD_GPU_STRIDE);
  const pointValues: number[] = [];
  let spatialBinCount = 0;
  const roadFloats = new Float32Array(roads);
  const roadUints = new Uint32Array(roads);
  for (const segment of roadData.segments) {
    const base = (segment.id * ROAD_GPU_STRIDE) / 4;
    roadFloats.set(
      [
        segment.start[0],
        segment.start[1],
        segment.direction[0],
        segment.direction[1],
        segment.length,
        segment.speedLimit,
        roadData.laneWidth,
        roadData.guardDistance,
      ],
      base,
    );
    roadUints.set(
      [segment.fromNodeId, segment.toNodeId, segment.connectorOffset, segment.connectorCount],
      base + 8,
    );
    const binCount = Math.max(1, Math.ceil(segment.length / VEHICLE_BIN_SIZE));
    roadUints.set([pointValues.length / 4, segment.path.length, 4 + spatialBinCount, binCount], base + 12);
    spatialBinCount += binCount;
    let distance = 0;
    segment.path.forEach((point, i) => {
      if (i) distance += Math.hypot(point[0] - segment.path[i - 1][0], point[1] - segment.path[i - 1][1]);
      pointValues.push(point[0], point[1], distance, 0);
    });
  }

  const connectors = new ArrayBuffer(roadData.connectors.length * CONNECTOR_GPU_STRIDE);
  const connectorFloats = new Float32Array(connectors);
  const connectorUints = new Uint32Array(connectors);
  for (const connector of roadData.connectors) {
    const base = (connector.id * CONNECTOR_GPU_STRIDE) / 4;
    connectorFloats.set(
      [
        connector.controlPoints[0][0],
        connector.controlPoints[0][1],
        connector.controlPoints[1][0],
        connector.controlPoints[1][1],
        connector.controlPoints[2][0],
        connector.controlPoints[2][1],
        connector.controlPoints[3][0],
        connector.controlPoints[3][1],
        connector.arcLength,
        0,
        0,
        0,
      ],
      base,
    );
    connectorUints.set(
      [
        connector.incomingSegmentId,
        connector.outgoingSegmentId,
        connector.junctionId,
        0,
      ],
      base + 12,
    );
    connectorFloats.fill(0, base + 16, base + 16 + CONNECTOR_LUT_PACKED_FLOATS);
    connectorFloats.set(connector.arcLengthLut, base + 16);
  }

  return {
    roads,
    points: new Float32Array(pointValues).buffer,
    spatialBinCount,
    connectors,
    transitionConnectorIds: new Uint32Array(roadData.transitionConnectorIds).buffer,
  };
}
