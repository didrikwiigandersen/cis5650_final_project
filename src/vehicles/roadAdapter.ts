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
export const ROAD_GPU_STRIDE = 48;
export const CONNECTOR_GPU_STRIDE = 208;

const CONNECTOR_LUT_PACKED_FLOATS = 36;
const GEOMETRY_EPSILON = 1e-4;
const MINIMUM_LENGTH_EPSILON = 1e-3;
const TURN_HANDLE_FRACTION = 2 / 3;

export interface PackedVehicleRoadData {
  /** One 48-byte record per road: 8 f32 followed by 4 u32. */
  readonly roads: ArrayBuffer;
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

function cubicPoint(controlPoints: readonly [Vec2, Vec2, Vec2, Vec2], t: number): Vec2 {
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

function cubicDerivative(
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

  const guardDistance = laneWidth + Math.hypot(6, 1.25) + MINIMUM_GAP;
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

    const dx = segment.end[0] - segment.start[0];
    const dz = segment.end[1] - segment.start[1];
    const measuredLength = Math.hypot(dx, dz);
    if (!(measuredLength > 0) || !closeEnough(segment.length, measuredLength)) {
      throw new RangeError(
        `Segment ${index} length (${segment.length}) does not match its endpoints (${measuredLength}).`,
      );
    }
    if (Math.abs(dx) > GEOMETRY_EPSILON && Math.abs(dz) > GEOMETRY_EPSILON) {
      throw new RangeError(`Segment ${index} is diagonal; only axis-aligned grid roads are supported.`);
    }
    if (segment.length < minimumSegmentLength) {
      throw new RangeError(
        `Segment ${index} is too short (${segment.length}); vehicle simulation requires at least ${minimumSegmentLength} m for two guards and a bus.`,
      );
    }

    const from = graph.intersections[segment.fromNodeId]!;
    const to = graph.intersections[segment.toNodeId]!;
    const nodeDx = to.position[0] - from.position[0];
    const nodeDz = to.position[1] - from.position[1];
    if (
      !closeEnough(Math.hypot(nodeDx, nodeDz), segment.length) ||
      (nodeDx * dx + nodeDz * dz <= 0) ||
      (Math.abs(nodeDx) > GEOMETRY_EPSILON && Math.abs(nodeDz) > GEOMETRY_EPSILON)
    ) {
      throw new RangeError(
        `Segment ${index} geometry is inconsistent with its intersection endpoints.`,
      );
    }

    validatedSegments.push({
      id: index,
      fromNodeId: segment.fromNodeId,
      toNodeId: segment.toNodeId,
      start: [segment.start[0], segment.start[1]],
      direction: [dx / measuredLength, dz / measuredLength],
      length: segment.length,
      speedLimit: segment.speedLimit,
    });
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
    const allOutgoing = graph.outgoingSegmentIds[incoming.toNodeId]!;
    if (allOutgoing.length === 0) {
      throw new RangeError(
        `Destination node ${incoming.toNodeId} of segment ${incoming.id} has no outgoing road.`,
      );
    }
    const nonReverse = allOutgoing.filter(
      (candidateId) => graph.segments[candidateId]!.toNodeId !== incoming.fromNodeId,
    );
    const candidates = nonReverse.length > 0 ? nonReverse : allOutgoing;
    const connectorOffset = transitionConnectorIds.length;

    for (const outgoingId of candidates) {
      const outgoing = validatedSegments[outgoingId]!;
      const p0: Vec2 = [
        incoming.start[0] + incoming.direction[0] * (incoming.length - laneWidth),
        incoming.start[1] + incoming.direction[1] * (incoming.length - laneWidth),
      ];
      const p1: Vec2 = [
        p0[0] + incoming.direction[0] * handleLength,
        p0[1] + incoming.direction[1] * handleLength,
      ];
      const p3: Vec2 = [
        outgoing.start[0] + outgoing.direction[0] * laneWidth,
        outgoing.start[1] + outgoing.direction[1] * laneWidth,
      ];
      const p2: Vec2 = [
        p3[0] - outgoing.direction[0] * handleLength,
        p3[1] - outgoing.direction[1] * handleLength,
      ];
      const controlPoints: readonly [Vec2, Vec2, Vec2, Vec2] = [p0, p1, p2, p3];
      const center = graph.intersections[incoming.toNodeId]!.position;
      for (const point of controlPoints) {
        validateControlPoint(point, center, laneWidth);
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

/** Returns the connector ID for a legal held intent, or `undefined`. */
export function connectorIdForTransition(
  roadData: VehicleRoadData,
  incomingSegmentId: number,
  outgoingSegmentId: number,
): number | undefined {
  const segment = roadData.segments[incomingSegmentId];
  if (!segment) return undefined;
  const end = segment.connectorOffset + segment.connectorCount;
  for (let offset = segment.connectorOffset; offset < end; offset++) {
    const connectorId = roadData.transitionConnectorIds[offset]!;
    if (roadData.connectors[connectorId]!.outgoingSegmentId === outgoingSegmentId) {
      return connectorId;
    }
  }
  return undefined;
}

function connectorParameterAtDistance(connector: VehicleConnector, distance: number): number {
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
    x = segment.start[0] + segment.direction[0] * state.s;
    z = segment.start[1] + segment.direction[1] * state.s;
    [dx, dz] = segment.direction;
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
    connectors,
    transitionConnectorIds: new Uint32Array(roadData.transitionConnectorIds).buffer,
  };
}
