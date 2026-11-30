import { vehicleProfile } from "./profiles";
import type { VehicleInitialState, VehicleRoadData, VehicleTypeId } from "./types";

export const NO_RESERVATION = 0xffffffff;
export const ZONE_MASK = 0xffff;
export const MASK_METADATA_BYTES = 32;
export const RESERVATION_WORDS = 8;
export const CONFLICT_GRID_SIZE = 4;
export const RESERVATION_SAFETY_MARGIN = 0.25;
export const DEFAULT_MASK_SAMPLE_SPACING = 0.25;

/** Columns increase along world +x; rows increase along world +z. */
export interface ConflictZoneGrid {
  readonly junctionId: number;
  readonly minX: number;
  readonly minZ: number;
  readonly cellSize: number;
}

export function conflictZoneMask(row: number, column: number): number {
  if (!Number.isInteger(row) || !Number.isInteger(column)
    || row < 0 || row >= CONFLICT_GRID_SIZE || column < 0 || column >= CONFLICT_GRID_SIZE) {
    throw new RangeError("Conflict-zone row and column must be integers from 0 to 3.");
  }
  return 1 << (row * CONFLICT_GRID_SIZE + column);
}

/** Expanded body dimensions for conservative swept-footprint generation. */
export function reservationFootprint(typeId: VehicleTypeId) {
  const profile = vehicleProfile(typeId);
  return {
    length: profile.length + 2 * RESERVATION_SAFETY_MARGIN,
    width: profile.width + 2 * RESERVATION_SAFETY_MARGIN
  };
}

/** Dense connector ID * 2 + vehicle class selects metadata. */
export interface MovementMaskTable {
  readonly junctionId: number;
  /** Index in masks, not a byte offset. */
  readonly maskOffset: number;
  readonly sampleCount: number;
  readonly progressStart: number;
  readonly sampleSpacing: number;
  readonly clearanceProgress: number;
}

export interface MovementMaskData {
  readonly tables: readonly MovementMaskTable[];
  readonly masks: Uint32Array;
  /** One shared grid per junction, indexed by junction ID; retained for visualization. */
  readonly grids: readonly ConflictZoneGrid[];
  /** Declares the footprint margin used by the geometry producer. */
  readonly safetyMargin: number;
}

export type IntersectionScheduler = "legacy" | "bitmask" | "per-zone";

export interface VehicleExecutionOptions {
  /** Default: bitmask. Uses whole-junction reservations when mask tables are omitted. */
  readonly scheduler?: IntersectionScheduler;
  readonly maskTables?: MovementMaskData;
  /** Requires timestamp-query on the supplied device. */
  readonly profileScheduler?: boolean;
  /** Junctions controlled by script when forecasting is disabled. */
  readonly controlledJunctionIds?: readonly number[];
  /** Each disjoint group gets its own winner from the shared GPU forecast batch. */
  readonly predictiveNeighborhoods?: readonly (readonly number[])[];
  /** Preload a queue on this road before placing the rest of the seeded population. */
  readonly preloadQueueRoadId?: number;
}

export interface VehicleReservation {
  readonly vehicleId: number;
  readonly junctionId: number;
  /** Retained across finishConnector, even when the vehicle chooses its next turn. */
  readonly connectorId: number;
  readonly remainingMask: number;
  readonly progress: number;
  readonly grantedTick: number;
  readonly outgoingSegmentId: number;
}

export interface JunctionReservationStats {
  readonly reservedMask: number;
  readonly activeReservations: number;
  readonly requests: number;
  readonly grants: number;
  readonly conflictRejections: number;
  readonly entryRejections: number;
}

/** Checks the storage contract; geometric sweep coverage must be validated by the producer. */
export function validateMovementMasks(data: MovementMaskData, roads: VehicleRoadData): void {
  if (data.safetyMargin !== RESERVATION_SAFETY_MARGIN) {
    throw new RangeError("Movement masks must use a 0.25 m footprint margin on every side.");
  }
  if (data.grids.length !== roads.junctionCount) {
    throw new RangeError("Provide one shared conflict grid per junction.");
  }
  data.grids.forEach((grid, junctionId) => {
    if (grid.junctionId !== junctionId || !Number.isFinite(grid.minX) || !Number.isFinite(grid.minZ)
      || !Number.isFinite(grid.cellSize) || grid.cellSize <= 0
      || !Number.isFinite(grid.minX + CONFLICT_GRID_SIZE * grid.cellSize)
      || !Number.isFinite(grid.minZ + CONFLICT_GRID_SIZE * grid.cellSize)) {
      throw new RangeError(`Invalid conflict grid for junction ${junctionId}.`);
    }
  });
  if (data.tables.length !== roads.connectors.length * 2) {
    throw new RangeError("Provide two mask tables per vehicle connector (car, bus).");
  }
  data.tables.forEach((table, index) => {
    const connector = roads.connectors[Math.floor(index / 2)];
    const end = table.maskOffset + table.sampleCount;
    if (table.junctionId !== connector.junctionId || !Number.isSafeInteger(table.maskOffset)
      || table.maskOffset < 0 || !Number.isSafeInteger(table.sampleCount) || table.sampleCount < 2
      || end > data.masks.length || table.progressStart !== 0
      || !Number.isFinite(table.sampleSpacing) || table.sampleSpacing <= 0
      || !Number.isFinite(table.clearanceProgress)
      || Math.abs(table.clearanceProgress - (table.sampleCount - 1) * table.sampleSpacing) > 1e-5
      || table.clearanceProgress < connector.arcLength) {
      throw new RangeError(`Invalid movement mask metadata at table ${index}.`);
    }
    // A vehicle can hold only one junction reservation at a time.
    const outgoing = roads.segments[connector.outgoingSegmentId];
    const nextEntrance = connector.arcLength + outgoing.length - 2 * roads.laneWidth;
    if (table.clearanceProgress >= nextEntrance) {
      throw new RangeError(`Mask table ${index} extends into the next intersection.`);
    }
    let previous = ZONE_MASK;
    for (let sample = table.maskOffset; sample < end; sample++) {
      const mask = data.masks[sample];
      if ((mask & ~ZONE_MASK) !== 0 || (mask & previous) !== mask) {
        throw new RangeError(`Table ${index} must contain monotone 16-bit remaining masks.`);
      }
      if (sample === table.maskOffset && mask === 0) {
        throw new RangeError(`Table ${index} needs a nonempty entry mask.`);
      }
      if (sample < end - 1 && mask === 0) {
        throw new RangeError(`Table ${index} must end at its first zero mask.`);
      }
      previous = mask;
    }
    if (previous !== 0) throw new RangeError(`Table ${index} needs a final zero mask.`);
  });
}

/** Internal header (16 bytes), then exact 32-byte handoff records, then u32 masks. */
export function packMovementMasks(data: MovementMaskData | undefined, roads: VehicleRoadData): ArrayBuffer {
  if (!data) {
    // Whole-junction fallback using the existing rear-clearance boundary.
    return new Uint32Array([4, 4, 1, 0]).buffer;
  }
  validateMovementMasks(data, roads);
  const metadataWords = MASK_METADATA_BYTES / 4;
  const maskBase = 4 + data.tables.length * metadataWords;
  const buffer = new ArrayBuffer((maskBase + data.masks.length) * 4);
  const u = new Uint32Array(buffer);
  const f = new Float32Array(buffer);
  u.set([4, maskBase, 0, data.tables.length]);
  data.tables.forEach((table, i) => {
    const offset = 4 + i * metadataWords;
    u.set([table.junctionId, table.maskOffset, table.sampleCount, 0], offset);
    f.set([table.progressStart, table.sampleSpacing, table.clearanceProgress, 0], offset + 4);
  });
  u.set(data.masks, maskBase);
  return buffer;
}

export function movementMaskAt(data: MovementMaskData, connectorId: number, typeId: VehicleTypeId, progress: number): number {
  const table = data.tables[connectorId * 2 + typeId];
  const index = Math.min(table.sampleCount - 1,
    Math.max(0, Math.floor((progress - table.progressStart) / table.sampleSpacing)));
  return data.masks[table.maskOffset + index];
}

/** Same coordinates used by WGSL: negative approach, connector distance, then exit extension. */
export function reservationProgress(roads: VehicleRoadData, state: VehicleInitialState, connectorId: number): number {
  const connector = roads.connectors[connectorId];
  if (state.phase === 1 && state.connectorId === connectorId) return state.s;
  if (state.phase === 0 && state.segmentId === connector.incomingSegmentId) {
    return state.s - (roads.segments[state.segmentId].length - roads.laneWidth);
  }
  if (state.phase === 0 && state.segmentId === connector.outgoingSegmentId) {
    return connector.arcLength + state.s - roads.laneWidth;
  }
  throw new RangeError("Vehicle is not on its reserved movement.");
}

export function remainingMask(roads: VehicleRoadData, data: MovementMaskData | undefined,
  state: VehicleInitialState, connectorId: number): number {
  const progress = reservationProgress(roads, state, connectorId);
  if (data) return movementMaskAt(data, connectorId, state.typeId, progress);
  const clearance = roads.connectors[connectorId].arcLength + roads.guardDistance
    - roads.laneWidth + (state.typeId === 1 ? 6 : 2.25) - 0.001;
  return progress < clearance ? ZONE_MASK : 0;
}

/** Header, per-junction list heads, 8-word vehicle records, then 8-word junction stats. */
export function packReservations(roads: VehicleRoadData, capacity: number,
  states: readonly VehicleInitialState[], data?: MovementMaskData,
  previousConnectorIds: readonly (number | undefined)[] = []): ArrayBuffer {
  const recordBase = 4 + roads.junctionCount;
  const statsBase = recordBase + capacity * RESERVATION_WORDS;
  const u = new Uint32Array(statsBase + roads.junctionCount * 8);
  const f = new Float32Array(u.buffer);
  u.set([capacity, roads.junctionCount, recordBase, statsBase]);
  u.fill(NO_RESERVATION, 4, recordBase);
  for (let id = 0; id < capacity; id++) u[recordBase + id * RESERVATION_WORDS] = NO_RESERVATION;
  const combined = new Uint32Array(roads.junctionCount);
  const exits = new Set<string>();
  states.forEach((state, id) => {
    if (state.ownedJunctionId === null) {
      if (state.phase === 1) throw new RangeError("A connector occupant needs an intersection reservation.");
      return;
    }
    const junctionId = state.ownedJunctionId;
    const road = roads.segments[state.segmentId];
    if (data && state.phase === 0 && road.fromNodeId === junctionId
      && previousConnectorIds[id] === undefined) {
      throw new RangeError("An exit-side mask fixture must specify reservedConnectorId.");
    }
    const connectorId = previousConnectorIds[id] ?? (state.phase === 1 || road.toNodeId === junctionId
      ? state.connectorId : roads.connectors.find(c => c.junctionId === junctionId
        && c.outgoingSegmentId === state.segmentId)?.id);
    const connector = connectorId === undefined ? undefined : roads.connectors[connectorId];
    if (!connector || connector.junctionId !== junctionId) throw new RangeError("Missing reserved connector.");
    const mask = remainingMask(roads, data, state, connector.id);
    if (!mask) return;
    const exitKey = `${junctionId}:${connector.outgoingSegmentId}`;
    if ((combined[junctionId] & mask) !== 0 || exits.has(exitKey)) {
      throw new RangeError("Initial reservations conflict or claim the same exit lane.");
    }
    combined[junctionId] |= mask;
    exits.add(exitKey);
    const base = recordBase + id * RESERVATION_WORDS;
    u.set([junctionId, connector.id, mask, NO_RESERVATION, 0, 0, connector.outgoingSegmentId, 0], base);
    f[base + 4] = reservationProgress(roads, state, connector.id);
  });
  return u.buffer;
}
