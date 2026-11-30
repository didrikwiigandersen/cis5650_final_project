import { BUS_TYPE_ID, CAR_TYPE_ID, MINIMUM_GAP, VEHICLE_PROFILES } from "./profiles";
import type {
  VehicleInitialState,
  VehiclePopulation,
  VehicleRoadData,
  VehicleSpawnOptions,
  VehicleTypeId,
} from "./types";

const FIT_EPSILON = 1e-6;

interface RandomState {
  value: number;
}

function mix32(value: number): number {
  let mixed = value >>> 0;
  mixed = Math.imul(mixed ^ (mixed >>> 16), 0x7feb352d);
  mixed = Math.imul(mixed ^ (mixed >>> 15), 0x846ca68b);
  return (mixed ^ (mixed >>> 16)) >>> 0;
}

function seedBits(seed: number): number {
  const bytes = new ArrayBuffer(8);
  const view = new DataView(bytes);
  view.setFloat64(0, seed, true);
  const bits = view.getUint32(0, true) ^ view.getUint32(4, true);
  return mix32(bits) || 0x6d2b79f5;
}

function nextUint(random: RandomState): number {
  let value = random.value >>> 0;
  value ^= value << 13;
  value ^= value >>> 17;
  value ^= value << 5;
  random.value = value >>> 0 || 0x6d2b79f5;
  return random.value;
}

function shuffle<T>(items: T[], random: RandomState): void {
  for (let index = items.length - 1; index > 0; index--) {
    const other = nextUint(random) % (index + 1);
    [items[index], items[other]] = [items[other]!, items[index]!];
  }
}

function validateOptions(options: VehicleSpawnOptions): void {
  if (!Number.isSafeInteger(options.count) || options.count < 0) {
    throw new RangeError("Vehicle count must be a non-negative safe integer.");
  }
  if (
    !Number.isInteger(options.seed) ||
    options.seed < 0 ||
    options.seed > 0xffff_ffff
  ) {
    throw new RangeError("Vehicle seed must be an unsigned 32-bit integer.");
  }
  if (
    !Number.isFinite(options.busFraction) ||
    options.busFraction < 0 ||
    options.busFraction > 1
  ) {
    throw new RangeError("busFraction must be a finite number in [0, 1].");
  }
}

function occupiedLength(types: readonly VehicleTypeId[]): number {
  if (types.length === 0) return 0;
  let length = MINIMUM_GAP * (types.length - 1);
  for (const typeId of types) length += VEHICLE_PROFILES[typeId].length;
  return length;
}

function typeCapacity(
  roadData: VehicleRoadData,
  typeId: VehicleTypeId,
): number {
  const length = VEHICLE_PROFILES[typeId].length;
  let capacity = 0;
  for (const segment of roadData.segments) {
    const usable = segment.length - 2 * roadData.guardDistance;
    capacity += Math.max(
      0,
      Math.floor((usable + MINIMUM_GAP + FIT_EPSILON) / (length + MINIMUM_GAP)),
    );
  }
  return capacity;
}

/**
 * Produces a deterministic, collision-free population without live sources or
 * sinks. Buses are spread first so their requested share is not lost to small
 * fragments; final vehicle IDs are seed-shuffled independently of placement.
 */
export function createVehiclePopulation(
  roadData: VehicleRoadData,
  options: VehicleSpawnOptions,
  preloadQueueRoadId?: number,
): VehiclePopulation {
  validateOptions(options);
  const queueRoad = preloadQueueRoadId === undefined ? undefined : roadData.segments[preloadQueueRoadId];
  if (preloadQueueRoadId !== undefined && !queueRoad) throw new RangeError("Unknown preload queue road.");

  const requestedBuses = Math.round(options.count * options.busFraction);
  const requestedCars = options.count - requestedBuses;
  const random: RandomState = { value: seedBits(options.seed) };
  const segmentOrder = roadData.segments.map((segment) => segment.id);
  shuffle(segmentOrder, random);

  const bins: VehicleTypeId[][] = roadData.segments.map(() => []);
  const cursors: [number, number] = [0, 0];

  function addOne(typeId: VehicleTypeId): boolean {
    let bestSegment = -1;
    let bestCount = Number.POSITIVE_INFINITY;
    let bestOccupied = Number.POSITIVE_INFINITY;
    const start = cursors[typeId] % segmentOrder.length;

    for (let step = 0; step < segmentOrder.length; step++) {
      const orderIndex = (start + step) % segmentOrder.length;
      const segmentId = segmentOrder[orderIndex]!;
      if (segmentId === queueRoad?.id) continue;
      const bin = bins[segmentId]!;
      const proposed = [...bin, typeId];
      const usable =
        roadData.segments[segmentId]!.length - 2 * roadData.guardDistance;
      const occupied = occupiedLength(proposed);
      if (occupied > usable + FIT_EPSILON) continue;
      if (
        bin.length < bestCount ||
        (bin.length === bestCount && occupied < bestOccupied)
      ) {
        bestSegment = segmentId;
        bestCount = bin.length;
        bestOccupied = occupied;
      }
    }

    if (bestSegment < 0) return false;
    bins[bestSegment]!.push(typeId);
    const chosenOrderIndex = segmentOrder.indexOf(bestSegment);
    cursors[typeId] = (chosenOrderIndex + 1) % segmentOrder.length;
    return true;
  }

  let admittedBuses = 0;
  let admittedCars = 0;
  if (queueRoad) {
    const bin = bins[queueRoad.id];
    const usable = queueRoad.length - 2 * roadData.guardDistance;
    const carSlots = Math.max(0, Math.floor((usable + MINIMUM_GAP + FIT_EPSILON)
      / (VEHICLE_PROFILES[CAR_TYPE_ID].length + MINIMUM_GAP)));
    admittedCars = Math.min(requestedCars, carSlots);
    for (let i = 0; i < admittedCars; i++) bin.push(CAR_TYPE_ID);
    while (admittedBuses < requestedBuses && occupiedLength([...bin, BUS_TYPE_ID]) <= usable + FIT_EPSILON) {
      bin.push(BUS_TYPE_ID);
      admittedBuses++;
    }
  }
  const logEvery = 1000;

  function logPlacement(): void {
    const placed = admittedBuses + admittedCars;

    if (placed % logEvery === 0) {
      console.log(`Placed ${placed}/${options.count} vehicles`);
    }
  }

  const busAttempts = Math.min(requestedBuses, typeCapacity(roadData, 1)) - admittedBuses;
  for (let index = 0; index < busAttempts; index++) {
    if (!addOne(1)) break;
    admittedBuses++;
    logPlacement();
  }

  const carAttempts = Math.min(requestedCars, roadData.maximumPopulation) - admittedCars;
  for (let index = 0; index < carAttempts; index++) {
    if (!addOne(0)) break;
    admittedCars++;
    logPlacement();
  }

  console.log(
    `Placement complete: ${admittedBuses + admittedCars}/${options.count} vehicles`,
  );

  const states: VehicleInitialState[] = [];
  for (const segment of roadData.segments) {
    const bin = bins[segment.id]!;
    if (bin.length === 0) continue;
    shuffle(bin, random);

    const usable = segment.length - 2 * roadData.guardDistance;
    const slack = Math.max(0, usable - occupiedLength(bin));
    const isQueue = segment.id === queueRoad?.id;
    const distributedSlack = isQueue ? 0 : slack / (bin.length + 1);
    let rear = roadData.guardDistance + (isQueue ? slack : distributedSlack);

    for (const typeId of bin) {
      const profile = VEHICLE_PROFILES[typeId];
      const s = rear + profile.length / 2;
      const connectorIndex = segment.connectorCount
        ? segment.connectorOffset + (nextUint(random) % segment.connectorCount)
        : -1;
      const connectorId =
        connectorIndex >= 0
          ? roadData.transitionConnectorIds[connectorIndex]
          : undefined;
      const connector =
        connectorId === undefined
          ? undefined
          : roadData.connectors[connectorId];
      const rngState = nextUint(random);
      states.push({
        typeId,
        segmentId: segment.id,
        nextSegmentId: connector?.outgoingSegmentId ?? 0xffffffff,
        connectorId: connector?.id ?? 0xffffffff,
        phase: 0,
        s,
        speed: 0,
        rngState,
        ownedJunctionId: null,
      });
      rear = s + profile.length / 2 + MINIMUM_GAP + distributedSlack;
    }
  }

  shuffle(states, random);
  return {
    requested: options.count,
    admitted: states.length,
    cars: admittedCars,
    buses: admittedBuses,
    states,
  };
}
