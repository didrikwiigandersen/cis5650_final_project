export const MAX_FORECAST_CELLS = 64;
export const MAX_FORECAST_MOVEMENTS = 256;
export const MAX_FORECAST_JUNCTIONS = 3;
export const FORECAST_STEPS = 60;

// The GPU converts the u32 occupancy snapshot to f32 before forecasting.
const MAX_EXACT_F32_COUNT = 2 ** 24;

export interface ForecastCell {
  readonly capacity: number;
  readonly sendLimit: number;
  readonly receiveLimit: number;
  readonly sendFactor: number;
  readonly receiveFactor: number;
  readonly queueThreshold: number;
  readonly spillbackThreshold?: number;
  readonly spillbackWeight?: number;
}

export interface ForecastMovement {
  readonly fromCell: number;
  readonly toCell: number | null;
  readonly junctionIndex: number | null;
  /** Phase 0 and phase 1 occupy bits 0 and 1. Uncontrolled movements ignore this mask. */
  readonly greenPhaseMask: number;
  readonly turnFraction: number;
  readonly flowLimit: number;
}

export interface ForecastTopology {
  readonly cells: readonly ForecastCell[];
  readonly movements: readonly ForecastMovement[];
  /** Maps each dense junction slot to the original RoadGraph node ID. */
  readonly junctionNodeIds: readonly number[];
}

function isIndex(value: number, count: number): boolean {
  return Number.isInteger(value) && value >= 0 && value < count;
}

function isNonnegativeFloat32(value: number): boolean {
  return value >= 0 && Number.isFinite(Math.fround(value));
}

export function validateForecastTopology(topology: ForecastTopology): void {
  const { cells, movements, junctionNodeIds } = topology;
  if (cells.length < 1 || cells.length > MAX_FORECAST_CELLS) {
    throw new RangeError(`A forecast requires 1 to ${MAX_FORECAST_CELLS} road cells.`);
  }
  if (movements.length > MAX_FORECAST_MOVEMENTS) {
    throw new RangeError(`A forecast supports at most ${MAX_FORECAST_MOVEMENTS} movements.`);
  }
  if (junctionNodeIds.length < 1 || junctionNodeIds.length > MAX_FORECAST_JUNCTIONS
      || new Set(junctionNodeIds).size !== junctionNodeIds.length
      || junctionNodeIds.some(id => !Number.isSafeInteger(id) || id < 0)) {
    throw new RangeError(`A forecast requires 1 to ${MAX_FORECAST_JUNCTIONS} distinct junction node IDs.`);
  }

  let stepScoreBound = 0;
  for (const [id, cell] of cells.entries()) {
    const parameters = [
      cell.capacity, cell.sendLimit, cell.receiveLimit, cell.sendFactor, cell.receiveFactor,
      cell.queueThreshold, cell.spillbackThreshold ?? cell.capacity, cell.spillbackWeight ?? 0,
    ];
    if (parameters.some(value => !isNonnegativeFloat32(value)) || Math.fround(cell.capacity) <= 0
        || cell.capacity > MAX_EXACT_F32_COUNT || cell.sendFactor > 1 || cell.receiveFactor > 1) {
      throw new RangeError(`Invalid forecast cell parameters at index ${id}.`);
    }
    const capacity = Math.fround(cell.capacity);
    const queue = Math.max(capacity - Math.fround(cell.queueThreshold), 0);
    const spillback = Math.max(capacity - Math.fround(cell.spillbackThreshold ?? cell.capacity), 0);
    stepScoreBound += queue + spillback * Math.fround(cell.spillbackWeight ?? 0);
  }
  if (!Number.isFinite(Math.fround(stepScoreBound * FORECAST_STEPS))) {
    throw new RangeError("Forecast scores must fit in a finite 32-bit float.");
  }

  const turnFractions = new Float64Array(cells.length);
  for (const [id, movement] of movements.entries()) {
    if (!isIndex(movement.fromCell, cells.length)
        || (movement.toCell !== null && !isIndex(movement.toCell, cells.length))
        || (movement.junctionIndex !== null && !isIndex(movement.junctionIndex, junctionNodeIds.length))
        || !isIndex(movement.greenPhaseMask, 4)
        || !isNonnegativeFloat32(movement.turnFraction) || movement.turnFraction > 1
        || !isNonnegativeFloat32(movement.flowLimit)) {
      throw new RangeError(`Invalid forecast movement at index ${id}.`);
    }
    turnFractions[movement.fromCell] += movement.turnFraction;
  }
  for (const [id, fraction] of turnFractions.entries()) {
    // Allow rounding from adding the input shares in double precision.
    if (fraction > 1 + 8 * Number.EPSILON) {
      throw new RangeError(`Forecast cell ${id} has outgoing turn shares that exceed 1.`);
    }
  }
}
