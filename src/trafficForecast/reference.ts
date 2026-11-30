import { validateForecastTopology } from "./model";
import type { ForecastTopology } from "./model";
import { FORECAST_STEPS, MAX_FORECAST_CANDIDATES, PLAN_WORDS, SignalAction } from "./phase";
import type { CompiledForecastPlans } from "./phase";

function validateCounts(topology: ForecastTopology, counts: ArrayLike<number>): void {
  if (counts.length !== topology.cells.length) {
    throw new RangeError("Forecast counts must match the ordered road cells.");
  }
  for (const [id, cell] of topology.cells.entries()) {
    const count = counts[id];
    if (!Number.isFinite(count) || count < 0 || count > cell.capacity) {
      throw new RangeError(`Forecast count at cell ${id} must fit its road capacity.`);
    }
  }
}

function createStepScratch(topology: ForecastTopology) {
  const cellCount = topology.cells.length;
  return {
    sending: new Float64Array(cellCount),
    receiving: new Float64Array(cellCount),
    requestedIn: new Float64Array(cellCount),
    incoming: new Float64Array(cellCount),
    outgoing: new Float64Array(cellCount),
    flows: new Float64Array(topology.movements.length),
  };
}

function calculateStep(
  topology: ForecastTopology,
  counts: ArrayLike<number>,
  greenMask: number,
  nextCounts: Float64Array,
  scratch: ReturnType<typeof createStepScratch>,
): number {
  const { sending, receiving, requestedIn, incoming, outgoing, flows } = scratch;
  requestedIn.fill(0);
  incoming.fill(0);
  outgoing.fill(0);

  for (const [id, cell] of topology.cells.entries()) {
    sending[id] = Math.min(cell.sendLimit, Math.max(counts[id], 0) * cell.sendFactor);
    receiving[id] = Math.min(cell.receiveLimit, Math.max(cell.capacity - counts[id], 0) * cell.receiveFactor);
  }

  for (const [id, movement] of topology.movements.entries()) {
    const { fromCell, toCell, junctionIndex, greenPhaseMask, turnFraction, flowLimit } = movement;
    const isGreen = junctionIndex === null || ((greenMask >>> (2 * junctionIndex)) & greenPhaseMask) !== 0;
    const requested = isGreen ? Math.min(sending[fromCell] * turnFraction, flowLimit) : 0;
    flows[id] = requested;
    if (toCell !== null) {
      requestedIn[toCell] += requested;
    }
  }

  let exits = 0;
  for (const [id, movement] of topology.movements.entries()) {
    const { fromCell, toCell } = movement;
    let flow = flows[id];
    if (toCell === null) {
      exits += flow;
    } else {
      if (requestedIn[toCell] > receiving[toCell]) {
        flow *= receiving[toCell] / requestedIn[toCell];
      }
      incoming[toCell] += flow;
    }
    flows[id] = flow;
    outgoing[fromCell] += flow;
  }

  for (let id = 0; id < nextCounts.length; id++) {
    nextCounts[id] = counts[id] + (incoming[id] - outgoing[id]);
  }

  return exits;
}

export function stepForecast(topology: ForecastTopology, counts: ArrayLike<number>, greenMask: number) {
  validateForecastTopology(topology);
  validateCounts(topology, counts);
  const scratch = createStepScratch(topology);
  const nextCounts = new Float64Array(counts.length);
  const exits = calculateStep(topology, counts, greenMask, nextCounts, scratch);
  return { counts: nextCounts, flows: scratch.flows, exits };
}

export function evaluateForecastReference(
  topology: ForecastTopology,
  initialCounts: ArrayLike<number>,
  plans: CompiledForecastPlans,
): { scores: Float64Array; candidateIndex: number; actions: readonly SignalAction[] } {
  validateForecastTopology(topology);
  validateCounts(topology, initialCounts);
  const { candidateCount, junctionCount, words } = plans;
  if (!Number.isInteger(candidateCount) || candidateCount < 1 || candidateCount > MAX_FORECAST_CANDIDATES
      || junctionCount !== topology.junctionNodeIds.length || words.length !== candidateCount * PLAN_WORDS) {
    throw new RangeError("Compiled candidates must match the forecast topology and horizon.");
  }

  const scratch = createStepScratch(topology);
  const scores = new Float64Array(candidateCount);
  let currentCounts = new Float64Array(initialCounts.length);
  let nextCounts = new Float64Array(initialCounts.length);
  let winnerIndex = 0;

  for (let candidate = 0; candidate < candidateCount; candidate++) {
    currentCounts.set(initialCounts);
    const planOffset = candidate * PLAN_WORDS;
    let score = 0;
    for (let step = 0; step < FORECAST_STEPS; step++) {
      calculateStep(topology, currentCounts, words[planOffset + 1 + step], nextCounts, scratch);
      for (const [id, cell] of topology.cells.entries()) {
        const count = nextCounts[id];
        const queue = Math.max(count - cell.queueThreshold, 0);
        const spillback = Math.max(count - (cell.spillbackThreshold ?? cell.capacity), 0);
        score += queue + spillback * (cell.spillbackWeight ?? 0);
      }
      [currentCounts, nextCounts] = [nextCounts, currentCounts];
    }
    scores[candidate] = score;
    if (score < scores[winnerIndex]) {
      winnerIndex = candidate;
    }
  }

  const actionBits = words[winnerIndex * PLAN_WORDS];
  const actions = Array.from({ length: junctionCount }, (_, junction) =>
    (actionBits & (1 << junction)) !== 0 ? SignalAction.RequestSwitch : SignalAction.Hold);
  return { scores, candidateIndex: winnerIndex, actions };
}
