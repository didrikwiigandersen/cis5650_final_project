import type { ForecastCell, ForecastMovement, ForecastTopology } from "./model";
import { SignalAction } from "./phase";
import type { PhaseState, PhaseTiming } from "./phase";

export type ForecastFixtureName = "open" | "full" | "scale" | "tie" | "merge";

interface ForecastFixture {
  readonly name: ForecastFixtureName;
  readonly topology: ForecastTopology;
  readonly counts: Uint32Array<ArrayBuffer>;
  readonly states: readonly PhaseState[];
  readonly timings: readonly PhaseTiming[];
  readonly expected?: {
    readonly candidateIndex: number;
    readonly actions: readonly SignalAction[];
    readonly score: number;
  };
}

const APPROACH: ForecastCell = Object.freeze({
  capacity: 10,
  sendLimit: 1,
  receiveLimit: 1,
  sendFactor: 1,
  receiveFactor: 1,
  queueThreshold: 0,
});
const BLOCK: ForecastCell = Object.freeze({ ...APPROACH, spillbackThreshold: 8, spillbackWeight: 3 });
const FIXTURE_TIMING: PhaseTiming = Object.freeze({
  minGreenSeconds: 6,
  nominalGreenSeconds: 12,
  maxGreenSeconds: 18,
  amberSeconds: 2,
  allRedSeconds: 1,
});

function movement(
  fromCell: number,
  toCell: number | null,
  junctionIndex: number | null,
  greenPhaseMask: number,
): ForecastMovement {
  return { fromCell, toCell, junctionIndex, greenPhaseMask, turnFraction: 1, flowLimit: 1 };
}

export function createForecastFixture(name: ForecastFixtureName): ForecastFixture {
  const phases: PhaseState["phase"][] = name === "scale" ? [0, 1, 1] : [0, 1];
  const states: PhaseState[] = phases.map(phase => ({ phase, stage: "green", elapsedSeconds: 8 }));
  const timings = states.map(() => FIXTURE_TIMING);
  // Dense cells follow the respective approach or connecting block. Junction node
  // IDs deliberately include gaps, as they can in a corridor with boundary nodes.
  const junctionNodeIds = name === "scale" ? [4, 13, 20] : [4, 13];

  if (name === "merge") {
    // Only a proportional allocation leaves both approaches at their queue threshold.
    const mergeApproach = { ...APPROACH, queueThreshold: 1.5 };
    return {
      name, states, timings,
      topology: {
        junctionNodeIds,
        cells: [mergeApproach, mergeApproach, { ...APPROACH, capacity: 2 }],
        movements: [movement(0, 2, null, 0), movement(1, 2, null, 0)],
      },
      counts: new Uint32Array([2, 2, 1]),
      expected: { candidateIndex: 0, actions: [SignalAction.RequestSwitch, SignalAction.RequestSwitch], score: 120 },
    };
  }

  const cells = [APPROACH, BLOCK, APPROACH, APPROACH];
  const movements = [
    movement(0, 1, 0, 0b01),
    movement(1, name === "scale" ? 4 : null, 1, 0b01),
    movement(2, null, 0, 0b10),
    movement(3, null, 1, 0b10),
  ];
  const topology = { junctionNodeIds, cells, movements };

  switch (name) {
    case "scale":
      cells.push(BLOCK, APPROACH);
      movements.push(movement(4, null, 2, 0b01), movement(5, null, 2, 0b10));
      return { name, topology, states, timings, counts: new Uint32Array([7, 8, 9, 4, 6, 6]) };
    case "tie":
      return {
        name, topology, states, timings, counts: new Uint32Array(cells.length),
        expected: { candidateIndex: 0, actions: [SignalAction.RequestSwitch, SignalAction.RequestSwitch], score: 0 },
      };
    case "open":
      return {
        name, topology, states, timings, counts: new Uint32Array([7, 1, 9, 4]),
        expected: { candidateIndex: 14, actions: [SignalAction.Hold, SignalAction.Hold], score: 230 },
      };
    case "full":
      return {
        name, topology, states, timings, counts: new Uint32Array([7, 10, 9, 4]),
        expected: { candidateIndex: 0, actions: [SignalAction.RequestSwitch, SignalAction.RequestSwitch], score: 489 },
      };
  }
}
