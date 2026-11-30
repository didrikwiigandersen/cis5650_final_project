import signalLamps from "./signalLamps.wgsl?raw";
import { resolveSignalPhase, SignalAction } from "./phase";
import type { PhaseState, PhaseTiming } from "./phase";

const LOOKUP_VECTOR_BYTES = 16;
export const CORRIDOR_SIGNAL_TIMING: PhaseTiming = {
  minGreenSeconds: 6,
  nominalGreenSeconds: 10,
  maxGreenSeconds: 18,
  amberSeconds: 2,
  allRedSeconds: 1,
};

export interface ControlledSignalState extends PhaseState {
  readonly junctionId: number;
}

/**
 * Tracks the current signal phase and elapsed time for each controlled junction.
 * Evaluates pending requests and advances each signal on every simulation tick
 * using the same phase rules as the traffic forecast.
 */
export class SignalControl {
  private pendingSwitches = new Set<number>();
  private statesValue: ControlledSignalState[] = [];
  private readonly junctionIds: readonly number[];

  constructor(junctionIds: readonly number[], junctionCount: number) {
    if (new Set(junctionIds).size !== junctionIds.length
        || junctionIds.some(id => !Number.isInteger(id) || id < 0 || id >= junctionCount)) {
      throw new RangeError("Signal control requires distinct junction IDs from the road graph.");
    }
    this.junctionIds = [...junctionIds];
    this.reset();
  }

  get states(): readonly ControlledSignalState[] {
    return this.statesValue;
  }

  reset(): void {
    this.pendingSwitches.clear();
    this.statesValue = this.junctionIds.map(junctionId => ({ junctionId, phase: 0, stage: "green", elapsedSeconds: 0 }));
  }

  request(junctionId: number, action: SignalAction): void {
    if (!this.junctionIds.includes(junctionId)) {
      throw new RangeError(`Junction ${junctionId} is not controlled.`);
    }

    if (action === SignalAction.RequestSwitch) {
      this.pendingSwitches.add(junctionId);
    }

    else this.pendingSwitches.delete(junctionId);
  }

  advance(ticksPerSecond: number): void {
    this.statesValue = this.statesValue.map(state => {
      // Recover integer ticks before adding one to avoid drift at phase boundaries.
      const elapsedSeconds = (Math.round(state.elapsedSeconds * ticksPerSecond) + 1) / ticksPerSecond;
      const action = this.pendingSwitches.has(state.junctionId) ? SignalAction.RequestSwitch : SignalAction.Hold;
      const next = resolveSignalPhase({ ...state, elapsedSeconds }, CORRIDOR_SIGNAL_TIMING, action).state;
      return { junctionId: state.junctionId, ...next };
    });
    this.pendingSwitches.clear();
  }
}

/** End the uniform lookup at the last controlled node and pad it to vec4 alignment. */
export function signalLookupSize(junctionIds: readonly number[]): number {
  const words = junctionIds.reduce((last, id) => Math.max(last, id), 0) + 1;
  return Math.ceil(words / 4) * LOOKUP_VECTOR_BYTES;
}

export function signalShaderSource(shader: string, lookupBytes: number): string {
  return `const SIGNAL_LOOKUP_VECTORS = ${lookupBytes / LOOKUP_VECTOR_BYTES}u;\n` + signalLamps + shader;
}

/** A zero word leaves that junction on its fixed-time cycle. */
export function packSignalState(view: DataView, offset: number, states: readonly ControlledSignalState[]): void {
  for (const { junctionId, phase, stage } of states) {
    const stageIndex = stage === "green" ? 0 : stage === "amber" ? 1 : 2;
    view.setUint32(offset + junctionId * 4, 1 + phase + 2 * stageIndex, true);
  }
}
