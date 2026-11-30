import { MAX_FORECAST_JUNCTIONS } from "./model";
import { resolveSignalPhase, SignalAction } from "./phase";
import type { PhaseState, PhaseTiming } from "./phase";

export const SIGNAL_STATE_BYTES = 16;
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
    if (junctionIds.length > MAX_FORECAST_JUNCTIONS || new Set(junctionIds).size !== junctionIds.length || junctionIds.some(id => !Number.isInteger(id) || id < 0 || id >= junctionCount)) {
      throw new RangeError("Signal control requires up to three distinct junction IDs from the road graph.");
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

/** Three node IDs plus one word with a three-bit phase/stage value per node. */
export function packSignalState(view: DataView, offset: number, states: readonly ControlledSignalState[]): void {
  let phaseBits = 0;
  for (let slot = 0; slot < MAX_FORECAST_JUNCTIONS; slot++) {
    const state = states[slot];
    view.setUint32(offset + slot * 4, state ? state.junctionId + 1 : 0, true);
    if (state) {
      const stage = state.stage === "green" ? 0 : state.stage === "amber" ? 1 : 2;
      phaseBits |= (state.phase + 2 * stage) << (3 * slot);
    }
  }
  view.setUint32(offset + 12, phaseBits, true);
}
