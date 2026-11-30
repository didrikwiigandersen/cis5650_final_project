import { FORECAST_STEPS, MAX_FORECAST_JUNCTIONS } from "./model";

export { FORECAST_STEPS };

const CANDIDATE_DELAYS = [0, 2, 4, 6] as const;
export const MAX_FORECAST_CANDIDATES = CANDIDATE_DELAYS.length ** MAX_FORECAST_JUNCTIONS;
export const PLAN_WORDS = 1 + FORECAST_STEPS;

export enum SignalAction {
  Hold = 0,
  RequestSwitch = 1,
}

export interface PhaseState {
  /** The departing green phase remains in this slot throughout clearance. */
  readonly phase: 0 | 1;
  readonly stage: "green" | "amber" | "all-red";
  readonly elapsedSeconds: number;
}

export interface PhaseTiming {
  readonly minGreenSeconds: number;
  readonly nominalGreenSeconds: number;
  readonly maxGreenSeconds: number;
  readonly amberSeconds: number;
  readonly allRedSeconds: number;
}

export interface CompiledForecastPlans {
  readonly candidateCount: number;
  readonly junctionCount: number;
  /** Each candidate stores one action bitset followed by 60 packed green masks. */
  readonly words: Uint32Array<ArrayBuffer>;
  readonly delays: readonly (readonly number[])[];
}

function validateJunctionCount(junctionCount: number): void {
  if (!Number.isInteger(junctionCount) || junctionCount < 1 || junctionCount > MAX_FORECAST_JUNCTIONS) {
    throw new RangeError(`A forecast requires 1 to ${MAX_FORECAST_JUNCTIONS} junctions.`);
  }
}

/**
 * Resolves transitions at the current time and returns the action taken.
 * Callers advance elapsedSeconds by simulated time before resolving again.
 * Timing values must use the valid nonnegative durations accepted by compileForecastPlans.
 */
export function resolveSignalPhase(
  state: PhaseState,
  timing: PhaseTiming,
  requestedAction: SignalAction,
): { state: PhaseState; action: SignalAction } {
  let { phase, stage, elapsedSeconds } = state;
  let action = SignalAction.Hold;

  for (;;) {
    if (stage === "green") {
      if (elapsedSeconds >= timing.maxGreenSeconds) {
        elapsedSeconds -= timing.maxGreenSeconds;
      } else if (requestedAction === SignalAction.RequestSwitch && action === SignalAction.Hold
          && elapsedSeconds >= timing.minGreenSeconds) {
        elapsedSeconds = 0;
      } else {
        break;
      }
      stage = "amber";
      action = SignalAction.RequestSwitch;
    } else if (stage === "amber" && elapsedSeconds >= timing.amberSeconds) {
      elapsedSeconds -= timing.amberSeconds;
      stage = "all-red";
    } else if (stage === "all-red" && elapsedSeconds >= timing.allRedSeconds) {
      elapsedSeconds -= timing.allRedSeconds;
      stage = "green";
      phase = phase === 0 ? 1 : 0;
    } else {
      break;
    }
  }

  return { state: { phase, stage, elapsedSeconds }, action };
}

export function generateCandidateDelays(junctionCount: number): number[][] {
  validateJunctionCount(junctionCount);
  return Array.from({ length: CANDIDATE_DELAYS.length ** junctionCount }, (_, candidateIndex) =>
    Array.from({ length: junctionCount }, (_, junction) => {
      const stride = CANDIDATE_DELAYS.length ** (junctionCount - 1 - junction);
      return CANDIDATE_DELAYS[Math.floor(candidateIndex / stride) % CANDIDATE_DELAYS.length];
    }));
}

function validateSignal(state: PhaseState, timing: PhaseTiming, junction: number): void {
  const { minGreenSeconds, nominalGreenSeconds, maxGreenSeconds, amberSeconds, allRedSeconds } = timing;
  const durations = [minGreenSeconds, nominalGreenSeconds, maxGreenSeconds, amberSeconds, allRedSeconds];
  if (durations.some(value => !Number.isSafeInteger(value) || value < 0)
      || minGreenSeconds > nominalGreenSeconds || nominalGreenSeconds > maxGreenSeconds
      || nominalGreenSeconds === 0) {
    throw new RangeError(`Invalid forecast phase timing at junction slot ${junction}.`);
  }
  const stageDuration = state.stage === "green"
    ? maxGreenSeconds
    : state.stage === "amber" ? amberSeconds : allRedSeconds;
  if ((state.phase !== 0 && state.phase !== 1)
      || (state.stage !== "green" && state.stage !== "amber" && state.stage !== "all-red")
      || !Number.isFinite(state.elapsedSeconds)
      || state.elapsedSeconds < 0 || state.elapsedSeconds > stageDuration) {
    throw new RangeError(`Invalid forecast phase state at junction slot ${junction}.`);
  }
}

export function compileForecastPlans(
  states: readonly PhaseState[],
  timings: readonly PhaseTiming[],
  candidates?: readonly (readonly number[])[],
): CompiledForecastPlans {
  const junctionCount = states.length;
  validateJunctionCount(junctionCount);
  if (timings.length !== junctionCount) {
    throw new RangeError("Each forecast junction requires a phase state and timing.");
  }
  states.forEach((state, junction) => validateSignal(state, timings[junction], junction));

  const delays = (candidates ?? generateCandidateDelays(junctionCount)).map(tuple => Array.from(tuple));
  const candidateCount = delays.length;
  if (candidateCount < 1 || candidateCount > MAX_FORECAST_CANDIDATES
      || delays.some(tuple => tuple.length !== junctionCount
        || tuple.some(delay => !Number.isSafeInteger(delay) || delay < 0))) {
    throw new RangeError("Invalid forecast candidate delays.");
  }

  const words = new Uint32Array(candidateCount * PLAN_WORDS);
  for (const [candidateIndex, tuple] of delays.entries()) {
    const planOffset = candidateIndex * PLAN_WORDS;
    for (const [junction, delay] of tuple.entries()) {
      const timing = timings[junction];
      let state = states[junction];
      let firstSwitchTaken = false;
      for (let step = 0; step < FORECAST_STEPS; step++) {
        const switchDue = firstSwitchTaken ? state.stage === "green"
          && state.elapsedSeconds >= timing.nominalGreenSeconds : step >= delay;
        const request = switchDue ? SignalAction.RequestSwitch : SignalAction.Hold;
        const resolved = resolveSignalPhase(state, timing, request);

        firstSwitchTaken ||= resolved.action === SignalAction.RequestSwitch;
        if (step === 0) {
          words[planOffset] |= resolved.action << junction;
        }
        if (resolved.state.stage === "green") {
          words[planOffset + 1 + step] |= 1 << (2 * junction + resolved.state.phase);
        }
        state = { ...resolved.state, elapsedSeconds: resolved.state.elapsedSeconds + 1 };
      }
    }
  }

  return { candidateCount, junctionCount, words, delays };
}
