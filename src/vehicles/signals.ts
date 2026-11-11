import type { SignalPhase } from "./types";

export const SIGNAL_CYCLE_SECONDS = 26;

/**
 * Shared, node-independent signal phase for the fixed 26-second cycle:
 * EW green 10 s, amber 2 s, all-red 1 s, then the same for NS.
 */
export function signalPhaseAt(time: number): SignalPhase {
  if (!Number.isFinite(time)) {
    throw new RangeError("Signal time must be finite.");
  }

  const phase =
    ((time % SIGNAL_CYCLE_SECONDS) + SIGNAL_CYCLE_SECONDS) %
    SIGNAL_CYCLE_SECONDS;

  if (phase < 10) {
    return { eastWest: "green", northSouth: "red" };
  }
  if (phase < 12) {
    return { eastWest: "amber", northSouth: "red" };
  }
  if (phase < 13) {
    return { eastWest: "red", northSouth: "red" };
  }
  if (phase < 23) {
    return { eastWest: "red", northSouth: "green" };
  }
  if (phase < 25) {
    return { eastWest: "red", northSouth: "amber" };
  }
  return { eastWest: "red", northSouth: "red" };
}
