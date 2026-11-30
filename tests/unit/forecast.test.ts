import { describe, expect, it } from "vitest";
import { createForecastFixture } from "../../src/trafficForecast/fixtures";
import type { ForecastCell, ForecastMovement, ForecastTopology } from "../../src/trafficForecast/model";
import { validateForecastTopology } from "../../src/trafficForecast/model";
import {
  compileForecastPlans,
  generateCandidateDelays,
  PLAN_WORDS,
  resolveSignalPhase,
  SignalAction,
} from "../../src/trafficForecast/phase";
import { evaluateForecastReference, stepForecast } from "../../src/trafficForecast/reference";

const roadCell: ForecastCell = {
  capacity: 10,
  sendLimit: 4,
  receiveLimit: 4,
  sendFactor: 1,
  receiveFactor: 1,
  queueThreshold: 0,
};

function movement(fromCell: number, toCell: number | null): ForecastMovement {
  return { fromCell, toCell, junctionIndex: null, greenPhaseMask: 0, turnFraction: 1, flowLimit: 4 };
}

function sum(counts: Float64Array): number {
  return counts.reduce((total, count) => total + count, 0);
}

describe("cell transmission forecast", () => {
  it("updates from the previous counts and conserves vehicles including exits", () => {
    const topology: ForecastTopology = {
      cells: [roadCell, roadCell],
      movements: [movement(0, 1), movement(1, null)],
      junctionNodeIds: [8],
    };

    const first = stepForecast(topology, [3, 0], 0);
    expect(Array.from(first.counts)).toEqual([0, 3]);
    expect(Array.from(first.flows)).toEqual([3, 0]);
    expect(first.exits).toBe(0);

    const second = stepForecast(topology, first.counts, 0);
    expect(Array.from(second.counts)).toEqual([0, 0]);
    expect(second.exits).toBe(3);
    expect(sum(second.counts) + first.exits + second.exits).toBe(3);
  });

  it("gates red and clearance movements before allocating downstream capacity", () => {
    const topology: ForecastTopology = {
      cells: [roadCell, roadCell],
      movements: [{ ...movement(0, 1), junctionIndex: 1, greenPhaseMask: 0b01 }],
      junctionNodeIds: [8, 15],
    };

    expect(Array.from(stepForecast(topology, [2, 0], 0).flows)).toEqual([0]);
    expect(Array.from(stepForecast(topology, [2, 0], 0b1001).flows)).toEqual([0]);
    expect(Array.from(stepForecast(topology, [2, 0], 0b0100).flows)).toEqual([2]);
  });

  it("proportionally shares the receiving lane's remaining space at a merge", () => {
    const fixture = createForecastFixture("merge");
    const step = stepForecast(fixture.topology, fixture.counts, 0);
    expect(Array.from(step.flows)).toEqual([0.5, 0.5]);
    expect(Array.from(step.counts)).toEqual([1.5, 1.5, 2]);
    expect(sum(step.counts) + step.exits).toBe(5);
  });

  it("limits sending across splits and respects movement and cell flow limits", () => {
    const topology: ForecastTopology = {
      cells: [{ ...roadCell, sendFactor: 0.5 }, { ...roadCell, receiveFactor: 0.5 }, roadCell],
      movements: [
        { ...movement(0, 1), turnFraction: 0.75 },
        { ...movement(0, 2), turnFraction: 0.25, flowLimit: 0.5 },
      ],
      junctionNodeIds: [8],
    };
    const step = stepForecast(topology, [8, 8, 0], 0);
    expect(Array.from(step.flows)).toEqual([1, 0.5]);
    expect(Array.from(step.counts)).toEqual([6.5, 9, 0.5]);
    expect(sum(step.counts)).toBe(16);

    const unconstrained: ForecastTopology = {
      ...topology,
      movements: [
        { ...movement(0, 1), turnFraction: 0.75 },
        { ...movement(0, 2), turnFraction: 0.25 },
      ],
    };
    expect(Array.from(stepForecast(unconstrained, [8, 0, 0], 0).flows)).toEqual([3, 1]);
    expect(() => validateForecastTopology({
      ...topology,
      movements: [movement(0, 1), movement(0, 2)],
    })).toThrow("outgoing turn shares");
  });

  it("selects different immediate actions as only connecting-block occupancy changes", () => {
    const open = createForecastFixture("open");
    const full = createForecastFixture("full");
    expect(Array.from(open.counts)).toEqual([7, 1, 9, 4]);
    expect(Array.from(full.counts)).toEqual([7, 10, 9, 4]);
    for (const fixture of [open, full]) {
      const plans = compileForecastPlans(fixture.states, fixture.timings);
      const result = evaluateForecastReference(fixture.topology, fixture.counts, plans);
      expect(result.candidateIndex).toBe(fixture.expected!.candidateIndex);
      expect(result.actions).toEqual(fixture.expected!.actions);
      expect(result.scores[result.candidateIndex]).toBe(fixture.expected!.score);
    }
  });

  it("breaks score ties by the lowest candidate index", () => {
    const fixture = createForecastFixture("tie");
    const plans = compileForecastPlans(fixture.states, fixture.timings);
    const result = evaluateForecastReference(fixture.topology, fixture.counts, plans);
    expect(Array.from(result.scores)).toEqual(Array(16).fill(0));
    expect(result.candidateIndex).toBe(0);
    expect(result.actions).toEqual([SignalAction.RequestSwitch, SignalAction.RequestSwitch]);
  });
});

describe("forecast phase policy", () => {
  const [timing] = createForecastFixture("open").timings;

  it("enumerates two- and three-junction delays in lexicographic order", () => {
    const pairs = generateCandidateDelays(2);
    expect(pairs).toEqual([
      [0, 0], [0, 2], [0, 4], [0, 6],
      [2, 0], [2, 2], [2, 4], [2, 6],
      [4, 0], [4, 2], [4, 4], [4, 6],
      [6, 0], [6, 2], [6, 4], [6, 6],
    ]);
    const triples = generateCandidateDelays(3);
    expect(triples).toHaveLength(64);
    expect(triples[15]).toEqual([0, 6, 6]);
    expect(triples[16]).toEqual([2, 0, 0]);
    expect(triples[63]).toEqual([6, 6, 6]);
  });

  it("defers a due switch until minimum green and models the full clearance", () => {
    const plans = compileForecastPlans(
      [{ phase: 0, stage: "green", elapsedSeconds: timing.minGreenSeconds - 1 }],
      [timing],
      [[0]],
    );
    expect(plans.words[0]).toBe(SignalAction.Hold);
    // One remaining second of green, two amber, one all-red, then phase 1.
    expect(Array.from(plans.words.slice(1, 6))).toEqual([1, 0, 0, 0, 2]);
    // The continuation starts amber again after the nominal 12 seconds on phase 1.
    expect(Array.from(plans.words.slice(1 + 15, 1 + 20))).toEqual([2, 0, 0, 0, 1]);
  });

  it("forces maximum green and resumes a snapshot already in clearance", () => {
    const atMax = resolveSignalPhase(
      { phase: 0, stage: "green", elapsedSeconds: timing.maxGreenSeconds },
      timing,
      SignalAction.Hold,
    );
    expect(atMax).toEqual({
      state: { phase: 0, stage: "amber", elapsedSeconds: 0 },
      action: SignalAction.RequestSwitch,
    });
    const plans = compileForecastPlans([
      { phase: 0, stage: "green", elapsedSeconds: timing.maxGreenSeconds },
      { phase: 1, stage: "amber", elapsedSeconds: 1 },
    ], [timing, timing], [[6, 0]]);
    expect(plans.words).toHaveLength(PLAN_WORDS);
    expect(plans.words[0]).toBe(0b01);
    expect(Array.from(plans.words.slice(1, 5))).toEqual([0, 0, 0b0100, 0b0110]);
  });
});
