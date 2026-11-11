import { describe, expect, it } from "vitest";
import { generateRoadGraph } from "../../src/city/generateRoadGraph";
import { buildVehicleRoadData } from "../../src/vehicles/roadAdapter";
import { createVehiclePopulation } from "../../src/vehicles/population";
import { MINIMUM_GAP, VEHICLE_PROFILES } from "../../src/vehicles/profiles";
import { signalPhaseAt } from "../../src/vehicles/signals";

function graph(blocks = 2, spacing = 40) {
  return generateRoadGraph({
    blocksX: blocks, blocksZ: blocks, blockSpacing: spacing,
    laneWidth: 3.5, buildingDensity: 0, seed: 12345,
  });
}

describe("vehicle-owned road adapter", () => {
  it("derives vehicle data without modifying the shared road graph", () => {
    const input = graph();
    const original = structuredClone(input);
    buildVehicleRoadData(input, 3.5);
    expect(input).toEqual(original);
  });

  it("rejects roads too short for a bus to clear one junction before stopping at the next", () => {
    expect(() => buildVehicleRoadData(graph(2, 30), 3.5)).toThrow();
    expect(() => buildVehicleRoadData(graph(), 3.5)).not.toThrow();
  });

  it("joins lane centerlines continuously with aligned connector tangents", () => {
    const input = graph();
    const roads = buildVehicleRoadData(input, 3.5);
    expect(roads.connectors.length).toBeGreaterThan(0);
    for (const connector of roads.connectors) {
      const incoming = input.segments[connector.incomingSegmentId];
      const outgoing = input.segments[connector.outgoingSegmentId];
      const direction = (segment: typeof incoming) => [
        (segment.end[0] - segment.start[0]) / segment.length,
        (segment.end[1] - segment.start[1]) / segment.length,
      ];
      const from = direction(incoming);
      const to = direction(outgoing);
      const [p0, p1, p2, p3] = connector.controlPoints;
      expect(incoming.toNodeId).toBe(outgoing.fromNodeId);
      expect(incoming.fromNodeId).not.toBe(outgoing.toNodeId);
      for (let axis = 0; axis < 2; axis++) {
        expect(p0[axis]).toBeCloseTo(incoming.end[axis] - 3.5 * from[axis], 5);
        expect(p3[axis]).toBeCloseTo(outgoing.start[axis] + 3.5 * to[axis], 5);
      }
      const startTangent = [p1[0] - p0[0], p1[1] - p0[1]];
      const endTangent = [p3[0] - p2[0], p3[1] - p2[1]];
      expect(startTangent[0] * from[1] - startTangent[1] * from[0]).toBeCloseTo(0, 5);
      expect(endTangent[0] * to[1] - endTangent[1] * to[0]).toBeCloseTo(0, 5);
      expect(startTangent[0] * from[0] + startTangent[1] * from[1]).toBeGreaterThan(0);
      expect(endTangent[0] * to[0] + endTangent[1] * to[1]).toBeGreaterThan(0);
      const center = input.intersections[connector.junctionId].position;
      for (const point of connector.controlPoints) {
        expect(Math.abs(point[0] - center[0])).toBeLessThanOrEqual(3.5 + 1e-5);
        expect(Math.abs(point[1] - center[1])).toBeLessThanOrEqual(3.5 + 1e-5);
      }
      expect(connector.arcLength).toBeGreaterThan(0);
      expect(connector.arcLengthLut[0]).toBe(0);
      expect(connector.arcLengthLut.at(-1)).toBeCloseTo(connector.arcLength, 4);
      for (let i = 1; i < connector.arcLengthLut.length; i++) {
        expect(connector.arcLengthLut[i]).toBeGreaterThanOrEqual(connector.arcLengthLut[i - 1]);
      }
    }
  });

  it("supports the smallest grid without reversing vehicles immediately", () => {
    const input = graph(1);
    const roads = buildVehicleRoadData(input, 3.5);
    for (const incoming of input.segments) {
      const options = roads.connectors.filter((connector) => connector.incomingSegmentId === incoming.id);
      expect(options).toHaveLength(1);
      expect(input.segments[options[0].outgoingSegmentId].toNodeId).not.toBe(incoming.fromNodeId);
    }
  });
});

describe("seeded population", () => {
  it("reproduces the same population and changes placement with the seed", () => {
    const roads = buildVehicleRoadData(graph(), 3.5);
    const options = { count: 20, seed: 42, busFraction: 0.25 };
    const first = createVehiclePopulation(roads, options);
    expect(createVehiclePopulation(roads, options)).toEqual(first);
    expect(createVehiclePopulation(roads, { ...options, seed: 43 })).not.toEqual(first);
  });

  it.each([0, 0.2, 1])("admits only whole, separated bodies outside junction areas at bus share %s", (busFraction) => {
    const input = graph();
    const roads = buildVehicleRoadData(input, 3.5);
    const population = createVehiclePopulation(roads, { count: 100_000, seed: 91, busFraction });
    expect(population.requested).toBe(100_000);
    expect(population.admitted).toBeGreaterThan(0);
    expect(population.admitted).toBeLessThan(population.requested);
    expect(population.admitted).toBeLessThanOrEqual(roads.maximumPopulation);
    expect(population.states).toHaveLength(population.admitted);
    expect(population.cars + population.buses).toBe(population.admitted);
    if (busFraction === 0) expect(population.admitted).toBe(roads.maximumPopulation);

    const bySegment = new Map<number, { s: number; length: number }[]>();
    for (const state of population.states) {
      const segment = input.segments[state.segmentId];
      const profile = VEHICLE_PROFILES[state.typeId];
      const s = state.s;
      expect(Number.isFinite(s)).toBe(true);
      expect(s - profile.length / 2).toBeGreaterThanOrEqual(roads.guardDistance - 1e-5);
      expect(s + profile.length / 2).toBeLessThanOrEqual(segment.length - roads.guardDistance + 1e-5);
      expect(input.segments[state.nextSegmentId].fromNodeId).toBe(segment.toNodeId);
      expect(input.segments[state.nextSegmentId].toNodeId).not.toBe(segment.fromNodeId);
      const lane = bySegment.get(segment.id) ?? [];
      lane.push({ s, length: profile.length });
      bySegment.set(segment.id, lane);
    }
    for (const lane of bySegment.values()) {
      lane.sort((a, b) => a.s - b.s);
      for (let i = 1; i < lane.length; i++) {
        const gap = lane[i].s - lane[i - 1].s - (lane[i].length + lane[i - 1].length) / 2;
        expect(gap).toBeGreaterThanOrEqual(MINIMUM_GAP - 1e-5);
      }
    }
  });

  it.each([
    { count: -1 }, { count: 1.5 }, { count: NaN }, { count: Infinity },
    { busFraction: -0.1 }, { busFraction: 1.1 }, { busFraction: NaN },
    { seed: -1 }, { seed: 0.5 }, { seed: 2 ** 32 }, { seed: NaN },
  ])("rejects invalid population options %j", (invalid) => {
    const roads = buildVehicleRoadData(graph(), 3.5);
    expect(() => createVehiclePopulation(roads, { count: 20, seed: 42, busFraction: 0.1, ...invalid })).toThrow();
  });

  it("accepts empty populations and endpoint bus shares", () => {
    const roads = buildVehicleRoadData(graph(), 3.5);
    expect(createVehiclePopulation(roads, { count: 0, seed: 0, busFraction: 0 }).states).toEqual([]);
    expect(createVehiclePopulation(roads, { count: 10, seed: 0xffffffff, busFraction: 0 })).toMatchObject({ cars: 10, buses: 0 });
    expect(createVehiclePopulation(roads, { count: 10, seed: 0, busFraction: 1 })).toMatchObject({ cars: 0, buses: 10 });
  });
});

describe("vehicle profiles", () => {
  it("keeps car and bus physical parameters distinct", () => {
    expect(VEHICLE_PROFILES).toHaveLength(2);
    expect(VEHICLE_PROFILES[0]).toMatchObject({ typeId: 0, name: "car", length: 4.5, height: 1.6, width: 1.8, acceleration: 2.5, braking: 4 });
    expect(VEHICLE_PROFILES[1]).toMatchObject({ typeId: 1, name: "bus", length: 12, height: 3.2, width: 2.5, maxSpeed: 8.9, acceleration: 1, braking: 2 });
  });
});

describe("traffic signal clock", () => {
  it("repeats after 26 seconds and separates the two green directions", () => {
    expect(signalPhaseAt(0)).toEqual(signalPhaseAt(26));
    expect(signalPhaseAt(13)).toEqual(signalPhaseAt(39));
    expect(signalPhaseAt(0)).not.toEqual(signalPhaseAt(10));
    expect(signalPhaseAt(0)).not.toEqual(signalPhaseAt(13));
    expect(signalPhaseAt(13)).not.toEqual(signalPhaseAt(23));
  });

  it.each([
    [0, "green", "red"], [9.99, "green", "red"],
    [10, "amber", "red"], [12, "red", "red"],
    [13, "red", "green"], [22.99, "red", "green"],
    [23, "red", "amber"], [25, "red", "red"],
    [26, "green", "red"],
  ])("uses the expected phase at %s seconds", (time, eastWest, northSouth) => {
    expect(signalPhaseAt(time as number)).toEqual({ eastWest, northSouth });
  });
});
