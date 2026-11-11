import { describe, expect, it } from "vitest";
import { generateRoadGraph } from "../../src/city/generateRoadGraph";
import { buildRoadGraph } from "../../src/city/buildRoadGraph";
import { samplePath } from "../../src/city/geometry";
import { buildVehicleRoadData, packVehicleRoadData, vehiclePoseAt, ROAD_GPU_STRIDE } from "../../src/vehicles/roadAdapter";
import { createVehiclePopulation } from "../../src/vehicles/population";

const config = { blocksX: 4, blocksZ: 4, blockSpacing: 65, laneWidth: 3.5, buildingDensity: 0, seed: 12345 };

describe("city topology / vehicle integration", () => {
  for (const topology of ["grid", "district"] as const) it(`${topology}: preserves input and joins full lane paths and connectors continuously`, () => {
    const graph = generateRoadGraph({ ...config, topology });
    const original = structuredClone(graph);
    const roads = buildVehicleRoadData(graph, 3.5);
    expect(graph).toEqual(original);
    for (const connector of roads.connectors) {
      const incoming = roads.segments[connector.incomingSegmentId], outgoing = roads.segments[connector.outgoingSegmentId];
      const pose = (segmentId: number, phase: 0 | 1, s: number) => vehiclePoseAt(roads, { typeId: 1, segmentId, connectorId: connector.id, phase, s });
      const before = pose(incoming.id, 0, incoming.length - 3.5), enter = pose(incoming.id, 1, 0);
      const exit = pose(incoming.id, 1, connector.arcLength), after = pose(outgoing.id, 0, 3.5);
      expect(Math.hypot(before.x - enter.x, before.z - enter.z)).toBeLessThan(1e-5);
      expect(Math.hypot(exit.x - after.x, exit.z - after.z)).toBeLessThan(1e-5);
      expect(Math.cos(before.heading - enter.heading)).toBeCloseTo(1, 5);
      expect(Math.cos(exit.heading - after.heading)).toBeCloseTo(1, 5);
      expect(graph.outgoingMovementIds[incoming.id].some(id => graph.movements[id].toSegmentId === outgoing.id)).toBe(true);
    }
    const packed = packVehicleRoadData(roads), u = new Uint32Array(packed.roads), points = new Float32Array(packed.points);
    expect(packed.roads.byteLength).toBe(roads.segments.length * ROAD_GPU_STRIDE);
    for (const road of roads.segments) {
      const base = road.id * ROAD_GPU_STRIDE / 4;
      expect(u[base + 13]).toBe(road.path.length);
      expect(points[u[base + 12] * 4]).toBeCloseTo(road.path[0][0], 3);
      const center = samplePath(road.path, road.length / 2).position;
      const pose = vehiclePoseAt(roads, { typeId: 0, segmentId: road.id, connectorId: 0, phase: 0, s: road.length / 2 });
      expect([pose.x, pose.z]).toEqual(center);
    }
  });

  it("admits 2,000 vehicles with the PR's 12m buses in the district", () => {
    const roads = buildVehicleRoadData(generateRoadGraph({ ...config, blocksX: 16, blocksZ: 16, topology: "district" }), 3.5);
    expect(createVehiclePopulation(roads, { count: 2000, seed: 12345, busFraction: 0.1 })).toMatchObject({ admitted: 2000, cars: 1800, buses: 200 });
  });

  it("keeps one-way sink routes explicit rather than inventing an exit", () => {
    const graph = buildRoadGraph({ laneWidth: 3.5, nodes: [{ position: [0, 0] }, { position: [100, 0] }], streets: [{ fromNodeId: 0, toNodeId: 1, oneWay: true }] });
    const roads = buildVehicleRoadData(graph, 3.5);
    expect(roads.connectors).toHaveLength(0);
    const population = createVehiclePopulation(roads, { count: 4, seed: 5, busFraction: 0.25 });
    expect(population.admitted).toBe(4);
    expect(population.states.every(v => v.nextSegmentId === 0xffffffff && v.connectorId === 0xffffffff)).toBe(true);
  });
});
