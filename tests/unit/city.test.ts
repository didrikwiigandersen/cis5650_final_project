import { assert, test } from "vitest";
import { generateCity } from "../../src/city/generateCity";
import { generateRoadGraph } from "../../src/city/generateRoadGraph";
import { buildRoadGraph } from "../../src/city/buildRoadGraph";
import { buildCityVertices } from "../../src/city/buildCityVertices";
import { pathLength, pointSegmentDistance } from "../../src/city/geometry";
import type { CityConfig } from "../../src/city/types";

const config: CityConfig = { blocksX: 4, blocksZ: 4, blockSpacing: 65, laneWidth: 3.5, buildingDensity: 0.75, seed: 12345 };

test("grid counts, boundary metadata, contiguous IDs and deterministic generation", () => {
  const city = generateCity(config), graph = city.roadGraph;
  assert.equal(graph.intersections.length, 25);
  assert.equal(graph.segments.length, 80);
  assert.equal(graph.intersections.filter(node => node.boundary).map(node => node.id).length, 16);
  assert.deepEqual(city, generateCity(config));
  for (const [id, lane] of graph.segments.entries()) {
    assert.equal(lane.id, id);
    assert.ok(graph.outgoingSegmentIds[lane.fromNodeId].includes(id));
    assert.equal(lane.length, pathLength(lane.path));
    for (const movementId of graph.outgoingMovementIds[id]) {
      const movement = graph.movements[movementId];
      assert.deepEqual(movement.path[0], lane.end);
      assert.deepEqual(movement.path.at(-1), graph.segments[movement.toSegmentId].start);
      assert.equal(movement.nodeId, lane.toNodeId);
      assert.equal(graph.segments[movement.toSegmentId].fromNodeId, lane.toNodeId);
    }
  }
});

test("district includes diagonals, bends and T-junctions and remains connected", () => {
  const graph = generateRoadGraph({ ...config, blocksX: 8, blocksZ: 8, topology: "district" });
  assert.ok(graph.streets.some(s => s.centerline.length > 2));
  assert.ok(graph.streets.some(s => {
    const a = graph.intersections[s.fromNodeId], b = graph.intersections[s.toNodeId];
    return a.gridX !== b.gridX && a.gridZ !== b.gridZ;
  }));
  assert.ok(graph.outgoingSegmentIds.some(ids => ids.length === 3));
  const seen = new Set([0]), queue = [0];
  for (const id of queue) for (const segmentId of graph.outgoingSegmentIds[id]) {
    const to = graph.segments[segmentId].toNodeId;
    if (!seen.has(to)) { seen.add(to); queue.push(to); }
  }
  assert.equal(seen.size, graph.intersections.length);
});

test("custom one-way/curved networks, dead-end U-turns and sink lanes", () => {
  const graph = buildRoadGraph({ laneWidth: 3.5,
    nodes: [{ position: [0, 0], boundary: true }, { position: [60, 30] }, { position: [120, 0], boundary: true }],
    streets: [{ fromNodeId: 0, toNodeId: 1, centerline: [[0, 0], [30, 10], [60, 30]] }, { fromNodeId: 1, toNodeId: 2, oneWay: true }] });
  assert.equal(graph.segments.length, 3);
  assert.deepEqual(graph.intersections.filter(node => node.boundary).map(node => node.id), [0, 2]);
  assert.equal(graph.outgoingMovementIds[2].length, 0);
  assert.ok(graph.movements.some(m => graph.segments[m.fromSegmentId].streetId === graph.segments[m.toSegmentId].streetId));
});

test("invalid topology inputs fail before GPU upload", () => {
  for (const overrides of [{ blocksX: 0 }, { blockSpacing: 10 }, { laneWidth: NaN }, { topology: "unknown" }, { buildingDensity: 2 }]) {
    assert.throws(() => generateCity({ ...config, ...overrides } as CityConfig), RangeError);
  }
  assert.throws(() => buildRoadGraph({ laneWidth: 3.5, nodes: [{ position: [0, 0] }, { position: [60, 0] }], streets: [{ fromNodeId: 0, toNodeId: 4 }] }), RangeError);
});

test("at-grade crossings require explicit intersection nodes", () => {
  assert.throws(() => buildRoadGraph({ laneWidth: 3.5,
    nodes: [{ position: [0, 0] }, { position: [60, 60] }, { position: [0, 60] }, { position: [60, 0] }],
    streets: [{ fromNodeId: 0, toNodeId: 1 }, { fromNodeId: 2, toNodeId: 3 }] }), /shared intersection/);
  assert.throws(() => buildRoadGraph({ laneWidth: 3.5,
    nodes: [{ position: [0, 0] }, { position: [60, 0] }],
    streets: [{ fromNodeId: 0, toNodeId: 1 }, { fromNodeId: 1, toNodeId: 0 }] }), /shared intersection/);
});

test("irregular road rendering is finite and buildings clear road footprints", () => {
  const city = generateCity({ ...config, topology: "district" });
  const vertices = buildCityVertices(city.roadGraph, city.config);
  assert.ok(vertices.length > 0 && vertices.length % 9 === 0 && vertices.every(Number.isFinite));
  for (const building of city.buildings) {
    const radius = Math.hypot(building.size[0], building.size[2]) / 2;
    for (const street of city.roadGraph.streets) for (let i = 1; i < street.centerline.length; i++) {
      assert.ok(pointSegmentDistance([building.center[0], building.center[2]], street.centerline[i - 1], street.centerline[i]) >= radius + street.laneWidth + 2);
    }
  }
});
