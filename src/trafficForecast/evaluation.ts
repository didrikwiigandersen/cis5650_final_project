import type { CityConfig, RoadGraph } from "../city/types";
import { random } from "../utils/random";
import { CAR_TYPE_ID, BUS_TYPE_ID, MINIMUM_GAP, vehicleProfile } from "../vehicles/profiles";
import { buildVehicleRoadData } from "../vehicles/roadAdapter";
import type { VehicleInitialState, VehicleRoadSegment, VehicleTypeId } from "../vehicles/types";
import { buildForecastNeighborhood } from "./corridor";
import { validateForecastTopology } from "./model";

export const EVALUATION_SCENARIOS = ["hotspot", "sparse", "empty", "moderate", "downtown"] as const;
export type EvaluationScenario = (typeof EVALUATION_SCENARIOS)[number];
export type EvaluationTopology = "grid" | "district";

export const EVALUATION_BLOCKS = 32;
export const EVALUATION_BUS_FRACTION = 0.1;

export function evaluationCityConfig(topology: EvaluationTopology): CityConfig {
  return {
    blocksX: EVALUATION_BLOCKS, blocksZ: EVALUATION_BLOCKS, blockSpacing: 65, laneWidth: 3.5,
    topology, layoutVariation: topology === "grid" ? 0 : 0.5, buildingDensity: 0.75, seed: 12345,
  };
}

const OFFSETS = [
  [0, 0], [-2, 0], [5, 0], [-6, 0], [0, 6], [0, -6], [6, 6], [-6, -6],
  [10, 0], [-10, 0], [0, 10], [0, -10], [10, 10], [-10, -10], [-10, 10], [10, -10],
] as const;

function approachAxis(road: VehicleRoadSegment): number {
  return Math.abs(road.direction[0]) >= Math.abs(road.direction[1]) ? 0 : 1;
}

export function createEvaluationLayout(graph: RoadGraph, config: CityConfig) {
  const roads = buildVehicleRoadData(graph, config.laneWidth);
  const spacing = config.blockSpacing;
  const centerX = config.blocksX * spacing / 2;
  const centerZ = config.blocksZ * spacing / 2;
  const outgoing = graph.outgoingSegmentIds.map(ids => ids.map(id => roads.segments[id]));
  const usable = roads.segments.map(road => Math.max(0, road.length - 2 * roads.guardDistance));
  const legalTurns = roads.segments.map(road => Array.from(
    roads.transitionConnectorIds.subarray(road.connectorOffset, road.connectorOffset + road.connectorCount),
    id => roads.connectors[id],
  ));

  const candidates = roads.segments.flatMap(first => legalTurns[first.id].flatMap(turn => {
    const second = roads.segments[turn.outgoingSegmentId];
    const ids = [first.fromNodeId, first.toNodeId, second.toNodeId] as const;
    if (ids.some(id => graph.intersections[id].boundary) || ids[0] === ids[2]) return [];
    const degreePenalty = ids.reduce((sum, id) => sum + Math.abs(outgoing[id].length - 4) * 0.55, 0);
    const lengthPenalty = (Math.abs(first.length - spacing) + Math.abs(second.length - spacing)) / spacing;
    const [ax, az] = graph.intersections[ids[0]].position;
    const [bx, bz] = graph.intersections[ids[1]].position;
    const [cx, cz] = graph.intersections[ids[2]].position;
    const direction = ((bx - ax) * (cx - bx) + (bz - az) * (cz - bz)) / (first.length * second.length);
    const receiving = legalTurns[second.id]
      .map(connector => roads.segments[connector.outgoingSegmentId])
      .filter(road => road.toNodeId !== ids[0] && usable[road.id] >= spacing / 2)
      .sort((a, b) => {
        const endA = graph.intersections[a.toNodeId].position;
        const endB = graph.intersections[b.toNodeId].position;
        const alignment = (end: readonly number[], length: number) =>
          ((end[0] - cx) * (cx - bx) + (end[1] - cz) * (cz - bz)) / length;
        return alignment(endB, b.length) - alignment(endA, a.length) || a.id - b.id;
      })[0];
    return [{ ids, first, second, receiving, x: bx, z: bz,
      penalty: degreePenalty + lengthPenalty + 2 * Math.max(0, 1 - direction) }];
  }));

  const covered = new Set<number>();
  const groups = OFFSETS.slice(0, config.topology === "grid" ? 16 : 8).map(([dx, dz], index) => {
    const goalX = centerX + dx * spacing;
    const goalZ = centerZ + dz * spacing;
    const cost = (candidate: (typeof candidates)[number]) => candidate.penalty
      + Math.hypot(candidate.x - goalX, candidate.z - goalZ) / spacing;
    const choice = candidates
      .filter(candidate => candidate.ids.every(id => !covered.has(id))
        && (index !== 0 || (candidate.receiving && approachAxis(candidate.second) === 1
          && usable[candidate.second.id] >= spacing / 2)))
      .sort((a, b) => cost(a) - cost(b) || a.first.id - b.first.id || a.second.id - b.second.id)[0];
    if (!choice) throw new Error(`Cannot find evaluation neighborhood ${index + 1}.`);
    choice.ids.forEach(id => covered.add(id));
    validateForecastTopology(buildForecastNeighborhood(roads, choice.ids).topology);
    return choice;
  });
  const primary = groups[0];
  const centralDistance = (position: readonly number[]) =>
    Math.hypot(position[0] - centerX, position[1] - centerZ);
  const core = new Set(graph.intersections.filter(node => !node.boundary)
    .sort((a, b) => centralDistance(a.position) - centralDistance(b.position) || a.id - b.id)
    .slice(0, 9).map(node => node.id));
  return {
    graph, roads, core, usable, legalTurns,
    neighborhoods: groups.map(group => group.ids),
    neighborhoodAxes: groups.map(({ ids, first, second }) =>
      ids.map((_, index) => approachAxis(index === 2 ? second : first))),
    hotspotRoad: primary.second.id,
    feederRoad: primary.first.id,
    receivingRoad: primary.receiving!.id,
  };
}

export type EvaluationLayout = ReturnType<typeof createEvaluationLayout>;

export function createEvaluationPopulation(layout: EvaluationLayout, scenario: EvaluationScenario, seed: number) {
  const { roads, usable, legalTurns, core, hotspotRoad, feederRoad, receivingRoad } = layout;
  const rng = random(seed);
  const lanesByTarget = new Map<number, number[]>();
  for (const road of roads.segments) {
    let target = 0;
    if (scenario === "sparse") target = 0.012;
    if (scenario === "moderate") target = road.id === hotspotRoad ? 0.68 : road.id === receivingRoad ? 0 : 0.07;
    if (scenario === "downtown") target = core.has(road.toNodeId) ? 0.89 : 0.012;
    if (scenario === "hotspot") {
      target = road.id === hotspotRoad ? 0.94 : road.id === feederRoad ? 0.40 : road.id === receivingRoad ? 0 : 0.012;
    }
    if (!lanesByTarget.has(target)) lanesByTarget.set(target, []);
    lanesByTarget.get(target)!.push(road.id);
  }

  const states: VehicleInitialState[] = [];
  let buses = 0;
  let vehicles = 0;
  const bands = [];
  for (const [target, laneIds] of [...lanesByTarget].sort(([a], [b]) => b - a)) {
    for (let i = laneIds.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [laneIds[i], laneIds[j]] = [laneIds[j], laneIds[i]];
    }
    const usableMeters = laneIds.reduce((sum, id) => sum + usable[id], 0);
    const bins: VehicleTypeId[][] = laneIds.map(() => []);
    const occupied = new Float64Array(laneIds.length);
    const targetMeters = usableMeters * target;
    let remaining = targetMeters;
    let placed = true;
    while (remaining >= vehicleProfile(CAR_TYPE_ID).length / 2 && placed) {
      placed = false;
      for (const [index, lane] of laneIds.entries()) {
        const gap = bins[index].length > 0 ? MINIMUM_GAP : 0;
        const preferBus = buses < Math.round((vehicles + 1) * EVALUATION_BUS_FRACTION);
        const carSpace = vehicleProfile(CAR_TYPE_ID).length + gap;
        const busSpace = vehicleProfile(BUS_TYPE_ID).length + gap;
        const spare = usable[lane] - occupied[index];
        const maxSpace = Math.min(spare + 1e-6, remaining + carSpace / 2);
        const type = preferBus && lane !== hotspotRoad && busSpace <= maxSpace ? BUS_TYPE_ID : CAR_TYPE_ID;
        const space = type === BUS_TYPE_ID ? busSpace : carSpace;
        if (space > maxSpace) continue;
        placed = true;
        bins[index].push(type);
        occupied[index] += space;
        remaining -= space;
        vehicles++;
        if (type === BUS_TYPE_ID) buses++;
      }
    }

    for (const [index, lane] of laneIds.entries()) {
      const bin = bins[index];
      const slack = Math.max(0, usable[lane] - occupied[index]);
      const queued = target >= 0.30;
      const spaced = queued ? 0 : slack / (bin.length + 1);
      let rear = roads.guardDistance + (queued ? slack : spaced);
      for (const typeId of bin) {
        const half = vehicleProfile(typeId).length / 2;
        const forcedExit = scenario === "hotspot" && lane === feederRoad ? hotspotRoad
          : (scenario === "hotspot" || scenario === "moderate") && lane === hotspotRoad ? receivingRoad
          : undefined;
        const choices = legalTurns[lane];
        const connector = choices.find(turn => turn.outgoingSegmentId === forcedExit)
          ?? choices[Math.floor(rng() * choices.length)];
        states.push({
          typeId, segmentId: lane, nextSegmentId: connector?.outgoingSegmentId ?? 0xffffffff,
          connectorId: connector?.id ?? 0xffffffff, phase: 0, s: rear + half, speed: 0,
          rngState: (Math.floor(rng() * 2 ** 32) >>> 0) || 1, ownedJunctionId: null,
        });
        rear += 2 * half + MINIMUM_GAP + spaced;
      }
    }
    bands.push({ targetStorageFraction: target, laneCount: laneIds.length, usableMeters,
      occupiedMeters: targetMeters - remaining, vehicleCount: bins.reduce((sum, bin) => sum + bin.length, 0) });
  }
  return { states, buses, bands };
}
