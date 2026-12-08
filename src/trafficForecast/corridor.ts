import { buildRoadGraph } from "../city/buildRoadGraph";
import type { RoadGraph, Vec2 } from "../city/types";
import { CAR_TYPE_ID, MINIMUM_GAP, vehicleProfile } from "../vehicles/profiles";
import type { VehicleRoadData } from "../vehicles/types";
import type { ForecastCell, ForecastMovement, ForecastTopology } from "./model";

export const CORRIDOR_JUNCTION_IDS = [1, 2] as const;

/** Select disjoint local signal groups without assuming regular grid coordinates. */
export function localForecastJunctionGroups(graph: RoadGraph): number[][] {
  const eligible = new Set(graph.intersections.filter(node => !node.boundary
    && graph.outgoingSegmentIds[node.id].length >= 2).map(node => node.id));
  const center = graph.intersections.reduce((sum, node) =>
    [sum[0] + node.position[0], sum[1] + node.position[1]], [0, 0]);
  const distance = (id: number) => {
    const [x, z] = graph.intersections[id].position;
    return Math.hypot(x - center[0] / graph.intersections.length, z - center[1] / graph.intersections.length);
  };
  const ordered = [...eligible].sort((a, b) => distance(a) - distance(b) || a - b);
  const groups: number[][] = [];
  for (const id of ordered) {
    if (!eligible.has(id)) continue;
    const group = [id];
    eligible.delete(id);
    for (let i = 0; i < group.length && group.length < 3; i++) {
      for (const roadId of graph.outgoingSegmentIds[group[i]]) {
        const neighbor = graph.segments[roadId].toNodeId;
        if (!eligible.delete(neighbor)) continue;
        group.push(neighbor);
        if (group.length === 3) break;
      }
    }
    groups.push(group);
    if (groups.length === 8) break;
  }
  return groups;
}

// Builds a road graph with 2 controleld junctions (1, 2) and streets connecting them
/**
 * Forecast engine only needs road cells -> need live road graph to have vebicle admisions and displayed signals (and then evetually turn vehicle positions into forecast counts)
 */
export function buildSignalCorridor(spacing: number, laneWidth: number) {

  // 8 nodes in a (x,z) grid with streets connecting each node. Spacing=number between each node (accounting for road space)
  const positions: Vec2[] = [
    [0, spacing], [spacing, spacing], [2 * spacing, spacing], [3 * spacing, spacing],
    [spacing, 0], [spacing, 2 * spacing], [2 * spacing, 0], [2 * spacing, 2 * spacing],
  ];
  const streets = [[0, 1], [1, 2], [2, 3], [4, 1], [1, 5], [6, 2], [2, 7]];
  return buildRoadGraph({
    laneWidth,
    nodes: positions.map((position, id) => ({ position, boundary: id !== 1 && id !== 2 })),
    streets: streets.map(([fromNodeId, toNodeId]) => ({ fromNodeId, toNodeId })),
  });
}

export function cityForecastJunctionIds(
  graph: RoadGraph, blocksX: number, blocksZ: number, rowOffset = 0,
): [number, number, number] {
  const centerX = Math.floor(blocksX / 2);
  const row = Math.floor(blocksZ / 2) + rowOffset;
  function nodeAt(x: number) {
    const node = graph.intersections.find(node => !node.boundary && node.gridX === x && node.gridZ === row);
    if (!node) throw new RangeError("Neighborhood forecasting needs three adjacent interior grid junctions.");
    return node.id;
  }
  return [nodeAt(centerX - 1), nodeAt(centerX), nodeAt(centerX + 1)];
}

export function hotspotRoadId(graph: RoadGraph, ids: readonly [number, number, number]): number {
  const road = graph.segments.find(road => road.fromNodeId === ids[1] && road.toNodeId === ids[2]);
  if (!road) throw new RangeError("The hotspot needs an eastbound road between the controlled junctions.");
  return road.id;
}

export interface ForecastNeighborhood {
  readonly topology: ForecastTopology;
  /** City road ID indexed lookup. Unmodeled roads carry the u32 sentinel. */
  readonly roadToCell: Uint32Array<ArrayBuffer>;
  readonly roadIds: readonly number[];
}

export function buildForecastNeighborhood(
  roads: VehicleRoadData,
  junctionNodeIds: readonly number[],
): ForecastNeighborhood {
  const selected = new Set(junctionNodeIds);
  const segments = roads.segments.filter(road => selected.has(road.fromNodeId) || selected.has(road.toNodeId));
  const roadIds = segments.map(road => road.id);
  const roadToCell = new Uint32Array(roads.segments.length).fill(0xffffffff);
  roadIds.forEach((roadId, cell) => { roadToCell[roadId] = cell; });

  const cells: ForecastCell[] = [];
  const movements: ForecastMovement[] = [];
  const vehicleSpacing = vehicleProfile(CAR_TYPE_ID).length + MINIMUM_GAP;
  const flowLimit = 1; // vehicles per one-second forecast step
  const boundedByCity = segments.length < roads.segments.length;
  // Uncontrolled city signals serve an approach for 10 seconds per 26-second cycle.
  const boundaryFlowLimit = boundedByCity ? flowLimit * 10 / 26 : flowLimit;

  for (const [cell, road] of segments.entries()) {
    const junctionIndex = junctionNodeIds.indexOf(road.toNodeId);
    const first = road.connectorOffset;
    const connectorIds = roads.transitionConnectorIds.subarray(first, first + road.connectorCount);
    // Connector occupants still belong to the incoming cell. Allow space for
    // them in addition to the maximum number of centers on the road itself.
    const connectorSpace = connectorIds.reduce((sum, id) => sum + 1 + Math.floor(roads.connectors[id].arcLength / vehicleSpacing), 0);
    const capacity = 1 + Math.floor(road.length / vehicleSpacing) + connectorSpace;
    const usableApproach = road.length - 2 * roads.guardDistance;
    const spillbackThreshold = Math.max(1, Math.floor((usableApproach + MINIMUM_GAP) / vehicleSpacing));
    const receivingRoad = selected.has(road.fromNodeId);
    cells.push({
      capacity, sendLimit: flowLimit, receiveLimit: flowLimit,
      sendFactor: Math.min(1, road.speedLimit / road.length), receiveFactor: 1,
      queueThreshold: 0, spillbackThreshold,
      spillbackWeight: receivingRoad && (boundedByCity || junctionIndex >= 0) ? 3 : 0,
    });

    if (junctionIndex < 0) {
      // The receiving road buffers traffic before it can leave the neighborhood.
      movements.push({ fromCell: cell, toCell: null, junctionIndex: null, greenPhaseMask: 0,
        turnFraction: 1, flowLimit: boundaryFlowLimit });
      continue;
    }

    const phase = Math.abs(road.direction[0]) >= Math.abs(road.direction[1]) ? 0 : 1;
    for (const connectorId of connectorIds) {
      const downstream = roads.connectors[connectorId].outgoingSegmentId;
      movements.push({ fromCell: cell, toCell: roadToCell[downstream], junctionIndex,
        greenPhaseMask: 1 << phase, turnFraction: 1 / connectorIds.length, flowLimit });
    }
  }
  return { topology: { cells, movements, junctionNodeIds }, roadToCell, roadIds };
}

export function buildCorridorForecastTopology(
  roads: VehicleRoadData,
  junctionNodeIds: readonly number[],
): ForecastTopology {
  return buildForecastNeighborhood(roads, junctionNodeIds).topology;
}
