import { buildRoadGraph } from "../city/buildRoadGraph";
import type { Vec2 } from "../city/types";
import { CAR_TYPE_ID, MINIMUM_GAP, vehicleProfile } from "../vehicles/profiles";
import type { VehicleRoadData } from "../vehicles/types";
import type { ForecastCell, ForecastMovement, ForecastTopology } from "./model";

export const CORRIDOR_JUNCTION_IDS = [1, 2] as const;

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

export function buildCorridorForecastTopology(
  roads: VehicleRoadData,
  junctionNodeIds: readonly number[],
): ForecastTopology {
  const cells: ForecastCell[] = [];
  const movements: ForecastMovement[] = [];
  const vehicleSpacing = vehicleProfile(CAR_TYPE_ID).length + MINIMUM_GAP;
  const flowLimit = 1; // vehicles per one-second forecast step

  // Road IDs are dense => The GPU uses the same index for roads and count cells.
  for (const road of roads.segments) {
    const junctionIndex = junctionNodeIds.indexOf(road.toNodeId);
    const first = road.connectorOffset;
    const connectorIds = roads.transitionConnectorIds.subarray(first, first + road.connectorCount);
    // Connector occupants still belong to the incoming cell. Allow space for
    // them in addition to the maximum number of centers on the road itself.
    const connectorSpace = connectorIds.reduce((sum, id) => sum + 1 + Math.floor(roads.connectors[id].arcLength / vehicleSpacing), 0);
    const capacity = 1 + Math.floor(road.length / vehicleSpacing) + connectorSpace;
    const usableApproach = road.length - 2 * roads.guardDistance;
    const spillbackThreshold = Math.max(1, Math.floor((usableApproach + MINIMUM_GAP) / vehicleSpacing));
    const isConnectingBlock = junctionIndex >= 0 && junctionNodeIds.includes(road.fromNodeId);
    cells.push({
      capacity, sendLimit: flowLimit, receiveLimit: flowLimit,
      sendFactor: Math.min(1, road.speedLimit / road.length), receiveFactor: 1,
      queueThreshold: 0, spillbackThreshold, spillbackWeight: isConnectingBlock ? 3 : 0,
    });

    if (junctionIndex < 0) {
      // A departure from the modeled corridor is a sink in the forecast.
      movements.push({ fromCell: road.id, toCell: null, junctionIndex: null, greenPhaseMask: 0,
        turnFraction: 1, flowLimit });
      continue;
    }

    const phase = Math.abs(road.direction[0]) >= Math.abs(road.direction[1]) ? 0 : 1;
    for (const connectorId of connectorIds) {
      movements.push({ fromCell: road.id, toCell: roads.connectors[connectorId].outgoingSegmentId,
        junctionIndex, greenPhaseMask: 1 << phase, turnFraction: 1 / connectorIds.length, flowLimit });
    }
  }
  return { cells, movements, junctionNodeIds };
}
