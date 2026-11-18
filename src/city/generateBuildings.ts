import type { BuildingInstance, CityConfig, RoadGraph, Vec2 } from "./types";
import { pointSegmentDistance } from "./geometry";
import { random } from "../utils/random";
import { activityCenters } from "./generateRoadGraph";

/**
 *  For every city block:
 * (1) decide whether it should contain a building
 * (2) if so, generate one with position, size, style
 * (3) Returns a list of generated building instances
 */

export function generateBuildings(config: CityConfig, graph?: RoadGraph): BuildingInstance[] {
  const setback = 2; // gap between pavement and buildings
  const lotSize = config.blockSpacing - 2 * (config.laneWidth + setback);

  if (lotSize <= 0) {
    throw new RangeError(
      "Block spacing must leave room for building setbacks.",
    );
  }

  if (
    !Number.isFinite(config.buildingDensity) ||
    config.buildingDensity < 0 ||
    config.buildingDensity > 1
  ) {
    throw new RangeError("Building density must be between 0 and 1.");
  }

  const buildings: BuildingInstance[] = [];

  const rng = random(config.seed);

  const [downtown] = activityCenters(
    config.blocksX,
    config.blocksZ,
    random(config.seed),
  );

  for (let blockZ = 0; blockZ < config.blocksZ; blockZ++) {
    for (let blockX = 0; blockX < config.blocksX; blockX++) {
      const occupied = rng() < config.buildingDensity; // Probability of having a building
      const width = lotSize * (0.45 + rng() * 0.25);
      const depth = lotSize * (0.45 + rng() * 0.25);
      // const height = 8 + rng() * 52;

      // Taller the closer to downtown / activity center
      const distance = Math.hypot(
        blockX + 0.5 - downtown.x,
        blockZ + 0.5 - downtown.z,
      );
      const distanceFromCore = Math.max(0, distance - downtown.coreRadius);
      const downtownWeight = Math.max(0, 1 - distanceFromCore / downtown.falloff);
      const height = 16 + (12 + 102 * downtownWeight) * rng() ** 2;

      const styleId = Math.floor(rng() * 4); // presets

      // Skip "unoccupied" buildings
      if (!occupied) {
        continue;
      }

      const center: Vec2 = [(blockX + 0.5) * config.blockSpacing, (blockZ + 0.5) * config.blockSpacing];
      // Conservative footprint clearance: reject lots cut by a curved/diagonal road.
      const radius = Math.hypot(width, depth) / 2;
      if (graph && (graph.streets.some(street => street.centerline.slice(1).some((b, i) =>
        pointSegmentDistance(center, street.centerline[i], b) < radius + street.laneWidth + setback)) ||
        graph.intersections.some(node => Math.hypot(center[0] - node.position[0], center[1] - node.position[1]) < radius + graph.junctionRadius + setback))) continue;

      buildings.push({
        id: buildings.length,
        blockX,
        blockZ,
        center: [
          (blockX + 0.5) * config.blockSpacing,
          height / 2,
          (blockZ + 0.5) * config.blockSpacing,
        ],
        size: [width, height, depth],
        styleId,
      });
    }
  }

  return buildings;
}
