import type { BuildingInstance, CityConfig } from "./types";
import { random } from "../utils/random";

/**
 *  For every city block:
 * (1) decide whether it should contain a building
 * (2) if so, generate one with position, size, style
 * (3) Returns a list of generated building instances
 */

export function generateBuildings(config: CityConfig): BuildingInstance[] {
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

  for (let blockZ = 0; blockZ < config.blocksZ; blockZ++) {
    for (let blockX = 0; blockX < config.blocksX; blockX++) {
      const occupied = rng() < config.buildingDensity; // Probability of having a building
      const width = lotSize * (0.65 + rng() * 0.35);
      const depth = lotSize * (0.65 + rng() * 0.35);
      const height = 8 + rng() * 52;
      const styleId = Math.floor(rng() * 4); // presets

      // Skip "unoccupied" buildings
      if (!occupied) {
        continue;
      }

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
