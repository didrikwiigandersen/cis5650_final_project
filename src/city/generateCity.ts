import type { CityConfig, CityData } from "./types";
import { generateRoadGraph } from "./generateRoadGraph";
import { generateBuildings } from "./generateBuildings";

export function generateCity(config: CityConfig): CityData {
  const cityConfig = { ...config };

  return {
    config: cityConfig,
    roadGraph: generateRoadGraph(cityConfig),
    buildings: generateBuildings(cityConfig),
  };
}
