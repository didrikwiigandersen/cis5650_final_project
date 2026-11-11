import type { CityConfig, CityData } from "./types";
import { generateRoadGraph } from "./generateRoadGraph";
import { generateBuildings } from "./generateBuildings";

export function generateCity(config: CityConfig): CityData {
  const cityConfig = { ...config };
  const roadGraph = generateRoadGraph(cityConfig);

  return {
    config: cityConfig,
    roadGraph,
    buildings: generateBuildings(cityConfig, roadGraph),
  };
}
