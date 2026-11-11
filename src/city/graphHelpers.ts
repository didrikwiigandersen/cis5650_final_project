import type { RoadGraph } from "./types";

// Selects outermost row and column on each side
// Avoids duplicating corners
// Intended use: source nodes for where vehicles can enter and exit city
export function getBoundaryNodeIds(graph: RoadGraph): number[] {
  let maxX = 0;
  let maxZ = 0;

  for (const node of graph.intersections) {
    maxX = Math.max(maxX, node.gridX);
    maxZ = Math.max(maxZ, node.gridZ);
  }

  return graph.intersections
    .filter(
      (node) =>
        node.gridX === 0 ||
        node.gridZ === 0 ||
        node.gridX === maxX ||
        node.gridZ === maxZ,
    )
    .map((node) => node.id);
}
