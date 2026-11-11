import type { CityConfig, RoadGraph } from "./types";

// Turns road graph into triangle vertices for drawing the ground and "pavement/asphalt"
// Returns a flat Float32Array of [x, y, z] for each vertex
export function buildCityVertices(
  graph: RoadGraph,
  config: CityConfig,
): Float32Array {
  const positions: number[] = [];
  const halfRoad = config.laneWidth;
  const pavementY = 0.05;

  // Prettier is formatting these functions weirdly ;-;

  // Builds rectangles out of triangles. Takes X/Z bound with a height y ->
  // splits the rectangle into two triangles and appends 6 vertices (18 floats)
  function addRectangle(
    minX: number,
    minZ: number,
    maxX: number,
    maxZ: number,
    y: number,
  ): void {
    positions.push(
      minX,
      y,
      minZ,
      minX,
      y,
      maxZ,
      maxX,
      y,
      minZ,

      maxX,
      y,
      minZ,
      minX,
      y,
      maxZ,
      maxX,
      y,
      maxZ,
    );
  }

  // Ground extends one block beyond the city in each direction
  const cityWidth = config.blocksX * config.blockSpacing;
  const cityDepth = config.blocksZ * config.blockSpacing;
  const margin = config.blockSpacing;
  addRectangle(-margin, -margin, cityWidth + margin, cityDepth + margin, 0);

  for (const segment of graph.segments) {
    // Draw each physical street once
    if (segment.fromNodeId > segment.toNodeId) continue;

    const [fromX, fromZ] = graph.intersections[segment.fromNodeId]!.position;
    const [toX, toZ] = graph.intersections[segment.toNodeId]!.position;

    // Leave room for the intersection square at each end
    if (fromZ === toZ) {
      addRectangle(
        fromX + halfRoad,
        fromZ - halfRoad,
        toX - halfRoad,
        fromZ + halfRoad,
        pavementY,
      );
    } else {
      addRectangle(
        fromX - halfRoad,
        fromZ + halfRoad,
        fromX + halfRoad,
        toZ - halfRoad,
        pavementY,
      );
    }
  }

  for (const {
    position: [x, z],
  } of graph.intersections) {
    addRectangle(
      x - halfRoad,
      z - halfRoad,
      x + halfRoad,
      z + halfRoad,
      pavementY,
    );
  }

  // Add an arrow midpoint of the road segment to indicate direction of directed road
  const arrowY = 0.1;
  const arrowLength = 3;
  const arrowHalfWidth = config.laneWidth * 0.2;

  for (const segment of graph.segments) {
    const [startX, startZ] = segment.start;
    const [endX, endZ] = segment.end;

    // Unit vector pointing along the lane
    const dx = (endX - startX) / segment.length;
    const dz = (endZ - startZ) / segment.length;

    // Perpendicular unit vector
    const sideX = -dz;
    const sideZ = dx;

    const centerX = (startX + endX) / 2;
    const centerZ = (startZ + endZ) / 2;

    const tipX = centerX + (dx * arrowLength) / 2;
    const tipZ = centerZ + (dz * arrowLength) / 2;
    const baseX = centerX - (dx * arrowLength) / 2;
    const baseZ = centerZ - (dz * arrowLength) / 2;

    positions.push(
      tipX,
      arrowY,
      tipZ,
      baseX + sideX * arrowHalfWidth,
      arrowY,
      baseZ + sideZ * arrowHalfWidth,
      baseX - sideX * arrowHalfWidth,
      arrowY,
      baseZ - sideZ * arrowHalfWidth,
    );
  }

  return new Float32Array(positions);
}
