import type { CityConfig, Intersection, RoadGraph, RoadSegment } from "./types";

// 20 mph ~ 11.17 m/s -> school zone speed :)
const SPEED_LIMIT = 11.17;

export function generateRoadGraph(config: CityConfig): RoadGraph {
  const { blocksX, blocksZ, blockSpacing, laneWidth } = config;

  // A. Validate config input
  if (
    !Number.isSafeInteger(blocksX) ||
    blocksX < 1 ||
    !Number.isSafeInteger(blocksZ) ||
    blocksZ < 1
  ) {
    throw new RangeError("Block counts must be positive integers.");
  }

  if (
    !Number.isFinite(blockSpacing) ||
    !Number.isFinite(laneWidth) ||
    laneWidth <= 0 ||
    blockSpacing <= 2 * laneWidth
  ) {
    throw new RangeError(
      "Lane width must be positive and block spacing must exceed two lane widths.",
    );
  }

  // B. Number intersections left to right, then top to bottom
  const rowWidth = blocksX + 1;
  const intersections: Intersection[] = [];

  for (let gz = 0; gz <= blocksZ; gz++) {
    for (let gx = 0; gx <= blocksX; gx++) {
      intersections.push({
        id: gz * rowWidth + gx,
        gridX: gx,
        gridZ: gz,
        position: [gx * blockSpacing, gz * blockSpacing],
      });
    }
  }

  const segments: RoadSegment[] = [];
  const outgoingSegmentIds = intersections.map((): number[] => []);

  // C. Add one travel direction and record it on its source node
  function addDirectedSegment(from: Intersection, to: Intersection): void {

    // Find direction and length
    const [fromX, fromZ] = from.position;
    const [toX, toZ] = to.position;
    const dx = toX - fromX;
    const dz = toZ - fromZ;
    const length = Math.hypot(dx, dz);

    // Shift sideways
    const offset = laneWidth / 2;
    const offsetX = (-dz / length) * offset;
    const offsetZ = (dx / length) * offset;

    const id = segments.length;
    segments.push({
      id,
      fromNodeId: from.id,
      toNodeId: to.id,
      start: [fromX + offsetX, fromZ + offsetZ],
      end: [toX + offsetX, toZ + offsetZ],
      length,
      speedLimit: SPEED_LIMIT,
      laneIndex: 0,
    });
    outgoingSegmentIds[from.id].push(id);
  }

  // D. visit each physical street once, east first and then south
  // For now -> this just creates a simple grid
  for (const node of intersections) {
    if (node.gridX < blocksX) {
      const east = intersections[node.id + 1]!;
      addDirectedSegment(node, east);
      addDirectedSegment(east, node);
    }

    if (node.gridZ < blocksZ) {
      const south = intersections[node.id + rowWidth]!;
      addDirectedSegment(node, south);
      addDirectedSegment(south, node);
    }
  }

  return { intersections, segments, outgoingSegmentIds };
}
