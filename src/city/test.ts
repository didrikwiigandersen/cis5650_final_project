import { generateRoadGraph } from "./generateRoadGraph";

const graph = generateRoadGraph({
  blocksX: 1,
  blocksZ: 1,
  blockSpacing: 40,
  laneWidth: 3.5,
  buildingDensity: 0.75,
  seed: 12345,
});

console.log("Intersections", graph.intersections.length);
console.table(
  graph.segments.map(({ id, fromNodeId, toNodeId, start, end }) => ({
    id,
    fromNodeId,
    toNodeId,
    start: start.join(", "),
    end: end.join(", "),
  })),
);
console.log("Outgoing segments by node", graph.outgoingSegmentIds);

// For future reference
// Expected output:
/**
     Intersections 4
    ┌─────────┬────┬────────────┬──────────┬─────────────┬─────────────┐
    │ (index) │ id │ fromNodeId │ toNodeId │ start       │ end         │
    ├─────────┼────┼────────────┼──────────┼─────────────┼─────────────┤
    │ 0       │ 0  │ 0          │ 1        │ '0, 1.75'   │ '40, 1.75'  │
    │ 1       │ 1  │ 1          │ 0        │ '40, -1.75' │ '0, -1.75'  │
    │ 2       │ 2  │ 0          │ 2        │ '-1.75, 0'  │ '-1.75, 40' │
    │ 3       │ 3  │ 2          │ 0        │ '1.75, 40'  │ '1.75, 0'   │
    │ 4       │ 4  │ 1          │ 3        │ '38.25, 0'  │ '38.25, 40' │
    │ 5       │ 5  │ 3          │ 1        │ '41.75, 40' │ '41.75, 0'  │
    │ 6       │ 6  │ 2          │ 3        │ '0, 41.75'  │ '40, 41.75' │
    │ 7       │ 7  │ 3          │ 2        │ '40, 38.25' │ '0, 38.25'  │
    └─────────┴────┴────────────┴──────────┴─────────────┴─────────────┘
    Outgoing segments by node [ [ 0, 2 ], [ 1, 4 ], [ 3, 6 ], [ 5, 7 ] ]
*/

// === Test boundary IDs ===

import { getBoundaryNodeIds } from "./graphHelpers";

console.log("\nBoundary Test\n=============")
const boundaryIds = getBoundaryNodeIds(graph);
console.log("Boundary intersection IDs", boundaryIds);

// Expected output on default 8x8 grid:
// [0, 1, 2, 3]