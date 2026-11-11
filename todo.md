**Implemented:**

- Base WebGPU renderer
- City with grid or irregular district road layouts
  - curved and diagonal streets, T-junctions, and one-way roads
  - renders roads and buildings, with building clearance around roads and intersections
- GPU traffic simulation integrated with the merged vehicle system
  - cars and buses with different dimensions, speed limits, acceleration, and braking
  - seeded population placement and legal turn choices
  - traffic signals, safe following distances, and exclusive junction ownership until rear clearance
  - GPU lane bins and local junction request lists replace global vehicle scans
- City selection, vehicle count, bus percentage, population seed, pause/reset, and single-step controls
- FPS counter that updates while traffic is running or paused
- Camera view and movement speed scale with city size
- Automated city/vehicle tests and hardware WebGPU checks, including 2,000 vehicles on both layouts

## City Generation

```typescript
import { generateCity } from "./city/generateCity";

const city = generateCity({
  blocksX: 16,
  blocksZ: 16,
  blockSpacing: 65,
  laneWidth: 3.5,
  buildingDensity: 0.75,
  seed: 12345,
  topology: "district", // "grid" also supported
});
```

With all shared city types in `src/city/types.ts`. Custom networks can also be built from explicit nodes and polyline streets using `buildRoadGraph` in `src/city/buildRoadGraph.ts`.

## Graph (City) Construct

- World distances are meters. X/Z is the ground plane, Y is up, +X is east, and +Z is south.
- blockSpacing measures intersection-center spacing.
- Intersections, physical streets, directed lane segments, and intersection movements have contiguous IDs matching their array indices.
- outgoingSegmentIds[nodeId] contains outgoing directed segment IDs.
- Streets have polyline centerlines; directed lane segments have offset paths measured by distance along the path.
- Segment start and end are lane-centerline positions trimmed back from the junction center.
- Explicit intersection movements connect incoming and outgoing lanes; U-turns are generated only when no other exit exists.
- Vehicle routes follow directed segments through legal intersection movements. One-way sinks stop and queue vehicles rather than despawning them.
- Boundary nodes are marked explicitly, so grid coordinates are optional for custom networks.
- At-grade street crossings must share an explicit intersection node; overlapping or unmodelled crossings are rejected.
- The vehicle road adapter derives full-road coordinates from physical streets for stop lines, turn connectors, and rear clearance without modifying the city graph.
- Graph generation is deterministic for a given configuration; the seed controls irregular geometry and building generation. Vehicle placement and turn choices use a separate population seed.
