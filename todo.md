**Implemented:**

- Base WebGPU renderer
- Basic city with road layout
  - renders buildings
- positional data /struct for cars and buses (bus is just different size)

## City Generation

```typescript
import { generateCity } from "./city/generateCity";

const city = generateCity({
  blocksX: 8,
  blocksZ: 8,
  blockSpacing: 40,
  laneWidth: 3.5,
  buildingDensity: 0.75,
  seed: 12345,
});
```

With all shared types in `src/city/types.ts`

## Graph (City) Construct
- World distances are meters. X/Z is the ground plane, Y is up, +X is east, and +Z is south.
- blockSpacing measures intersection-center spacing.
- Intersections and directed segments have contiguous IDs matching their array indices.
- outgoingSegmentIds[nodeId] contains outgoing directed segment IDs.
- Segment start and end are lane-centerline positions.
- Routes use ordered directed segment IDs.
- Graph IDs are deterministic for any given grid configuration with the seed controlling building generation.