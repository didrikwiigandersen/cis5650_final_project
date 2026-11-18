**Implemented:**

- Base WebGPU renderer
- City with grid or irregular district road layouts
  - curved and diagonal streets, T-junctions, and one-way roads
  - renders roads and buildings, with building clearance around roads and intersections
- GPU traffic simulation integrated with the merged vehicle system
  - cars and buses with different dimensions, speed limits, acceleration, and braking
  - seeded population placement and legal turn choices
  - traffic signals and safe following distances
  - selectable single-owner, bitmask, and per-zone intersection schedulers
  - per-vehicle reservations with progressive zone release and simultaneous compatible grants when movement masks are supplied
  - deterministic request priority and receiving-lane checks, including same-step exit claims
  - conservative whole-junction reservations until geometric movement masks are integrated
  - GPU lane bins and local junction request lists replace global vehicle scans
- City and scheduler selection, vehicle count, bus percentage, population seed, pause/reset, and single-step controls
- FPS counter that updates while traffic is running or paused
- Optional GPU timestamp profiling of the scheduling pass in milliseconds (`?profile=1`)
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

## Intersection Scheduling

- `src/vehicles/reservations.ts` defines and validates the shared mask-table and grid contract.
- Vehicle connector ID and vehicle class (`0` car, `1` bus) select `tables[connectorId * 2 + vehicleClass]`.
- Metadata stores the mask offset, sample count, sample spacing, and clearance progress; GPU records are 32 bytes.
- Progress measures vehicle-center distance in metres from connector entry, then continues along the outgoing road until full clearance. Lookup rounds down to the earlier sample; initial spacing is 0.25 m.
- Remaining masks use the low 16 bits of a u32, only lose bits, and end at zero. Geometric coverage between samples must be conservative.
- Shared 4×4 grids use `bit = row * 4 + column`, with columns along world +x and rows along +z. Grid bounds are retained for visualization through `system.conflictGrids`.
- `reservationFootprint` expands existing vehicle dimensions by 0.25 m on every side; supplied mask data declares the same margin.
- The original reserved connector is retained after a vehicle selects its next turn, so exit-side clearance uses the correct movement.
- Intersections execute in parallel; requests within each intersection are resolved sequentially by one GPU invocation.
- `debugReadback` includes individual reservations and per-junction request, grant, and rejection counts.
- Pending: integrate geometrically validated swept-footprint masks and grid bounds from the geometry work. The normal city currently uses the whole-junction fallback.
