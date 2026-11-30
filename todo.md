**Implemented:**

- Base WebGPU renderer
- GPU-generated building meshes with six architectural styles, varied heights, setbacks, balconies, and roof equipment
  - parallel prefix scans pack variable-sized geometry and generate indirect draw counts
  - procedural facade shaders add windows, floor bands, brick, glazing, and industrial details
- Compute-rendered atmospheric sky and volumetric clouds
  - GPU-generated periodic 3D noise, cloud ray marching, and sunlight sampling
  - reduced-resolution sky rendering with temporal accumulation while the camera is stationary
- HDR deferred renderer with day, blue-hour, and night presets and a single final exposure/tone-mapping pass
- GPU-generated window area lights, streetlight fixtures, and vehicle headlights/taillights
- GPU ray-traced sun and local-light shadows from generated building parts, street fixtures, sidewalks, and moving vehicle parts
- ReSTIR direct lighting with initial weighted sampling, temporal reservoir reuse, and spatial reuse
  - basic sampling and temporal-only modes use the same candidate and visibility-ray budgets for comparisons
  - selectable 8/16/32 light candidates shared across two independent reservoirs per lighting pixel
  - adaptive Auto lighting detail, manual lighting resolution, and denoising controls
- GPU radix-sorted BVHs, stackless ray traversal, and a compacted indirect work queue for larger bounds reductions
- GPU moving-light spatial indexing using histograms, prefix scans, and atomic scatter
- Native-resolution materials, windows, geometry edges, and emission with separately reconstructed diffuse/specular lighting
- Reprojected lighting history, depth/normal rejection, median-based outlier rejection, gradual variance clamping, edge-aware atrous filtering, HDR bloom, and final edge antialiasing
- Sidewalks, curbs, lane markings, stop lines, crosswalks, and street/intersection/overview camera presets
- Hardware GPU timestamp measurements for vehicle geometry emission, initial/temporal sampling, shadow shading, and temporal reconstruction
- Reverse-Z floating-point depth for stable rendering across large city distances
- City with grid or irregular district road layouts
  - curved and diagonal streets, T-junctions, and one-way roads
  - renders roads and buildings, with building clearance around roads and intersections
- GPU traffic simulation
  - cars and buses with different dimensions, speed limits, acceleration, and braking
  - seeded population placement and legal turn choices
  - traffic signals and safe following distances
  - selectable single-owner, bitmask, and per-zone intersection schedulers
  - per-vehicle reservations with progressive zone release and simultaneous compatible grants when movement masks are supplied
  - deterministic request priority and receiving-lane checks, including same-step exit claims
  - geometric conflict zones available with `?conflictZones=1`; whole-junction reservations remain the default
  - GPU lane bins and local junction request lists replace global vehicle scans
- GPU predictive signal control with batched traffic forecasts, live vehicle-count gathering, and signal-phase updates
- Signal-corridor layout, downtown queue hotspots, and seeded traffic evaluation scenarios
- City and scheduler selection, vehicle count, bus percentage, population seed, pause/reset, and single-step controls
  - pause state, lighting preset, and camera preset persist when city/seed changes regenerate the scene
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
- Pending: align receiving-lane space checks with mask clearance distances on diagonal movements and complete dense-queue safety validation.

## GPU Rendering

- The CPU provides the existing road graph, road samples, safe building-lot bounds, camera matrices, and lighting uniforms. Building shape/height/style selection, mesh generation, fixture geometry, facade detail, sky, clouds, light records, spatial indexing, visibility, resampling, and reconstruction run on the GPU.
- Building generation runs once per city load: classify part counts, scan each 128-lot workgroup, scan group totals, then emit packed mesh vertices. The GPU writes the indirect draw count without CPU readback.
- Six building forms cover glass towers, terraces, brick L-shaped blocks, warehouses, stepped towers, and residential slabs. Generated parts remain inside the input lot footprints.
- The sky uses a short single-scattering atmosphere approximation with ambient fill. Clouds ray-march a GPU-generated noise volume and sample toward the sun for self-shadowing.
- Sky history uses two floating-point textures. Accumulation resets on camera movement or viewport resizing; it does not perform motion reprojection.
- The geometry pass records albedo/roughness, normals, emission, motion, and reverse-Z depth. Surface shaders keep linear radiance until the final composite; bloom and exposure operate in HDR.
- Geometry stays at native canvas resolution. A nearest-surface gather records full-precision world positions, normals, roughness, and motion for the lower-resolution lighting pass. Bilateral upsampling reconstructs lighting before multiplying native-resolution materials and adding emission, preserving window and road detail.
- Diffuse irradiance and specular radiance have separate histories and filters. Three 3×3 atrous passes surround temporal accumulation: the first rejects isolated high-energy samples using surface-compatible medians, and the remaining two smooth accumulated lighting. History clamping responds gradually to noisy neighborhoods. This reconstruction trades some lighting detail and energy accuracy for visual stability; native facade patterns and emission remain separate.
- Motion buffers store screen-space offsets rather than low-precision absolute coordinates. A shared gather pass matches previous surface samples by position, projected location, depth, and normal before reservoir and image-history reuse. Bilateral reconstruction blends smoothly to ambient when no matching lighting sample is available.
- Ground and road materials use uniform albedo instead of unfiltered high-frequency procedural grain. Procedural windows use derivative-based coverage and blend distant room detail to limit aliasing.
- Building generation also emits exact cuboid records. A GPU pass combines these with fixture and sidewalk parts for a static shadow BVH. Moving cars/buses use the same nine part definitions as their rasterized geometry.
- BVH construction follows Karras (2012): Morton keys, stable four-bit radix sorting, and parallel common-prefix hierarchy construction. Bounds use independent leaf-range reductions; small ranges run per invocation and larger ranges are compacted into an indirect work queue. Escape links support stackless shadow traversal.
- Moving geometry bounds update when the simulation advances or the population resets. The moving hierarchy is rebuilt on a 16-rendered-frame cadence or when population changes, and refitted between rebuilds. Static city geometry is built once. Leaf nodes cache box rotations, and axis-aligned boxes use their exact world-space bounds directly during ray traversal.
- Static lights use a radix-sorted cell index. Moving headlights/taillights use a per-cell histogram, two-level prefix scan, and atomic scatter. A 50/50 global/local proposal gives distant lights nonzero sampling probability, including correct probabilities for empty local-cell draws.
- ReSTIR DI adapts Bitterli et al. (2020) with capped temporal history and biased spatial reuse. It is an approximate direct-lighting estimator, not a complete unbiased path tracer. Window emission masks are shared between visible facades and area-light sampling.
- Two independent reservoirs per lighting pixel each receive half the selected candidate budget. Their visibility-tested lighting estimates are averaged; the sampling target includes white diffuse response and roughness-dependent specular response independently of facade albedo. Temporal history retains reservoirs from before spatial reuse to limit repeated neighbor-feedback correlations.
- Vehicle motion and previous camera matrices support reprojection. Lighting history resets on population, preset, sampling-mode, camera-preset, and resolution changes; disoccluded surfaces reject old depth/normal history.
- Per-kernel timestamps are true GPU milliseconds when timestamp queries are available. They cover the named kernels, not total frame time or every BVH/index/filter dispatch. Hover over the shading timing for the breakdown.
- Lighting detail scales the lighting passes independently of native-resolution geometry and presentation, and is clamped by device texture/storage limits. Auto adjusts lighting dimensions using measured shadow-shading time when timestamp queries are available. Software BVH traversal does not require NVIDIA RTX hardware, but large populations and high resolutions can substantially reduce frame rate.
- The default city is 16×16 blocks with 2,000 requested vehicles. Larger sizes remain available through `?blocks=32` or `?blocks=64`; these stress configurations triggered GPU-device resets during sustained local Mac/Chrome checks and still need investigation.
- Research foundations: [ReSTIR DI, SIGGRAPH 2020](https://doi.org/10.1145/3386569.3392481) and [Karras, HPG 2012](https://research.nvidia.com/sites/default/files/pubs/2012-06_Maximizing-Parallelism-in/karras2012hpg_paper.pdf).
- Generated geometry has a checked worst-case buffer capacity; the prefix scan packs the actual mesh and avoids drawing unused space. Very large cities may exceed the device storage-buffer limit.
