<div align="center">

# Kernel City

**A city built, simulated, and illuminated with WebGPU.**

CIS 5650 · GPU Programming and Architecture · University of Pennsylvania · Team 10

**Rithik Rajaram · Rayyan Shaik · Didrik Wiig-Andersen**

![WebGPU](https://img.shields.io/badge/WebGPU-compute_%2B_rendering-005A9C)
![WGSL](https://img.shields.io/badge/WGSL-custom_kernels-F2C14E)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6)
![Vite](https://img.shields.io/badge/Vite-7-646CFF)
![Penn](https://img.shields.io/badge/Made_at-Penn-990000)

[Get started](#get-started) · [Explore the city](#explore-the-city) · [How it works](#how-it-works) · [Results](#results)

![Traffic, illuminated buildings, and street lighting along Central Park in Kernel City](docs/images/central-park-night.png)

*Traffic and city lighting along Central Park at night.*

</div>

## Overview

Kernel City is an interactive 3D traffic simulation that runs in the browser. Generate a city or load streets from OpenStreetMap, follow cars and buses through intersections, and watch a custom WebGPU renderer light the scene from daylight to night.

Our central question is: **can coordinating nearby traffic signals reduce queues and spillback at intersections?** We combine a detailed vehicle simulation with a smaller traffic forecast model that evaluates candidate signal plans on the GPU. The renderer makes the same simulation explorable at street level and across an entire neighborhood.

The default procedural district requests **2,000 vehicles with a 10% bus share**. Predictive signals and geometric conflict zones are enabled by default. Forecasting controls selected local junction groups. Other junctions retain fixed timing.

| System | What we implemented | GPU work |
| --- | --- | --- |
| City generation | Seeded streets, building lots, six architectural styles, and imported NYC networks | Building classification, prefix scans, packed mesh emission, and indirect draw counts |
| Traffic simulation | Cars and buses, legal turns, safe following, signals, and downstream capacity checks | Vehicle indexing, request preparation, intersection arbitration, and movement |
| Predictive signals | Local traffic forecasts and batched candidate-plan evaluation | Live road counts, shared-memory forecasts, score reduction, and winner selection |
| Rendering | Procedural materials, atmosphere, clouds, dynamic lights, shadows, and ReSTIR DI | Light indexing, BVH construction/refitting, reservoir reuse, visibility, and image reconstruction |

## Gallery

<table>
  <tr>
    <td width="50%"><img src="docs/images/kernel-city-day.png" alt="Daytime intersection in a generated district with buildings, streets, and traffic" /><br /><strong>A generated district</strong><br />Seeded streets, varied building forms, atmosphere, and moving traffic.</td>
    <td width="50%"><img src="docs/images/kernel-city-night.png" alt="A nighttime intersection illuminated by windows and streetlights" /><br /><strong>The city after dark</strong><br />Window lights, streetlights, headlights, and shadowed junctions.</td>
  </tr>
</table>

![Overview of the imported street network around Central Park](docs/images/central-park.jpg)

*Central Park and its surrounding streets. Road geometry comes from OpenStreetMap. Buildings, traffic, and signal behavior are simulated.*

## Get started

### Requirements

- **Node.js 22.12+** and npm. Vite also supports Node.js 20.19+ within the 20.x release line.
- A browser with WebGPU available. Chrome is the browser used by the included GPU tooling.
- GPU acceleration enabled. Run through `localhost` or HTTPS so the browser can expose WebGPU.

### Run locally

```bash
git clone https://github.com/didrikwiigandersen/cis5650_final_project.git
cd cis5650_final_project
npm ci
npm run dev
```

Open the local URL printed by Vite, normally **http://localhost:5173/**.

## Explore the city

### Camera controls

| Input | Action |
| --- | --- |
| Click the scene, then move the mouse | Look around |
| **W / A / S / D** | Move forward, left, backward, and right |
| **Q / E** | Move down / up |
| **Esc** | Release the mouse |
| **View** selector | Jump to an intersection, street, or city overview |

The camera remains movable while traffic is paused.

### Simulation and rendering controls

| Control | Behavior |
| --- | --- |
| **City** | Choose an irregular district, regular grid, signal corridor, NYC Upper East Side, or NYC Central Park |
| **Scheduler** | Compare Bitmask, Per-zone, and the Single owner baseline |
| **Predictive signals** | Enabled by default. Uncheck to use fixed signal timing |
| **Vehicles / Buses / Seed** | Set the requested population, bus percentage, and random seed |
| **Reset traffic** | Recreate the seeded population. The admitted count can be lower if vehicles do not fit |
| **Pause / Resume / Step** | Stop traffic, resume it, or advance one simulation tick |
| **Time** | Day, blue hour, or night |
| **Lighting** | ReSTIR, temporal reuse, or basic sampling |
| **Sampling** | 8, 16, or 32 light candidates shared across two reservoirs per lighting pixel |
| **Lighting detail** | Automatic scaling or a manual lighting resolution. Scene geometry stays at native resolution |
| **Smooth lighting** | Toggle lighting denoising |

Changing predictive policy restarts traffic using the current population and seed. City, scheduler, and procedural city-seed changes reload the scene. Population-only resets reuse it.

### Scenes to try

These links target the default local development port:

- [Default district](http://localhost:5173/) — 2,000 requested vehicles, with predictive signals enabled.
- [Grid at night](http://localhost:5173/?topology=grid&blocks=8&vehicles=160&lighting=night&camera=intersection) — inspect vehicles and lighting around a junction.
- [Signal corridor](http://localhost:5173/?topology=corridor&vehicles=30&forecast=1) — a compact network with two controlled intersections.
- [Central Park overview](http://localhost:5173/?topology=nyc-central-park&camera=overview&lighting=day) — the imported NYC network, with 1,200 requested vehicles by default.
- [Grid hotspot](http://localhost:5173/?topology=grid&blocks=8&scenario=hotspot&vehicles=160) — begin with a preloaded queue.

<details>
<summary><strong>All URL parameters</strong></summary>

Use `?` before the first parameter and `&` between additional parameters. The vehicle-count parameter is `vehicles`.

| Parameter | Accepted values / purpose |
| --- | --- |
| `topology` | `district` (default), `grid`, `corridor`, `nyc`, `nyc-central-park` |
| `vehicles` | Nonnegative requested vehicle count. Normal defaults vary by map |
| `buses` | Percentage from `0` to `100`. Default `10` |
| `seed` | Population seed and, for procedural maps, city seed. Normal default `12345` |
| `forecast` | `0` disables prediction. Enabled when omitted or set to `1` |
| `scheduler` | `bitmask` (default), `per-zone`, `legacy` |
| `conflictZones` | `0` forces whole-junction reservations. Otherwise enabled for Bitmask and Per-zone |
| `blocks` | Positive integer procedural map size per axis. Explicit layouts and imported maps override it |
| `layoutVariation` | Procedural street variation from `0` to `1`. Defaults to `0.5` for districts and `0` for grids |
| `lighting` | `day`, `dusk` (default), `night` |
| `camera` | `intersection`, `street`, `overview`. NYC maps default to overview |
| `paused` | `1` starts paused |
| `scenario` | `hotspot` preloads a queue on a non-evaluation grid |
| `evaluation` | `hotspot`, `sparse`, `empty`, `moderate`, `downtown`. Selects a predefined evaluation population |
| `neighborhoods` | On a normal grid, `1` selects one group and other values select two. Evaluation/Central Park forecasting accepts `2` or `8`, plus `16` when available. Automatic district groups ignore this parameter. |
| `profile` | `1` displays scheduler GPU timing when timestamp queries are available |
| `showZones` | Junction ID. Shows its reservation-mask grid while paused, when conflict zones are enabled |

Defaults are context-dependent: a normal district starts at 16 × 16 blocks and 2,000 requested vehicles. The normal grid with prediction starts at 8 × 8 and 160. Use explicit `blocks` and `vehicles` values for reproducible comparisons. Evaluation scenarios supply their own population and disable the Vehicles/Buses inputs.

</details>

## How it works

```mermaid
flowchart TD
    A[Seeded city or OpenStreetMap streets] --> B[TypeScript road graph and building lots]
    B --> C[GPU building generation and static scene data]
    B --> D[GPU vehicle indexing and crossing requests]
    D --> E[Per-junction arbitration]
    E --> F[Vehicle movement at 60 simulation ticks per second]
    F --> D
    F --> G[GPU road counts and local signal forecasts]
    G --> H[Winning signal actions]
    H --> E
    C --> I[Geometry and material buffers]
    F --> I
    I --> J[ReSTIR light sampling and BVH shadow traversal]
    J --> K[Temporal reconstruction, denoising, HDR composite]
    K --> L[Interactive browser view]
```

### 1. A city from a graph

The CPU generates a deterministic network or loads imported streets. Intersections, physical streets, directed lanes, and legal intersection movements have explicit IDs. Streets can be polylines, with lane offsets and arc-length coordinates used by vehicles. One-way streets and dead ends are represented in the graph. At-grade crossings must meet at a shared node.

Building lots respect street and intersection clearances. Compute shaders choose building forms, count the required geometry, run parallel prefix scans, and emit a packed mesh with an indirect draw count. Six forms include glass towers, terraces, brick L-shaped blocks, warehouses, stepped towers, and residential slabs. WGSL materials add facade, room, and window detail.

The imported Upper East Side network contains **13 nodes and 18 streets**. The Central Park network contains **590 nodes and 951 streets**, together with the park outline. Imported street geometry does not imply measured traffic, actual signal schedules, or surveyed building geometry.

### 2. Traffic updated in parallel

The vehicle system advances at **60 fixed simulation ticks per second**. Cars and 12-metre buses have different dimensions, acceleration, braking, and speed limits. Seeded placement admits separated vehicles that fit the lanes, and routes use legal graph transitions.

Each update indexes vehicles into **12-metre longitudinal lane bins**, prepares crossing requests, arbitrates junction access, and advances vehicles. Local indexing avoids scanning the entire population for every vehicle or intersection. Following uses bumper gaps and downstream-route checks. Receiving-lane capacity prevents admission into a blocked exit.

### 3. Intersections shared safely

The default scheduler maps each junction to a shared **4 × 4 conflict grid**. Each movement and vehicle class receives conservative swept-footprint masks, packed into the low 16 bits of a `u32`. A bitwise AND detects conflicting reservations. Masks progressively release zones after the vehicle body clears them.

One GPU invocation arbitrates each junction, while different junctions run in parallel. Compatible movements can receive simultaneous permission. Vehicles following the **same movement** can also form an ordered queue through the junction, subject to the existing following gap and enough downstream space. Different movements that merge into the same exit remain restricted.

![Diagram of waiting, granted, and clearing conflict-zone reservations](docs/images/conflict-zones.jpeg)

*Zones are released as vehicles clear them. Ordered followers using the same movement can also share a reservation path.*

Three schedulers support comparison: **Single owner** reserves the entire junction. **Bitmask** checks packed masks. **Per-zone** checks the 16 zones individually. Setting `conflictZones=0` makes the latter two use whole-junction reservations.

### 4. Forecasting before switching signals

The forecast treats directed roads as cells with vehicle counts and capacities. Green movements transfer vehicles into downstream cells when space is available. The objective accounts for occupancy and spillback risk.

For a neighborhood of up to three controlled junctions, the controller considers switching delays of **0, 2, 4, or 6 seconds** per junction: up to **64 candidate plans**. Each candidate runs a **60-step forecast**, with local cell state held in workgroup memory. A reduction selects a winner for each neighborhood, and the application applies the resulting signal actions. Live decisions are scheduled every **two simulation seconds**.

Neighborhoods are evaluated together in a GPU batch. Generated districts and other eligible networks can form local groups without grid coordinates. Selected groups use predictive control. This is local coordination rather than a citywide traffic optimizer. Signal transitions retain minimum/maximum green times, amber, and all-red clearance.

### 5. Lighting the moving city

The renderer uses deferred geometry buffers and a custom **ReSTIR direct-lighting** implementation. Candidate lights include illuminated windows, streetlights, headlights, and taillights. Temporal and spatial reservoir reuse improve sample reuse across frames and nearby pixels.

Shadow rays traverse software BVHs built on the GPU using Morton encoding, radix sorting, parallel hierarchy construction, and bounding-box reductions. Stackless traversal skips geometry groups that a ray cannot hit. Static city geometry is built once. Moving vehicle geometry is refitted and periodically rebuilt.

The final image combines a procedural atmosphere and volumetric clouds, separate diffuse/specular lighting reconstruction, temporal history rejection, edge-aware filtering, HDR bloom, and tone mapping. Lighting may run below native resolution while materials, geometry edges, windows, and presentation retain native resolution. The ReSTIR implementation uses approximations and biased reuse. It is not a complete unbiased path tracer.

## Results

These development measurements compare specific implementations and traffic scenarios. They are not a benchmark of every configuration: hardware, resolution, population, and scenario affect performance. The measurements precede the latest same-movement-following change.

| Experiment | Reported result | Scope |
| --- | --- | --- |
| Visibility and shading optimization | **156.7 ms → 2.5 ms**, approximately **62× faster** | Named visibility/shading pass, not total frame time |
| Intersection arbitration | **64.1 µs → 55.5 µs** | Hotspot p95 GPU arbitration: per-zone scan versus packed masks. Both admitted the same vehicles in that experiment |
| Batched traffic forecasting | **13.1 ms → 4.0 ms**, approximately **3.3× faster** | Decision latency at 16 neighborhoods: separate evaluation versus one batch |
| Grid hotspot spillback | **58% reduction** | Lane-seconds, using the same starting traffic on a generated 32 × 32 map |
| District hotspot spillback | **42% reduction** | Lane-seconds, using the same starting traffic on a generated 32 × 32 map |

![Chart comparing fixed-time and predictive hotspot spillback on grid and district maps](docs/images/hotspot-spillback.png)

## Repository map

```text
src/
├── main.ts                 Application setup, controls, and frame loop
├── camera.ts               Camera movement and reverse-Z projection
├── city/                   Street graphs, geometry, building lots, NYC adaptation
├── vehicles/               Vehicle state, spatial indexing, reservations, GPU simulation
├── trafficForecast/        Traffic model, signal phases, GPU forecast, live controller
└── graphics/               Building generation, lighting, BVHs, ReSTIR, reconstruction
road_data/                  Imported NYC networks and source exports
docs/images/                Screenshots, diagrams, and result figures
```

## Team and acknowledgments

**Team 10 — University of Pennsylvania, CIS 5650**

| Contributor | Contact |
| --- | --- |
| Rithik Rajaram | [rrithik@engineering.upenn.edu](mailto:rrithik@engineering.upenn.edu) |
| Rayyan Shaik | [rashaik@engineering.upenn.edu](mailto:rashaik@engineering.upenn.edu) |
| Didrik Wiig-Andersen | [didrik@engineering.upenn.edu](mailto:didrik@engineering.upenn.edu) |

Street data is © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), distributed under the [Open Database License](https://opendatacommons.org/licenses/odbl/). [Overpass Turbo](https://overpass-turbo.eu/) was used to query and export the selected roads. Imported network metadata is retained in `road_data/`.

## References

- **Bitterli et al., SIGGRAPH 2020.** [Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting](https://cs.dartmouth.edu/~wjarosz/publications/bitterli20spatiotemporal.html). Foundation for ReSTIR direct-light sampling and reuse.
- **Karras, HPG 2012.** [Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees](https://research.nvidia.com/publication/2012-06_maximizing-parallelism-construction-bvhs-octrees-and-k-d-trees). Foundation for parallel BVH construction.
- **Hao et al., 2026.** [A Comparative Study of Model Predictive Control and Deep Reinforcement Learning for Distributed Traffic Signal Control](https://doi.org/10.3390/app16199713). A reference for cell-based predictive traffic control. Kernel City does not implement the paper's reinforcement-learning method.
