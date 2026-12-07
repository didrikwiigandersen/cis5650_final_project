import {
  pathLength,
  pointInPolygon,
  samplePath,
  segmentsIntersect,
} from "./geometry";
import type { BuildingInstance, CityConfig, RoadGraph, Vec2 } from "./types";
import { random } from "../utils/random";

/** Walk the road network in both directions to find enclosed blocks. */
function enclosedBlocks(graph: RoadGraph) {
  const paths: (readonly Vec2[])[] = [];
  const exits: number[][] = graph.intersections.map(() => []);
  for (const { fromNodeId, toNodeId, centerline } of graph.streets) {
    exits[fromNodeId].push(paths.length);
    exits[toNodeId].push(paths.length + 1);
    paths.push(centerline, [...centerline].reverse());
  }
  const angle = paths.map(([a, b]) => Math.atan2(b[1] - a[1], b[0] - a[0]));
  const next: number[] = [];
  for (const sides of exits) {
    sides.sort((a, b) => angle[a] - angle[b]);
    // Take the edge clockwise from the incoming edge's reverse. This keeps
    // the enclosed block on the left of the walk.
    sides.forEach((side, i) => {
      next[side ^ 1] = sides[(i + sides.length - 1) % sides.length];
    });
  }
  const visited = new Set<number>();
  const blocks: { edges: (readonly Vec2[])[]; outline: Vec2[] }[] = [];
  for (let start = 0; start < paths.length; start++) {
    if (visited.has(start)) continue;
    const edges: (readonly Vec2[])[] = [];
    for (let side = start; !visited.has(side); side = next[side]) {
      visited.add(side);
      edges.push(paths[side]);
    }
    const outline = edges.flatMap((edge) => edge.slice(0, -1));
    const signedDoubleArea = outline.reduce((sum, [x, z], i) => {
      const [nextX, nextZ] = outline[(i + 1) % outline.length];
      return sum + x * nextZ - z * nextX;
    }, 0);
    // The exterior walk has the opposite winding. Spurs contribute no area.
    if (signedDoubleArea > 1e-6) blocks.push({ edges, outline });
  }
  return blocks;
}

interface Lot {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

/** Test the full footprint and its setback against the polygon's perimeter. */
function touchesOutline(
  lot: Lot,
  outline: readonly Vec2[],
  margin: number,
): boolean {
  const minX = lot.minX - margin,
    maxX = lot.maxX + margin;
  const minZ = lot.minZ - margin,
    maxZ = lot.maxZ + margin;
  const a: Vec2 = [minX, minZ],
    b: Vec2 = [maxX, minZ];
  const c: Vec2 = [maxX, maxZ],
    d: Vec2 = [minX, maxZ];
  return outline.some((from, i) => {
    const to = outline[(i + 1) % outline.length];
    if (
      Math.max(from[0], to[0]) < minX ||
      Math.min(from[0], to[0]) > maxX ||
      Math.max(from[1], to[1]) < minZ ||
      Math.min(from[1], to[1]) > maxZ
    )
      return false;
    if (
      from[0] >= minX &&
      from[0] <= maxX &&
      from[1] >= minZ &&
      from[1] <= maxZ
    )
      return true;
    return (
      segmentsIntersect(from, to, a, b) ||
      segmentsIntersect(from, to, b, c) ||
      segmentsIntersect(from, to, c, d) ||
      segmentsIntersect(from, to, d, a)
    );
  });
}

function lotsOverlap(a: Lot, b: Lot): boolean {
  const gap = 2;
  return (
    a.minX < b.maxX + gap &&
    a.maxX + gap > b.minX &&
    a.minZ < b.maxZ + gap &&
    a.maxZ + gap > b.minZ
  );
}

/** Seed procedural lots along the street-facing edges of the imported blocks. */
export function generateImportedBuildings(
  config: CityConfig,
  graph: RoadGraph,
  park?: readonly Vec2[],
): BuildingInstance[] {
  const rng = random(config.seed);
  const buildings: BuildingInstance[] = [];
  const streetMargin = config.laneWidth + 3;
  for (const { edges, outline } of enclosedBlocks(graph)) {
    const lots: Lot[] = [];
    for (const edge of edges) {
      const length = pathLength(edge);
      const slots = Math.max(1, Math.floor(length / 30));
      for (let slot = 0; slot < slots; slot++) {
        if (rng() >= config.buildingDensity) continue;
        const {
          position,
          direction: [dx, dz],
        } = samplePath(edge, (length * (slot + 0.5)) / slots);
        const frontage = 14 + rng() * 9;
        const depth = 18 + rng() * 10;
        const streetRunsAcrossX = Math.abs(dx) >= Math.abs(dz);
        const halfX = (streetRunsAcrossX ? frontage : depth) / 2;
        const halfZ = (streetRunsAcrossX ? depth : frontage) / 2;
        const setback =
          Math.abs(dz) * (halfX + streetMargin) +
          Math.abs(dx) * (halfZ + streetMargin) +
          1;
        const x = position[0] - dz * setback;
        const z = position[1] + dx * setback;
        const center: Vec2 = [x, z];
        const lot = {
          minX: x - halfX,
          maxX: x + halfX,
          minZ: z - halfZ,
          maxZ: z + halfZ,
        };
        if (
          !pointInPolygon(center, outline) ||
          touchesOutline(lot, outline, streetMargin) ||
          lots.some((other) => lotsOverlap(lot, other))
        )
          continue;
        if (
          park &&
          (pointInPolygon(center, park) || touchesOutline(lot, park, 2))
        )
          continue;
        if (
          edges.some(
            ([[jx, jz]]) =>
              Math.hypot(
                Math.max(lot.minX - jx, jx - lot.maxX, 0),
                Math.max(lot.minZ - jz, jz - lot.maxZ, 0),
              ) <
              graph.junctionRadius + 2,
          )
        )
          continue;

        const height = 8 + rng() * 52;
        lots.push(lot);
        buildings.push({
          id: buildings.length,
          blockX: Math.floor(x / config.blockSpacing),
          blockZ: Math.floor(z / config.blockSpacing),
          center: [x, height / 2, z],
          size: [2 * halfX, height, 2 * halfZ],
          styleId: Math.floor(rng() * 4),
        });
      }
    }
  }
  return buildings;
}
