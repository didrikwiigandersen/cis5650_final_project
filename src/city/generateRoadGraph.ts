import { buildRoadGraph } from "./buildRoadGraph";
import { random } from "../utils/random";
import type { CityConfig, NetworkInput, StreetInput, Vec2 } from "./types";

interface Region {
  west: number;
  east: number;
  north: number;
  south: number;
}

interface ActivityCenter {
  x: number;
  z: number;
  coreRadius: number;
  falloff: number;
  strength: number;
}

export function activityCenters(
  blocksX: number,
  blocksZ: number,
  rng: () => number,
): ActivityCenter[] {
  const shortSide = Math.min(blocksX, blocksZ);
  const downtown = {
    x: blocksX * (0.35 + 0.3 * rng()),
    z: blocksZ * (0.35 + 0.3 * rng()),
    coreRadius: shortSide * 0.07,
    falloff: shortSide * 0.42,
    strength: 1,
  };
  const centers = [downtown];

  if (shortSide >= 16 && rng() < 0.6) {
    const angle = rng() * 2 * Math.PI;
    const distance = shortSide * (0.2 + 0.08 * rng());
    centers.push({
      x: downtown.x + distance * Math.cos(angle),
      z: downtown.z + distance * Math.sin(angle),
      coreRadius: shortSide * 0.04,
      falloff: shortSide * 0.24,
      strength: 0.8,
    });
  }

  return centers;
}

function centerInfluence(region: Region, center: ActivityCenter): number {
  // Use the nearest point so a large block cannot span the downtown core.
  const dx = Math.max(region.west - center.x, center.x - region.east, 0);
  const dz = Math.max(region.north - center.z, center.z - region.south, 0);
  const distance = Math.max(0, Math.hypot(dx, dz) - center.coreRadius);
  return center.strength * Math.max(0, 1 - distance / center.falloff);
}

function planBlocks(
  region: Region,
  maxBlockSize: (region: Region) => number,
  rng: () => number,
  blocks: Region[],
) {
  const width = region.east - region.west;
  const depth = region.south - region.north;
  const size = maxBlockSize(region);
  const canSplitX = width > size;
  const canSplitZ = depth > size;
  if (!canSplitX && !canSplitZ) {
    blocks.push(region);
    return;
  }

  const splitX = canSplitX && (!canSplitZ || rng() < width / (width + depth));
  const span = splitX ? width : depth;
  const margin = Math.max(1, Math.floor(span / 3));
  const offset = margin + Math.floor(rng() * (span - 2 * margin + 1));
  if (splitX) {
    const x = region.west + offset;
    planBlocks({ ...region, east: x }, maxBlockSize, rng, blocks);
    planBlocks({ ...region, west: x }, maxBlockSize, rng, blocks);
  } else {
    const z = region.north + offset;
    planBlocks({ ...region, south: z }, maxBlockSize, rng, blocks);
    planBlocks({ ...region, north: z }, maxBlockSize, rng, blocks);
  }
}

const EAST = 1;
const WEST = 2;
const SOUTH = 4;
const NORTH = 8;

/**
 * Building steps:
 * 1. Place "Activity Centers" -> seed places a downtown near the middle of map. (on larger maps can also add a secondary center)
 * 2. Divide map into blocks -> recursively split rectangles along an axis. Rects near activity centers have smaller max block size
 * so it gets split more often. layoutVariation=0 idealy should give a regular grid and 1 lets blocks grow farther out
 * 3. Turn block bounds into streets -> shared boundaries become the roads, and seed can add diagonal shortcuts across some blocks.
 * 4. Build graph with junctions and streets, generating valid lanes/paths.
 * 
 * @param config 
 * @returns 
 */

export function generateRoadGraph(config: CityConfig) {
  const { blocksX, blocksZ, blockSpacing, laneWidth } = config;
  if (!Number.isSafeInteger(config.seed))
    throw new RangeError("City seed must be a finite integer.");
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
    blockSpacing <= 4 * laneWidth + 8
  ) {
    throw new RangeError(
      "Block spacing must leave room for intersection approaches.",
    );
  }
  if (
    config.topology &&
    config.topology !== "grid" &&
    config.topology !== "district"
  ) {
    throw new RangeError("Unknown topology.");
  }
  const variation = config.layoutVariation ?? (config.topology === "district" ? 0.5 : 0);
  if (!Number.isFinite(variation) || variation < 0 || variation > 1) {
    throw new RangeError("Layout variation must be between 0 and 1.");
  }

  const rng = random(config.seed);
  const hasDowntown = variation > 0 && blocksX >= 2 && blocksZ >= 2;
  const row = blocksX + 1;

  // bitmask 
  const edges = new Uint8Array(row * (blocksZ + 1));

  function horizontal(x0: number, x1: number, z: number) {
    for (let x = x0; x < x1; x++) {
      const at = z * row + x;
      edges[at] |= EAST;
      edges[at + 1] |= WEST;
    }
  }

  function vertical(z0: number, z1: number, x: number) {
    for (let z = z0; z < z1; z++) {
      const at = z * row + x;
      edges[at] |= SOUTH;
      edges[at + row] |= NORTH;
    }
  }

  const diagonals: [number, number][] = [];
  const diagonalEndpoints = new Set<number>();
  if (!hasDowntown) {
    for (let z = 0; z <= blocksZ; z++) {
      horizontal(0, blocksX, z);
    }
    for (let x = 0; x <= blocksX; x++) {
      vertical(0, blocksZ, x);
    }
  } else {
    const centers = activityCenters(blocksX, blocksZ, rng);
    const outerBlockSize = 6 + Math.floor(rng() * 3);
    function maxBlockSize(region: Region) {
      const influence = Math.max(
        ...centers.map((center) => centerInfluence(region, center)),
      );
      const localVariation = 0.85 + 0.3 * rng();
      return (
        1 +
        Math.round(
          variation * (outerBlockSize - 1) * (1 - influence) * localVariation,
        )
      );
    }

    const blocks: Region[] = [];
    const city = { west: 0, east: blocksX, north: 0, south: blocksZ };
    planBlocks(city, maxBlockSize, rng, blocks);
    for (const block of blocks) {
      horizontal(block.west, block.east, block.north);
      horizontal(block.west, block.east, block.south);
      vertical(block.north, block.south, block.west);
      vertical(block.north, block.south, block.east);
    }

    // Sample individual block => The diagonals have disjoint open interiors
    const candidates = blocks.filter((block) => {
      const w = block.east - block.west;
      const d = block.south - block.north;
      return Math.min(w, d) >= 2 && Math.max(w, d) <= 2 * Math.min(w, d);
    });
    const limit = Math.min(12, Math.ceil(candidates.length / 6));
    const count = Math.floor(rng() * (limit + 1));
    for (let i = 0; i < count; i++) {
      const index = Math.floor(rng() * candidates.length);
      const block = candidates[index];
      candidates[index] = candidates[candidates.length - 1];
      candidates.pop();

      const flipped = rng() < 0.5;
      const from = (flipped ? block.south : block.north) * row + block.west;
      const to = (flipped ? block.north : block.south) * row + block.east;
      diagonals.push([from, to]);
      diagonalEndpoints.add(from);
      diagonalEndpoints.add(to);
    }
  }

  // Collapse straight runs
  // keep corners, crossings, T-junctions, and diagonal endpoints
  const nodeIds = new Int32Array(edges.length).fill(-1);
  const nodes: NetworkInput["nodes"][number][] = [];
  for (let at = 0; at < edges.length; at++) {

    const mask = edges[at];
    const straight = mask === (EAST | WEST) || mask === (NORTH | SOUTH);
    if (!mask || (straight && !diagonalEndpoints.has(at))) {
      continue;
    }
    const x = at % row;
    const z = Math.floor(at / row);

    nodeIds[at] = nodes.length;
    nodes.push({
      position: [x * blockSpacing, z * blockSpacing],
      gridX: x,
      gridZ: z,
      boundary: x === 0 || x === blocksX || z === 0 || z === blocksZ,
    });
  }

  const streets: StreetInput[] = [];
  function connectRun(from: number, stride: number) {
    let to = from + stride;
    while (nodeIds[to] === -1) {
      to += stride;
    }
    streets.push({ fromNodeId: nodeIds[from], toNodeId: nodeIds[to] });
  }

  for (let at = 0; at < nodeIds.length; at++) {
    if (nodeIds[at] < 0) continue;
    if (edges[at] & EAST) connectRun(at, 1);
    if (edges[at] & SOUTH) connectRun(at, row);
  }
  for (const [from, to] of diagonals) {
    const fromNodeId = nodeIds[from];
    const toNodeId = nodeIds[to];
    const a = nodes[fromNodeId].position;
    const b = nodes[toNodeId].position;
    const dx = b[0] - a[0];
    const dz = b[1] - a[1];
    const length = Math.hypot(dx, dz);
    const amplitude = 0.12 * Math.min(Math.abs(dx), Math.abs(dz));
    const centerline = Array.from({ length: 9 }, (_, i): Vec2 => {
      if (i === 0) return a;
      if (i === 8) return b;
      const t = i / 8;
      const bend = Math.sin(t * Math.PI) * amplitude;
      return [
        a[0] + t * dx - (dz / length) * bend,
        a[1] + t * dz + (dx / length) * bend,
      ];
    });
    streets.push({ fromNodeId, toNodeId, centerline });
  }

  return buildRoadGraph({ nodes, streets, laneWidth });
}
