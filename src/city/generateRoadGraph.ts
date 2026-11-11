import { buildRoadGraph } from "./buildRoadGraph";
import { random } from "../utils/random";
import type { CityConfig, NetworkInput, StreetInput, Vec2 } from "./types";

export function generateRoadGraph(config: CityConfig) {
  const { blocksX, blocksZ, blockSpacing, laneWidth } = config;
  if (!Number.isSafeInteger(config.seed)) throw new RangeError("City seed must be a finite integer.");
  if (!Number.isSafeInteger(blocksX) || blocksX < 1 || !Number.isSafeInteger(blocksZ) || blocksZ < 1) throw new RangeError("Block counts must be positive integers.");
  if (!Number.isFinite(blockSpacing) || !Number.isFinite(laneWidth) || laneWidth <= 0 || blockSpacing <= 4 * laneWidth + 8) throw new RangeError("Block spacing must leave room for intersection approaches.");
  if (config.topology && config.topology !== "grid" && config.topology !== "district") throw new RangeError("Unknown topology.");
  const irregular = config.topology === "district";
  const rng = random(config.seed);
  const row = blocksX + 1;
  const nodes: NetworkInput["nodes"][number][] = [];
  for (let z = 0; z <= blocksZ; z++) {
    for (let x = 0; x <= blocksX; x++) {
      const boundary = x === 0 || z === 0 || x === blocksX || z === blocksZ;
      const jitter = irregular && !boundary ? blockSpacing * 0.12 : 0;
      nodes.push({ position: [x * blockSpacing + (rng() - 0.5) * jitter, z * blockSpacing + (rng() - 0.5) * jitter], gridX: x, gridZ: z, boundary });
    }
  }
  const streets: StreetInput[] = [];
  function connect(fromNodeId: number, toNodeId: number, curved = false) {
    const a = nodes[fromNodeId].position, b = nodes[toNodeId].position;
    let centerline: Vec2[] | undefined;
    if (curved) {
      const dx = b[0] - a[0], dz = b[1] - a[1];
      centerline = Array.from({ length: 9 }, (_, i): Vec2 => {
        const t = i / 8, bend = Math.sin(t * Math.PI) * 0.08;
        return [a[0] + t * dx - dz * bend, a[1] + t * dz + dx * bend];
      });
    }
    streets.push({ fromNodeId, toNodeId, centerline });
  }
  for (let z = 0; z <= blocksZ; z++) {
    for (let x = 0; x <= blocksX; x++) {
      const id = z * row + x;
      // Keep every vertical and the top row: the district remains connected.
      if (x < blocksX && !(irregular && z > 0 && z < blocksZ && x % 4 === 1 && z % 4 === 2)) connect(id, id + 1, irregular && (x + z) % 5 === 1);
      if (z < blocksZ) connect(id, id + row, irregular && (x + z) % 5 === 3);
      if (irregular && x < blocksX && z < blocksZ && x % 4 === 1 && z % 4 === 1) connect(id, id + row + 1);
    }
  }
  return buildRoadGraph({ nodes, streets, laneWidth });
}
