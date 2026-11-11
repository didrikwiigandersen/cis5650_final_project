import type { RoadGraph } from "./types";

// "Sample" since this is just a simple version; will probably have to be reworked later
export function createSampleVehicles(graph: RoadGraph): Float32Array {
  const count = Math.min(8, graph.segments.length);
  const packed = new Float32Array(count * 8);

  for (let index = 0; index < count; index++) {
    const segment = graph.segments[index]!;
    const [startX, startZ] = segment.start;
    const [endX, endZ] = segment.end;

    const length = 4.5;
    const height = 1.6;
    const width = 1.8;

    packed.set(
      [
        (startX + endX) / 2,
        0.05 + height / 2,
        (startZ + endZ) / 2,
        Math.atan2(endZ - startZ, endX - startX),
        length,
        height,
        width,
        0, // Car
      ],
      index * 8,
    );
  }

  return packed;
}
