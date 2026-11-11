import type { RoadSegment } from "./types";

// Each segment gets 8 continuous float32 values.
// ID determines position in array
// Returns flat array of Float32Array
export function packRoadSegments(
  segments: readonly RoadSegment[],
  laneWidth: number,
): Float32Array {
  const packed = new Float32Array(segments.length * 8);

  for (const segment of segments) {
    const offset = segment.id * 8;

    packed.set(
      [
        segment.start[0],
        segment.start[1],
        segment.end[0],
        segment.end[1],
        segment.length,
        segment.speedLimit,
        laneWidth,
        0, // Reserved to make 8 values not 7
      ],
      offset,
    );
  }

  return packed;
}
