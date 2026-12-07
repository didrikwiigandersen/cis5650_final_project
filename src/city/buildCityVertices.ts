import { offsetPath, samplePath } from "./geometry";
import type { CityConfig, ParkGround, RoadGraph, Vec2 } from "./types";

// Road ribbons follow physical street polylines, including diagonal/curved streets.
export function buildCityVertices(
  graph: RoadGraph, config: CityConfig, attributes: number[] = [], park?: ParkGround,
): Float32Array<ArrayBuffer> {
  const positions: number[] = [];
  function triangle(a: Vec2, b: Vec2, c: Vec2, y: number, uv: readonly (readonly number[])[] = []) {
    positions.push(a[0], y, a[1], b[0], y, b[1], c[0], y, c[1]);
    for (let i = 0; i < 3; i++) attributes.push(...(uv[i] ?? [0, 0, 0, 0]));
  }
  const xs = graph.intersections.map(n => n.position[0]);
  const zs = graph.intersections.map(n => n.position[1]);
  const margin = config.blockSpacing;
  const a: Vec2 = [Math.min(...xs) - margin, Math.min(...zs) - margin];
  const b: Vec2 = [Math.max(...xs) + margin, Math.max(...zs) + margin];
  triangle(a, [a[0], b[1]], b, 0);
  triangle(a, b, [b[0], a[1]], 0);

  // handle nyc central park
  if (park) {
    const parkVertexAttributes = [0, 0, 0, -1];
    const attributes = [parkVertexAttributes, parkVertexAttributes, parkVertexAttributes];
    for (let i = 0; i < park.triangles.length; i += 3) {
      const [a, b, c] = park.triangles.slice(i, i + 3);
      triangle(park.outline[a], park.outline[b], park.outline[c], 0.02, attributes);
    }
  }
  for (const street of graph.streets) {
    const halfWidth = street.laneWidth * (street.oneWay ? 0.5 : 1);
    const left = offsetPath(street.centerline, halfWidth);
    const right = offsetPath(street.centerline, -halfWidth);
    let along = 0;
    const length = street.centerline.slice(1).reduce((sum, p, i) => sum + Math.hypot(p[0] - street.centerline[i][0], p[1] - street.centerline[i][1]), 0);
    for (let i = 1; i < left.length; i++) {
      const next = along + Math.hypot(street.centerline[i][0] - street.centerline[i - 1][0], street.centerline[i][1] - street.centerline[i - 1][1]);
      const la = [along, halfWidth, halfWidth, length], ra = [along, -halfWidth, halfWidth, length];
      const lb = [next, halfWidth, halfWidth, length], rb = [next, -halfWidth, halfWidth, length];
      triangle(left[i - 1], right[i - 1], left[i], 0.05, [la, ra, lb]);
      triangle(left[i], right[i - 1], right[i], 0.05, [lb, ra, rb]);
      along = next;
    }
  }
  // Junction aprons cover all explicit turning paths, independent of node degree.
  for (const node of graph.intersections) {
    for (let i = 0; i < 32; i++) {
      const point = (angle: number): Vec2 => [node.position[0] + Math.cos(angle) * graph.junctionRadius, node.position[1] + Math.sin(angle) * graph.junctionRadius];
      triangle(node.position, point(i * Math.PI / 16), point((i + 1) * Math.PI / 16), 0.05);
    }
  }
  for (const lane of graph.segments) {
    const { position: p, direction: d } = samplePath(lane.path, lane.length / 2);
    const side: Vec2 = [-d[1] * config.laneWidth * 0.2, d[0] * config.laneWidth * 0.2];
    triangle([p[0] + d[0] * 1.5, p[1] + d[1] * 1.5],
      [p[0] - d[0] * 1.5 + side[0], p[1] - d[1] * 1.5 + side[1]],
      [p[0] - d[0] * 1.5 - side[0], p[1] - d[1] * 1.5 - side[1]], 0.1);
  }
  return new Float32Array(positions);
}
