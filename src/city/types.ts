// World coordinates (in meters)
// +X is EAST and +Z is SOUTH.
export type Vec2 = readonly [x: number, z: number];
export type Vec3 = readonly [number, number, number];

export interface ParkGround {
  readonly outline: readonly Vec2[];
  readonly triangles: readonly number[];
}

// Input to city generation.
export interface CityConfig {
  blocksX: number;
  blocksZ: number;
  blockSpacing: number; // Distance between intersection centers
  laneWidth: number;
  buildingDensity: number;
  seed: number;
  topology?: "grid" | "district";
  layoutVariation?: number // 0 = regular grid, 1 = maximum district variation
}

// Connecting junction for roads
export interface Intersection {
  id: number;
  gridX?: number;
  gridZ?: number;
  position: Vec2;
  boundary: boolean;
}

export interface Street {
  id: number;
  fromNodeId: number;
  toNodeId: number;
  centerline: readonly Vec2[];
  laneWidth: number;
  oneWay: boolean;
}

export interface StreetInput {
  fromNodeId: number;
  toNodeId: number;
  centerline?: readonly Vec2[];
  speedLimit?: number;
  oneWay?: boolean;
}

export interface NetworkInput {
  nodes: readonly { position: Vec2; boundary?: boolean; gridX?: number; gridZ?: number }[];
  streets: readonly StreetInput[];
  laneWidth: number;
}

// One directed lane between intersection approaches; geometry is arc-length based.
export interface RoadSegment {
  id: number;
  fromNodeId: number;
  toNodeId: number;
  start: Vec2;
  end: Vec2;
  length: number;
  speedLimit: number; // Meters per second
  laneIndex: number;
  streetId: number;
  path: readonly Vec2[];
}

// Legal lane-to-lane paths. U-turns are only generated at dead ends.
export interface IntersectionMovement {
  id: number;
  nodeId: number;
  fromSegmentId: number;
  toSegmentId: number;
  path: readonly Vec2[];
  length: number;
}

// Graph of our vertices (intersections) and edges (road segments)
export interface RoadGraph {
  intersections: Intersection[];
  segments: RoadSegment[];
  outgoingSegmentIds: number[][];
  streets: Street[];
  movements: IntersectionMovement[];
  outgoingMovementIds: number[][];
  junctionRadius: number;
}

// Single building data
export interface BuildingInstance {
  id: number;
  blockX: number;
  blockZ: number;
  center: Vec3;
  size: Vec3; // Width, height, depth.
  styleId: number;
}

export interface CityData {
  config: CityConfig;
  roadGraph: RoadGraph;
  buildings: BuildingInstance[];
}
