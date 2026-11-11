// World coordinates (in meters)
// +X is EAST and +Z is SOUTH.
export type Vec2 = readonly [x: number, z: number];
export type Vec3 = readonly [number, number, number];

// Input to city generation (intial configuration)
export interface CityConfig {
  blocksX: number;
  blocksZ: number;
  blockSpacing: number; // Distance between intersection centers
  laneWidth: number;
  buildingDensity: number;
  seed: number;
}

// Connecting junction for roads
export interface Intersection {
  id: number;
  gridX: number;
  gridZ: number;
  position: Vec2;
}

// For now: a single lane (one direction) between intersectinos
export interface RoadSegment {
  id: number;
  fromNodeId: number;
  toNodeId: number;
  start: Vec2;
  end: Vec2;
  length: number;
  speedLimit: number; // Meters per second
  laneIndex: number;
}

// Graph of our vertices (intersections) and edges (road segments)
export interface RoadGraph {
  intersections: Intersection[];
  segments: RoadSegment[];
  outgoingSegmentIds: number[][];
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