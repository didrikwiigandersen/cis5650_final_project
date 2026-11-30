import type { ControlledSignalState } from "../trafficForecast/signalControl";
import type { SignalAction } from "../trafficForecast/phase";
import type { LiveForecastDecision } from "../trafficForecast/live";
import type { ConflictZoneGrid, JunctionReservationStats, VehicleReservation } from "./reservations";

export type Vec2 = readonly [x: number, z: number];

export type VehicleTypeId = 0 | 1;

/** 0 follows a directed road segment; 1 follows a cubic junction connector. */
export type VehiclePhase = 0 | 1;

export interface VehicleProfile {
  readonly typeId: VehicleTypeId;
  readonly name: "car" | "bus";
  /** Render/GPU dimension order is always length, height, width, type. */
  readonly length: number;
  readonly height: number;
  readonly width: number;
  /** Metres/second. Infinity means that the road speed limit is the cap. */
  readonly maxSpeed: number;
  /** Maximum ordinary acceleration, in metres/second squared. */
  readonly acceleration: number;
  /** Maximum ordinary braking magnitude, in metres/second squared. */
  readonly braking: number;
}

export interface VehicleSpawnOptions {
  readonly count: number;
  readonly seed: number;
  readonly busFraction: number;
}

export interface VehicleResetResult {
  readonly requested: number;
  readonly admitted: number;
  readonly cars: number;
  readonly buses: number;
}

export interface VehicleRoadSegment {
  readonly id: number;
  readonly fromNodeId: number;
  readonly toNodeId: number;
  /** Full-road start, offset for right-hand traffic (before city approach trimming). */
  readonly start: Vec2;
  readonly path: readonly Vec2[];
  /** Tangent on the destination approach, used by signals. */
  readonly direction: Vec2;
  readonly length: number;
  readonly speedLimit: number;
  /** Slice into VehicleRoadData.transitionConnectorIds. */
  readonly connectorOffset: number;
  readonly connectorCount: number;
}

export type CubicControlPoints = readonly [Vec2, Vec2, Vec2, Vec2];

export interface VehicleConnector {
  readonly id: number;
  readonly incomingSegmentId: number;
  readonly outgoingSegmentId: number;
  readonly junctionId: number;
  readonly controlPoints: CubicControlPoints;
  readonly arcLength: number;
  /** Cumulative metres at uniformly sampled Bezier parameters, including t=0. */
  readonly arcLengthLut: Float32Array;
}

export interface VehicleRoadData {
  readonly laneWidth: number;
  /** D: a non-owner's front bumper may not get closer to a destination node. */
  readonly guardDistance: number;
  /** Number of dense node IDs; junction ownership buffers use this length. */
  readonly junctionCount: number;
  readonly segments: readonly VehicleRoadSegment[];
  readonly connectors: readonly VehicleConnector[];
  /** Connector IDs, grouped by each segment's connectorOffset/count slice. */
  readonly transitionConnectorIds: Uint32Array;
  /** Maximum number of cars that fit; GPU buffers use this stable capacity. */
  readonly maximumPopulation: number;
}

/**
 * Canonical host state used by spawning and GPU uploads.
 *
 * The GPU state occupies 48 bytes: route vec4u(segmentId, nextSegmentId,
 * connectorId, phase), motion vec4f(s, speed, 0, 0), and meta
 * vec4u(typeId, rngState, ownedJunctionId-or-0xffffffff, active).
 * `s` is metres from a segment start in phase 0 and metres of connector arc
 * length in phase 1. While crossing, segmentId remains the incoming segment.
 */
export interface VehicleInitialState {
  readonly typeId: VehicleTypeId;
  readonly segmentId: number;
  readonly nextSegmentId: number;
  readonly connectorId: number;
  readonly phase: VehiclePhase;
  readonly s: number;
  readonly speed: number;
  readonly rngState: number;
  readonly ownedJunctionId: number | null;
}

export interface VehiclePopulation extends VehicleResetResult {
  readonly states: readonly VehicleInitialState[];
}

/** World-space center pose consumed by the 32-byte renderer ABI. */
export interface VehiclePose {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Radians around +Y; zero points along +X and +Z is positive. */
  readonly heading: number;
}

/**
 * Test-only route state accepted by VehicleSystem.debugReset.
 * connectorId may be omitted and inferred from segmentId + nextSegmentId.
 */
export interface VehicleDebugStateInput {
  readonly typeId: VehicleTypeId;
  readonly segmentId: number;
  readonly nextSegmentId: number;
  readonly phase: VehiclePhase;
  readonly s: number;
  readonly speed: number;
  readonly connectorId?: number;
  readonly rngState?: number;
  readonly ownedJunctionId?: number | null;
  /** Required to disambiguate an exit-side fixture when using movement mask tables. */
  readonly reservedConnectorId?: number;
}

/** Exact decoded contents of one active 48-byte GPU vehicle state. */
export interface DecodedVehicleState extends VehicleInitialState {
  readonly id: number;
  readonly active: boolean;
}

/** Exact decoded contents of one 32-byte renderer record. */
export interface VehicleRenderPose {
  readonly pose: readonly [x: number, y: number, z: number, heading: number];
  readonly dimensions: readonly [
    length: number,
    height: number,
    width: number,
    typeId: VehicleTypeId,
  ];
}

export interface VehicleDebugSnapshot {
  /** Number of fixed 1/60-second substeps encoded since the last reset. */
  readonly tick: number;
  readonly simulationTime: number;
  readonly activeCount: number;
  readonly vehicles: readonly DecodedVehicleState[];
  /** Representative owner per node; use reservations for all simultaneous owners. */
  readonly junctionOwners: readonly (number | null)[];
  readonly reservations: readonly VehicleReservation[];
  readonly junctionReservations: readonly JunctionReservationStats[];
  readonly renderPoses: readonly VehicleRenderPose[];
}

export interface VehicleSystem {
  readonly signalStates: readonly ControlledSignalState[];
  readonly signalLookupBytes: number;
  /** Apply a hold or switch request at the next tick. Minimum green still governs transitions. */
  requestSignalAction(junctionId: number, action: SignalAction): void;
  /** Empty when using whole-junction fallback; shared with conflict-zone visualization. */
  readonly conflictGrids: readonly ConflictZoneGrid[];
  /** Stable for the lifetime of the system; records are 32 bytes each. */
  readonly renderBuffer: GPUBuffer;
  readonly activeCount: number;
  readonly simulationTime: number;
  readonly forecastLatencyMs: number | undefined;

  reset(options: VehicleSpawnOptions): VehicleResetResult;
  setPaused(paused: boolean): void;
  encodeFrame(encoder: GPUCommandEncoder, frameDt: number): void;
  /** Returns false if a pending forecast is holding simulation time. */
  encodeStep(encoder: GPUCommandEncoder): boolean;
  /** Call after submitting the encoder that advanced traffic. Starts winner readback once. */
  finishForecastDecision(): Promise<LiveForecastDecision | undefined> | undefined;
  /** Inspect the most recent GPU count snapshot after submitting its encoder. */
  debugReadForecastCounts(scope?: "neighborhoods" | "city"): Promise<Uint32Array>;
  destroy(): void;

  /** Copy the active fixed-step snapshot for batched diagnostics. */
  copyVehicleStates(encoder: GPUCommandEncoder, target: GPUBuffer, offset: number): void;
  /** Call only after submitting any encoder previously passed to encodeFrame. */
  debugReadback(): Promise<VehicleDebugSnapshot>;
  /** Latest encoded frame's scheduler pass times; [] if profiling is disabled. */
  readSchedulerTimings(): Promise<number[]>;
  debugReset(
    explicitStates: readonly VehicleDebugStateInput[],
    options?: { readonly simulationTime?: number },
  ): void;
}
