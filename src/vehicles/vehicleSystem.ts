import { packMovementMasks, packReservations, RESERVATION_WORDS } from "./reservations";
import type { VehicleExecutionOptions, VehicleReservation, JunctionReservationStats } from "./reservations";
import { SchedulerProfiler } from "./schedulerProfiler";
import computeShader from "./vehicleSimulation.wgsl?raw";
import { packSignalState, SignalControl, signalLookupSize, signalShaderSource } from "../trafficForecast/signalControl";
import type { ControlledSignalState } from "../trafficForecast/signalControl";
import type { SignalAction } from "../trafficForecast/phase";
import { buildForecastNeighborhood } from "../trafficForecast/corridor";
import { LiveForecast } from "../trafficForecast/live";
import type { ForecastCountPipelines, LiveForecastDecision } from "../trafficForecast/live";

import type { RoadGraph } from "../city/types";
import {
  buildVehicleRoadData,
  packVehicleRoadData,
  vehiclePoseAt,
} from "./roadAdapter";
import { createVehiclePopulation } from "./population";
import { vehicleProfile } from "./profiles";
import type {
  DecodedVehicleState,
  VehicleDebugSnapshot,
  VehicleDebugStateInput,
  VehicleInitialState,
  VehicleRenderPose,
  VehicleResetResult,
  VehicleRoadData,
  VehicleSpawnOptions,
  VehicleSystem,
  VehicleTypeId,
} from "./types";

const TICKS_PER_SECOND = 60;
const FIXED_TIMESTEP = 1 / TICKS_PER_SECOND;
const FORECAST_INTERVAL_TICKS = 2 * TICKS_PER_SECOND;
const MAX_SUBSTEPS = 4;
const UNIFORM_SLOT_COUNT = MAX_SUBSTEPS + 1;
const WORKGROUP_SIZE = 64;

const INVALID_ID = 0xffff_ffff;
export const VEHICLE_STATE_BYTES = 48;
const PROPOSAL_BYTES = 32;
const JUNCTION_BYTES = 16;
const RENDER_STATE_BYTES = 32;
const SIGNAL_STATE_OFFSET = 32;

interface Pipelines {
  readonly clear: GPUComputePipeline;
  readonly index: GPUComputePipeline;
  readonly prepare: GPUComputePipeline;
  readonly arbitrate: GPUComputePipeline;
  readonly move: GPUComputePipeline;
  readonly render: GPUComputePipeline;
  readonly forecastCounts?: ForecastCountPipelines;
}

interface BindGroups {
  readonly clear: GPUBindGroup;
  readonly index: readonly (readonly GPUBindGroup[])[];
  readonly prepare: readonly (readonly GPUBindGroup[])[];
  readonly arbitrate: readonly (readonly GPUBindGroup[])[];
  readonly move: readonly (readonly GPUBindGroup[])[];
  readonly render: readonly GPUBindGroup[];
}

interface OwnedBuffers {
  readonly masks: GPUBuffer;
  readonly reservations: GPUBuffer;
  readonly points: GPUBuffer;
  readonly spatial: GPUBuffer;
  readonly spatialHeadCount: number;
  readonly uniform: GPUBuffer;
  readonly roads: GPUBuffer;
  readonly connectors: GPUBuffer;
  readonly transitionConnectorIds: GPUBuffer;
  readonly states: readonly [GPUBuffer, GPUBuffer];
  readonly proposals: GPUBuffer;
  readonly junctions: GPUBuffer;
  readonly render: GPUBuffer;
}

function alignUp(value: number, alignment: number): number {
  return Math.ceil(value / alignment) * alignment;
}

function finiteNonnegative(value: number, label: string): void {
  if (!Number.isFinite(value) || value < 0) {
    throw new RangeError(`${label} must be a finite, non-negative number.`);
  }
}

function checkedBufferSize(
  device: GPUDevice,
  label: string,
  logicalBytes: number,
  storageBinding: boolean,
): number {
  if (!Number.isSafeInteger(logicalBytes) || logicalBytes < 0) {
    throw new RangeError(`${label} has an invalid byte size (${logicalBytes}).`);
  }

  const physicalBytes = Math.max(4, alignUp(logicalBytes, 4));
  if (physicalBytes > device.limits.maxBufferSize) {
    throw new RangeError(
      `${label} needs ${physicalBytes} bytes, exceeding maxBufferSize ` +
      `${device.limits.maxBufferSize}.`,
    );
  }
  if (
    storageBinding &&
    physicalBytes > device.limits.maxStorageBufferBindingSize
  ) {
    throw new RangeError(
      `${label} needs ${physicalBytes} bytes, exceeding ` +
      `maxStorageBufferBindingSize ${device.limits.maxStorageBufferBindingSize}.`,
    );
  }
  return physicalBytes;
}

function createOwnedBuffer(
  device: GPUDevice,
  owned: GPUBuffer[],
  descriptor: GPUBufferDescriptor,
): GPUBuffer {
  const buffer = device.createBuffer(descriptor);
  owned.push(buffer);
  return buffer;
}

function writeWholeBuffer(
  device: GPUDevice,
  buffer: GPUBuffer,
  data: ArrayBuffer,
): void {
  if (data.byteLength > buffer.size) {
    throw new RangeError(
      `Upload of ${data.byteLength} bytes exceeds ${buffer.label || "GPU buffer"} ` +
      `(${buffer.size} bytes).`,
    );
  }
  if (data.byteLength > 0) device.queue.writeBuffer(buffer, 0, data);
}

function emptyUpload(byteLength: number): ArrayBuffer {
  return new ArrayBuffer(Math.max(4, alignUp(byteLength, 4)));
}

function formatCompilationErrors(info: GPUCompilationInfo): string {
  return info.messages
    .filter((message) => message.type === "error")
    .map(
      (message) =>
        `line ${message.lineNum}:${message.linePos}: ${message.message}`,
    )
    .join("\n");
}

async function createPipelines(
  device: GPUDevice,
  perZone: boolean,
  signalLookupBytes: number,
  predictiveSignals: boolean,
): Promise<Pipelines> {
  const module = device.createShaderModule({
    label: "Vehicle simulation compute shader",
    code: signalShaderSource(computeShader, signalLookupBytes),
  });
  const compilation = await module.getCompilationInfo();
  const errors = formatCompilationErrors(compilation);
  if (errors) {
    throw new Error(`Vehicle compute shader compilation failed:\n${errors}`);
  }

  async function pipeline(
    label: string,
    entryPoint: string,
  ): Promise<GPUComputePipeline> {
    try {
      return await device.createComputePipelineAsync({
        label,
        layout: "auto",
        compute: { module, entryPoint, ...(entryPoint === "arbitrateJunctions" ? { constants: { PER_ZONE: Number(perZone) } } : {}) },
      });
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(`${label} creation failed: ${detail}`, { cause: error });
    }
  }

  const [clear, index, prepare, arbitrate, move, render, count, gather] = await Promise.all([
    pipeline("Clear vehicle spatial index", "clearSpatialIndex"),
    pipeline("Build vehicle spatial index", "buildSpatialIndex"),
    pipeline("Vehicle prepare-requests pipeline", "prepareRequests"),
    pipeline("Vehicle junction-arbitration pipeline", "arbitrateJunctions"),
    pipeline("Vehicle movement pipeline", "moveVehicles"),
    pipeline("Vehicle render-pose pipeline", "writeRenderPoses"),
    predictiveSignals ? pipeline("Count city traffic", "countCityTraffic") : undefined,
    predictiveSignals ? pipeline("Gather forecast cells", "gatherForecastCells") : undefined,
  ]);
  return { clear, index, prepare, arbitrate, move, render, forecastCounts: count && gather ? { count, gather } : undefined };
}

function makeBindGroups(
  device: GPUDevice,
  pipelines: Pipelines,
  buffers: OwnedBuffers,
  uniformStride: number,
  uniformBytes: number,
): BindGroups {
  const index: GPUBindGroup[][] = [[], []];
  const prepare: GPUBindGroup[][] = [[], []];
  const arbitrate: GPUBindGroup[][] = [[], []];
  const move: GPUBindGroup[][] = [[], []];

  const uniformEntry = (slot: number): GPUBindGroupEntry => ({
    binding: 0,
    resource: {
      buffer: buffers.uniform,
      offset: slot * uniformStride,
      size: uniformBytes,
    },
  });
  const bufferEntry = (
    binding: number,
    buffer: GPUBuffer,
  ): GPUBindGroupEntry => ({ binding, resource: { buffer } });

  for (let ping = 0; ping < 2; ping++) {
    for (let slot = 0; slot < MAX_SUBSTEPS; slot++) {
      index[ping]!.push(device.createBindGroup({
        layout: pipelines.index.getBindGroupLayout(0),
        entries: [uniformEntry(slot), bufferEntry(1, buffers.states[ping]!), bufferEntry(2, buffers.roads), bufferEntry(3, buffers.connectors), bufferEntry(10, buffers.spatial), bufferEntry(12, buffers.reservations)],
      }));
      prepare[ping]!.push(
        device.createBindGroup({
          label: `Vehicle prepare bind group ${ping}/${slot}`,
          layout: pipelines.prepare.getBindGroupLayout(0),
          entries: [
            uniformEntry(slot),
            bufferEntry(1, buffers.states[ping]!),
            bufferEntry(2, buffers.roads),
            bufferEntry(3, buffers.connectors),
            bufferEntry(5, buffers.proposals),
            bufferEntry(10, buffers.spatial),
            bufferEntry(11, buffers.masks),
          ],
        }),
      );
      arbitrate[ping]!.push(
        device.createBindGroup({
          label: `Vehicle arbitration bind group ${ping}/${slot}`,
          layout: pipelines.arbitrate.getBindGroupLayout(0),
          entries: [
            uniformEntry(slot),
            bufferEntry(1, buffers.states[ping]!),
            bufferEntry(2, buffers.roads),
            bufferEntry(3, buffers.connectors),
            bufferEntry(5, buffers.proposals),
            bufferEntry(6, buffers.junctions),
            bufferEntry(10, buffers.spatial),
            bufferEntry(11, buffers.masks),
            bufferEntry(12, buffers.reservations),
          ],
        }),
      );
      move[ping]!.push(
        device.createBindGroup({
          label: `Vehicle movement bind group ${ping}/${slot}`,
          layout: pipelines.move.getBindGroupLayout(0),
          entries: [
            uniformEntry(slot),
            bufferEntry(1, buffers.states[ping]!),
            bufferEntry(2, buffers.roads),
            bufferEntry(3, buffers.connectors),
            bufferEntry(4, buffers.transitionConnectorIds),
            bufferEntry(5, buffers.proposals),
            bufferEntry(6, buffers.junctions),
            bufferEntry(7, buffers.states[1 - ping]!),
            bufferEntry(12, buffers.reservations),
          ],
        }),
      );
    }
  }

  const render = [0, 1].map((ping) =>
    device.createBindGroup({
      label: `Vehicle render-pose bind group ${ping}`,
      layout: pipelines.render.getBindGroupLayout(0),
      entries: [
        uniformEntry(MAX_SUBSTEPS),
        bufferEntry(1, buffers.states[ping]!),
        bufferEntry(2, buffers.roads),
        bufferEntry(3, buffers.connectors),
        bufferEntry(8, buffers.render),
        bufferEntry(9, buffers.points),
      ],
    }),
  );

  const clear = device.createBindGroup({ layout: pipelines.clear.getBindGroupLayout(0), entries: [bufferEntry(10, buffers.spatial), bufferEntry(12, buffers.reservations)] });
  return { clear, index, prepare, arbitrate, move, render };
}

function packUniform(
  uniformBytes: number,
  dt: number,
  time: number,
  tick: number,
  vehicleCount: number,
  schedulerMode: number,
  signals: readonly ControlledSignalState[] = [],
): ArrayBuffer {
  const data = new ArrayBuffer(uniformBytes);
  const view = new DataView(data);
  view.setFloat32(0, dt, true);
  view.setFloat32(4, time, true);
  view.setUint32(8, tick >>> 0, true);
  view.setUint32(12, vehicleCount >>> 0, true);
  view.setUint32(16, schedulerMode, true);
  packSignalState(view, SIGNAL_STATE_OFFSET, signals);
  return data;
}

function packStates(
  capacity: number,
  states: readonly VehicleInitialState[],
): ArrayBuffer {
  const data = new ArrayBuffer(Math.max(4, capacity * VEHICLE_STATE_BYTES));
  const view = new DataView(data);
  for (let id = 0; id < states.length; id++) {
    const state = states[id]!;
    const offset = id * VEHICLE_STATE_BYTES;
    view.setUint32(offset, state.segmentId, true);
    view.setUint32(offset + 4, state.nextSegmentId, true);
    view.setUint32(offset + 8, state.connectorId, true);
    view.setUint32(offset + 12, state.phase, true);
    view.setFloat32(offset + 16, state.s, true);
    view.setFloat32(offset + 20, state.speed, true);
    view.setUint32(offset + 32, state.typeId, true);
    view.setUint32(offset + 36, state.rngState >>> 0, true);
    view.setUint32(
      offset + 40,
      state.ownedJunctionId === null ? INVALID_ID : state.ownedJunctionId,
      true,
    );
    view.setUint32(offset + 44, 1, true);
  }
  return data;
}

function packRenderStates(
  roadData: VehicleRoadData,
  capacity: number,
  states: readonly VehicleInitialState[],
): ArrayBuffer {
  const data = new ArrayBuffer(Math.max(4, capacity * RENDER_STATE_BYTES));
  const view = new DataView(data);
  for (let id = 0; id < states.length; id++) {
    const state = states[id]!;
    const pose = vehiclePoseAt(roadData, state);
    const profile = vehicleProfile(state.typeId);
    const offset = id * RENDER_STATE_BYTES;
    view.setFloat32(offset, pose.x, true);
    view.setFloat32(offset + 4, pose.y, true);
    view.setFloat32(offset + 8, pose.z, true);
    view.setFloat32(offset + 12, pose.heading, true);
    view.setFloat32(offset + 16, profile.length, true);
    view.setFloat32(offset + 20, profile.height, true);
    view.setFloat32(offset + 24, profile.width, true);
    view.setFloat32(offset + 28, profile.typeId, true);
  }
  return data;
}

function connectorForRoute(
  roadData: VehicleRoadData,
  segmentId: number,
  nextSegmentId: number,
): number | undefined {
  const segment = roadData.segments[segmentId];
  if (!segment) return undefined;
  for (let index = 0; index < segment.connectorCount; index++) {
    const connectorId =
      roadData.transitionConnectorIds[segment.connectorOffset + index];
    if (connectorId === undefined) continue;
    const connector = roadData.connectors[connectorId];
    if (connector?.outgoingSegmentId === nextSegmentId) return connectorId;
  }
  return undefined;
}

function uint32(value: number, label: string): number {
  if (!Number.isInteger(value) || value < 0 || value > INVALID_ID) {
    throw new RangeError(`${label} must be an unsigned 32-bit integer.`);
  }
  return value >>> 0;
}

function normalizeDebugStates(
  roadData: VehicleRoadData,
  junctionCount: number,
  capacity: number,
  inputs: readonly VehicleDebugStateInput[],
  allowConcurrent: boolean,
): VehicleInitialState[] {
  if (inputs.length > capacity) {
    throw new RangeError(
      `debugReset received ${inputs.length} vehicles, but stable GPU capacity is ` +
      `${capacity}.`,
    );
  }

  const owners = new Set<number>();
  return inputs.map((input, id) => {
    if (input.typeId !== 0 && input.typeId !== 1) {
      throw new RangeError(`Vehicle ${id} has unsupported typeId ${input.typeId}.`);
    }
    if (input.phase !== 0 && input.phase !== 1) {
      throw new RangeError(`Vehicle ${id} phase must be 0 (road) or 1 (connector).`);
    }
    const segmentId = uint32(input.segmentId, `Vehicle ${id} segmentId`);
    const nextSegmentId = uint32(
      input.nextSegmentId,
      `Vehicle ${id} nextSegmentId`,
    );
    const segment = roadData.segments[segmentId];
    const nextSegment = roadData.segments[nextSegmentId];
    const sink = Boolean(segment && segment.connectorCount === 0 && nextSegmentId === INVALID_ID && input.phase === 0);
    if (!segment || (!nextSegment && !sink)) {
      throw new RangeError(`Vehicle ${id} references a missing road segment.`);
    }

    const inferredConnector = connectorForRoute(
      roadData,
      segmentId,
      nextSegmentId,
    );
    const connectorId =
      input.connectorId === undefined
        ? inferredConnector
        : uint32(input.connectorId, `Vehicle ${id} connectorId`);
    const connector =
      connectorId === undefined ? undefined : roadData.connectors[connectorId];
    if (!sink && (
      !connector ||
      connector.incomingSegmentId !== segmentId ||
      connector.outgoingSegmentId !== nextSegmentId
    )) {
      throw new RangeError(
        `Vehicle ${id} has no valid connector from segment ${segmentId} to ` +
        `${nextSegmentId}.`,
      );
    }

    finiteNonnegative(input.s, `Vehicle ${id} s`);
    finiteNonnegative(input.speed, `Vehicle ${id} speed`);
    const maximumS = input.phase === 0 ? segment.length : connector!.arcLength;
    if (input.s > maximumS + 1e-5) {
      throw new RangeError(
        `Vehicle ${id} s=${input.s} exceeds its ${input.phase === 0 ? "road" : "connector"} ` +
        `length ${maximumS}.`,
      );
    }

    const rngState =
      input.rngState === undefined
        ? (((id + 1) * 0x9e37_79b9) >>> 0) || 1
        : uint32(input.rngState, `Vehicle ${id} rngState`);
    const ownedJunctionId = input.ownedJunctionId ?? null;
    if (ownedJunctionId !== null) {
      uint32(ownedJunctionId, `Vehicle ${id} ownedJunctionId`);
      if (ownedJunctionId >= junctionCount) {
        throw new RangeError(`Vehicle ${id} owns a missing junction.`);
      }
      if (!allowConcurrent && owners.has(ownedJunctionId)) {
        throw new RangeError(
          `debugReset assigns junction ${ownedJunctionId} to more than one vehicle.`,
        );
      }
      const routeTouchesOwner =
        input.phase === 1
          ? connector!.junctionId === ownedJunctionId
          : segment.fromNodeId === ownedJunctionId ||
          segment.toNodeId === ownedJunctionId;
      if (!routeTouchesOwner) {
        throw new RangeError(
          `Vehicle ${id}'s route does not touch owned junction ${ownedJunctionId}.`,
        );
      }
      owners.add(ownedJunctionId);
    }

    return {
      typeId: input.typeId,
      segmentId,
      nextSegmentId,
      connectorId: connector?.id ?? INVALID_ID,
      phase: input.phase,
      s: input.s,
      speed: input.speed,
      rngState,
      ownedJunctionId,
    };
  });
}

function packJunctions(
  junctionCount: number,
  states: readonly VehicleInitialState[],
): ArrayBuffer {
  const data = new ArrayBuffer(Math.max(4, junctionCount * JUNCTION_BYTES));
  const view = new DataView(data);
  for (let node = 0; node < junctionCount; node++) {
    view.setUint32(node * JUNCTION_BYTES, INVALID_ID, true);
    view.setUint32(node * JUNCTION_BYTES + 4, INVALID_ID, true);
  }
  states.forEach((state, id) => {
    if (state.ownedJunctionId !== null) {
      view.setUint32(state.ownedJunctionId * JUNCTION_BYTES, id, true);
    }
  });
  return data;
}

export function decodeVehicleStates(
  data: ArrayBuffer,
  activeCount: number,
  byteOffset = 0,
): DecodedVehicleState[] {
  const view = new DataView(data, byteOffset, activeCount * VEHICLE_STATE_BYTES);
  const states: DecodedVehicleState[] = [];
  for (let id = 0; id < activeCount; id++) {
    const offset = id * VEHICLE_STATE_BYTES;
    const typeId = view.getUint32(offset + 32, true) as VehicleTypeId;
    const owned = view.getUint32(offset + 40, true);
    states.push({
      id,
      typeId,
      segmentId: view.getUint32(offset, true),
      nextSegmentId: view.getUint32(offset + 4, true),
      connectorId: view.getUint32(offset + 8, true),
      phase: view.getUint32(offset + 12, true) as 0 | 1,
      s: view.getFloat32(offset + 16, true),
      speed: view.getFloat32(offset + 20, true),
      rngState: view.getUint32(offset + 36, true),
      ownedJunctionId: owned === INVALID_ID ? null : owned,
      active: view.getUint32(offset + 44, true) !== 0,
    });
  }
  return states;
}

function decodeRenderStates(
  data: ArrayBuffer,
  activeCount: number,
): VehicleRenderPose[] {
  const view = new DataView(data);
  const poses: VehicleRenderPose[] = [];
  for (let id = 0; id < activeCount; id++) {
    const offset = id * RENDER_STATE_BYTES;
    poses.push({
      pose: [
        view.getFloat32(offset, true),
        view.getFloat32(offset + 4, true),
        view.getFloat32(offset + 8, true),
        view.getFloat32(offset + 12, true),
      ],
      dimensions: [
        view.getFloat32(offset + 16, true),
        view.getFloat32(offset + 20, true),
        view.getFloat32(offset + 24, true),
        view.getFloat32(offset + 28, true) as VehicleTypeId,
      ],
    });
  }
  return poses;
}

class GpuVehicleSystem implements VehicleSystem {
  readonly renderBuffer: GPUBuffer;

  private activeCountValue = 0;
  private tick = 0;
  private baseSimulationTime = 0;
  private accumulator = 0;
  private paused = false;
  private currentState = 0;
  private destroyed = false;

  constructor(
    private readonly device: GPUDevice,
    private readonly roadData: VehicleRoadData,
    private readonly junctionCount: number,
    private readonly capacity: number,
    readonly signalLookupBytes: number,
    private readonly uniformStride: number,
    private readonly pipelines: Pipelines,
    private readonly bindGroups: BindGroups,
    private readonly buffers: OwnedBuffers,
    private readonly execution: VehicleExecutionOptions,
    private readonly signalControl: SignalControl | undefined,
    private readonly forecast: LiveForecast | undefined,
    private readonly profiler?: SchedulerProfiler,
  ) {
    this.renderBuffer = buffers.render;
  }

  get activeCount(): number {
    return this.activeCountValue;
  }

  get conflictGrids() {
    return this.execution.maskTables?.grids ?? [];
  }

  get simulationTime(): number {
    return this.baseSimulationTime + this.tick * FIXED_TIMESTEP;
  }

  get forecastLatencyMs(): number | undefined {
    return this.forecast?.latencyMs;
  }

  get signalStates(): readonly ControlledSignalState[] {
    return this.signalControl?.states ?? [];
  }

  requestSignalAction(junctionId: number, action: SignalAction): void {
    this.assertAlive();
    if (!this.signalControl) {
      throw new Error("Signal control is disabled.");
    }
    this.signalControl.request(junctionId, action);
  }

  reset(options: VehicleSpawnOptions): VehicleResetResult {
    this.assertAlive();
    const population = createVehiclePopulation(this.roadData, options, this.execution.preloadQueueRoadId);
    this.installStates(population.states, 0);
    return {
      requested: population.requested,
      admitted: population.admitted,
      cars: population.cars,
      buses: population.buses,
    };
  }

  setPaused(paused: boolean): void {
    this.assertAlive();
    this.paused = paused;
    this.accumulator = 0;
  }

  encodeFrame(encoder: GPUCommandEncoder, frameDt: number): void {
    this.assertAlive();
    finiteNonnegative(frameDt, "frameDt");
    this.profiler?.beginFrame();
    if (this.paused || this.forecast?.waiting) return;

    const accumulated = this.accumulator + frameDt;
    const available = Math.floor(accumulated / FIXED_TIMESTEP);
    const frameSteps = Math.min(available, MAX_SUBSTEPS);
    const stepsToDecision = FORECAST_INTERVAL_TICKS - this.tick % FORECAST_INTERVAL_TICKS;
    const steps = this.forecast ? Math.min(frameSteps, stepsToDecision) : frameSteps;
    // Keep steps deferred at a decision boundary as well as the normal fractional remainder.
    this.accumulator = accumulated - available * FIXED_TIMESTEP + (frameSteps - steps) * FIXED_TIMESTEP;

    if (steps === 0) return;

    const vehicleWorkgroups = Math.ceil(this.activeCountValue / WORKGROUP_SIZE);
    const junctionWorkgroups = Math.ceil(this.junctionCount / WORKGROUP_SIZE);

    for (let slot = 0; slot < steps; slot++) {
      // Every pass in this substep describes the state it will produce. This
      // keeps GPU signal decisions aligned with simulationTime immediately
      // after encodeFrame returns.
      const stepTick = this.tick + 1;
      this.signalControl?.advance(TICKS_PER_SECOND);
      const stepTime =
        this.baseSimulationTime + stepTick * FIXED_TIMESTEP;
      writeWholeBufferAt(
        this.device,
        this.buffers.uniform,
        slot * this.uniformStride,
        packUniform(
          SIGNAL_STATE_OFFSET + this.signalLookupBytes,
          FIXED_TIMESTEP,
          stepTime,
          stepTick,
          this.activeCountValue,
          this.execution.scheduler === "legacy" ? 0 : 1,
          this.signalStates,
        ),
      );

      if (this.activeCountValue > 0) {
        const clearPass = encoder.beginComputePass({ label: "Clear vehicle lane bins and requests" });
        clearPass.setPipeline(this.pipelines.clear);
        clearPass.setBindGroup(0, this.bindGroups.clear);
        clearPass.dispatchWorkgroups(Math.ceil(Math.max(this.buffers.spatialHeadCount, this.junctionCount) / WORKGROUP_SIZE));
        clearPass.end();
        const indexPass = encoder.beginComputePass({ label: "Index vehicle lane bins" });
        indexPass.setPipeline(this.pipelines.index);
        indexPass.setBindGroup(0, this.bindGroups.index[this.currentState]![slot]!);
        indexPass.dispatchWorkgroups(vehicleWorkgroups);
        indexPass.end();
        const preparePass = encoder.beginComputePass({
          label: `Vehicle prepare requests tick ${stepTick}`,
        });
        preparePass.setPipeline(this.pipelines.prepare);
        preparePass.setBindGroup(
          0,
          this.bindGroups.prepare[this.currentState]![slot]!,
        );
        preparePass.dispatchWorkgroups(vehicleWorkgroups);
        preparePass.end();

        const arbitrationPass = encoder.beginComputePass({
          label: `Vehicle junction arbitration tick ${stepTick}`,
          timestampWrites: this.profiler?.writes(slot),
        });
        arbitrationPass.setPipeline(this.pipelines.arbitrate);
        arbitrationPass.setBindGroup(
          0,
          this.bindGroups.arbitrate[this.currentState]![slot]!,
        );
        arbitrationPass.dispatchWorkgroups(junctionWorkgroups);
        arbitrationPass.end();
        this.profiler?.resolve(encoder, slot);

        const movementPass = encoder.beginComputePass({
          label: `Vehicle movement tick ${stepTick}`,
        });
        movementPass.setPipeline(this.pipelines.move);
        movementPass.setBindGroup(
          0,
          this.bindGroups.move[this.currentState]![slot]!,
        );
        movementPass.dispatchWorkgroups(vehicleWorkgroups);
        movementPass.end();

        this.currentState = 1 - this.currentState;
      }
      this.tick = stepTick;
      if (this.forecast && stepTick % FORECAST_INTERVAL_TICKS === 0) {
        this.forecast.encode(encoder, stepTick, this.currentState, vehicleWorkgroups, this.signalStates);
      }
    }

    if (this.activeCountValue > 0) {
      writeWholeBufferAt(
        this.device,
        this.buffers.uniform,
        MAX_SUBSTEPS * this.uniformStride,
        packUniform(
          SIGNAL_STATE_OFFSET + this.signalLookupBytes, 0, this.simulationTime, this.tick,
          this.activeCountValue, this.execution.scheduler === "legacy" ? 0 : 1,
        ),
      );
      const renderPass = encoder.beginComputePass({
        label: `Vehicle render poses tick ${this.tick}`,
      });
      renderPass.setPipeline(this.pipelines.render);
      renderPass.setBindGroup(0, this.bindGroups.render[this.currentState]!);
      renderPass.dispatchWorkgroups(vehicleWorkgroups);
      renderPass.end();
    }
  }

  encodeStep(encoder: GPUCommandEncoder): boolean {
    if (this.forecast?.waiting) return false;
    const paused = this.paused;
    this.paused = false;
    this.accumulator = 0;
    try { this.encodeFrame(encoder, FIXED_TIMESTEP); }
    finally { this.paused = paused; this.accumulator = 0; }
    return true;
  }

  finishForecastDecision(): Promise<LiveForecastDecision | undefined> | undefined {
    this.assertAlive();
    return this.forecast?.finish(({ winners }) => {
      for (const { junctionIds, actions } of winners) {
        junctionIds.forEach((junctionId, index) => this.requestSignalAction(junctionId, actions[index]));
      }
    });
  }

  debugReadForecastCounts(scope: "neighborhoods" | "city" = "neighborhoods"): Promise<Uint32Array> {
    this.assertAlive();
    if (!this.forecast) throw new Error("Live forecasting is disabled.");
    return this.forecast.debugReadCounts(scope);
  }

  debugReset(
    explicitStates: readonly VehicleDebugStateInput[],
    options: { readonly simulationTime?: number } = {},
  ): void {
    this.assertAlive();
    const simulationTime = options.simulationTime ?? 0;
    finiteNonnegative(simulationTime, "debugReset simulationTime");
    const states = normalizeDebugStates(
      this.roadData,
      this.junctionCount,
      this.capacity,
      explicitStates,
      this.execution.scheduler !== "legacy",
    );
    this.installStates(states, simulationTime, explicitStates.map(s => s.reservedConnectorId));
  }

  copyVehicleStates(encoder: GPUCommandEncoder, target: GPUBuffer, offset: number): void {
    this.assertAlive();
    const size = this.activeCountValue * VEHICLE_STATE_BYTES;
    if (size > 0) encoder.copyBufferToBuffer(this.buffers.states[this.currentState], 0, target, offset, size);
  }

  async debugReadback(): Promise<VehicleDebugSnapshot> {
    this.assertAlive();
    const activeCount = this.activeCountValue;
    const stateBytes = activeCount * VEHICLE_STATE_BYTES;
    const junctionBytes = this.junctionCount * JUNCTION_BYTES;
    const renderBytes = activeCount * RENDER_STATE_BYTES;
    const junctionOffset = alignUp(stateBytes, 4);
    const renderOffset = alignUp(junctionOffset + junctionBytes, 4);
    const reservationOffset = renderOffset + renderBytes;
    const stagingBytes = reservationOffset + this.buffers.reservations.size;
    const staging = this.device.createBuffer({
      label: "Vehicle debug readback staging",
      size: stagingBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const encoder = this.device.createCommandEncoder({
      label: "Vehicle debug readback encoder",
    });
    this.copyVehicleStates(encoder, staging, 0);
    if (junctionBytes > 0) {
      encoder.copyBufferToBuffer(
        this.buffers.junctions,
        0,
        staging,
        junctionOffset,
        junctionBytes,
      );
    }
    if (renderBytes > 0) {
      encoder.copyBufferToBuffer(
        this.buffers.render,
        0,
        staging,
        renderOffset,
        renderBytes,
      );
    }
    encoder.copyBufferToBuffer(this.buffers.reservations, 0, staging, reservationOffset, this.buffers.reservations.size);
    this.device.queue.submit([encoder.finish()]);

    try {
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = staging.getMappedRange();
      const stateData = mapped.slice(0, stateBytes);
      const junctionData = mapped.slice(
        junctionOffset,
        junctionOffset + junctionBytes,
      );
      const renderData = mapped.slice(renderOffset, renderOffset + renderBytes);

      const junctionView = new DataView(junctionData);
      const junctionOwners: (number | null)[] = [];
      for (let node = 0; node < this.junctionCount; node++) {
        const owner = junctionView.getUint32(node * JUNCTION_BYTES, true);
        junctionOwners.push(owner === INVALID_ID ? null : owner);
      }
      const reservationData = mapped.slice(reservationOffset);
      const ru = new Uint32Array(reservationData);
      const rf = new Float32Array(reservationData);
      const reservations: VehicleReservation[] = [];
      const junctionReservations: JunctionReservationStats[] = [];
      for (let id = 0; id < activeCount; id++) {
        const base = ru[2] + id * RESERVATION_WORDS;
        if (ru[base] !== INVALID_ID) reservations.push({
          vehicleId: id, junctionId: ru[base],
          connectorId: ru[base + 1], remainingMask: ru[base + 2], progress: rf[base + 4],
          grantedTick: ru[base + 5], outgoingSegmentId: ru[base + 6]
        });
      }
      for (let node = 0; node < this.junctionCount; node++) {
        const base = ru[3] + node * 8;
        junctionReservations.push({
          reservedMask: ru[base], activeReservations: ru[base + 1],
          requests: ru[base + 2], grants: ru[base + 3], conflictRejections: ru[base + 4], entryRejections: ru[base + 5]
        });
      }
      return {
        tick: this.tick,
        simulationTime: this.simulationTime,
        activeCount,
        vehicles: decodeVehicleStates(stateData, activeCount),
        junctionOwners,
        reservations,
        junctionReservations,
        renderPoses: decodeRenderStates(renderData, activeCount),
      };
    } finally {
      if (staging.mapState === "mapped") staging.unmap();
      staging.destroy();
    }
  }

  readSchedulerTimings(): Promise<number[]> {
    this.assertAlive();
    return this.profiler?.readMilliseconds() ?? Promise.resolve([]);
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.profiler?.destroy();
    this.forecast?.destroy();
    this.buffers.masks.destroy();
    this.buffers.reservations.destroy();
    this.buffers.points.destroy();
    this.buffers.spatial.destroy();
    this.buffers.uniform.destroy();
    this.buffers.roads.destroy();
    this.buffers.connectors.destroy();
    this.buffers.transitionConnectorIds.destroy();
    this.buffers.states[0].destroy();
    this.buffers.states[1].destroy();
    this.buffers.proposals.destroy();
    this.buffers.junctions.destroy();
    this.buffers.render.destroy();
  }

  private installStates(
    states: readonly VehicleInitialState[],
    simulationTime: number,
    previousConnectorIds: readonly (number | undefined)[] = [],
  ): void {
    // Validate reservations before mutating GPU buffers.
    const reservationData = packReservations(this.roadData, this.capacity,
      this.execution.scheduler === "legacy" ? [] : states, this.execution.maskTables, previousConnectorIds);
    writeWholeBuffer(this.device, this.buffers.reservations, reservationData);
    this.profiler?.beginFrame();
    const stateData = packStates(this.capacity, states);
    writeWholeBuffer(this.device, this.buffers.states[0], stateData);
    writeWholeBuffer(this.device, this.buffers.states[1], stateData);
    writeWholeBuffer(
      this.device,
      this.buffers.proposals,
      emptyUpload(this.capacity * PROPOSAL_BYTES),
    );
    writeWholeBuffer(
      this.device,
      this.buffers.junctions,
      packJunctions(this.junctionCount, states),
    );
    writeWholeBuffer(
      this.device,
      this.buffers.render,
      packRenderStates(this.roadData, this.capacity, states),
    );
    writeWholeBuffer(
      this.device,
      this.buffers.uniform,
      emptyUpload(this.uniformStride * UNIFORM_SLOT_COUNT),
    );

    this.activeCountValue = states.length;
    this.baseSimulationTime = simulationTime;
    this.tick = 0;
    this.accumulator = 0;
    this.currentState = 0;
    this.signalControl?.reset();
    this.forecast?.reset();
  }

  private assertAlive(): void {
    if (this.destroyed) throw new Error("VehicleSystem has been destroyed.");
  }
}

function writeWholeBufferAt(
  device: GPUDevice,
  buffer: GPUBuffer,
  offset: number,
  data: ArrayBuffer,
): void {
  if (offset + data.byteLength > buffer.size) {
    throw new RangeError(`Write exceeds ${buffer.label || "GPU buffer"}.`);
  }
  device.queue.writeBuffer(buffer, offset, data);
}

/**
 * Creates the fixed-step GPU traffic simulation. All subsequently returned
 * reset counts reflect collision-free admission, not merely requested count.
 */
export async function createVehicleSystem(
  device: GPUDevice,
  graph: RoadGraph,
  laneWidth: number,
  options: VehicleSpawnOptions,
  execution: VehicleExecutionOptions = {},
): Promise<VehicleSystem> {
  const scheduler = execution.scheduler ?? "bitmask";
  if (!["legacy", "bitmask", "per-zone"].includes(scheduler)) throw new RangeError("Unknown intersection scheduler.");
  if (scheduler === "legacy" && execution.maskTables) throw new RangeError("Legacy scheduling does not consume movement masks.");
  // Retain an immutable snapshot so later caller edits cannot diverge from uploaded GPU tables.
  const settings = {
    ...execution, scheduler, maskTables: execution.maskTables && {
      safetyMargin: execution.maskTables.safetyMargin,
      grids: execution.maskTables.grids.map(grid => ({ ...grid })),
      tables: execution.maskTables.tables.map(table => ({ ...table })),
      masks: execution.maskTables.masks.slice(),
    }
  };
  const roadData = buildVehicleRoadData(graph, laneWidth);
  const maskData = packMovementMasks(settings.maskTables, roadData);
  const packed = packVehicleRoadData(roadData);
  const capacity = roadData.maximumPopulation;
  const junctionCount = graph.intersections.length;
  const neighborhoodIds = execution.predictiveNeighborhoods ?? [];
  const controlledIds = neighborhoodIds.length ? neighborhoodIds.flat() : execution.controlledJunctionIds ?? [];
  const signalControl = controlledIds.length ? new SignalControl(controlledIds, junctionCount) : undefined;
  const neighborhoods = neighborhoodIds.map(ids => buildForecastNeighborhood(roadData, [...ids]));
  const signalLookupBytes = signalLookupSize(controlledIds);
  const uniformBytes = SIGNAL_STATE_OFFSET + signalLookupBytes;
  if (uniformBytes > device.limits.maxUniformBufferBindingSize) {
    throw new RangeError("The signal lookup exceeds the vehicle uniform buffer limit.");
  }

  if (
    device.limits.maxComputeInvocationsPerWorkgroup < WORKGROUP_SIZE ||
    device.limits.maxComputeWorkgroupSizeX < WORKGROUP_SIZE
  ) {
    throw new Error(
      `Vehicle simulation requires a compute workgroup size of ${WORKGROUP_SIZE}.`,
    );
  }
  if (device.limits.maxStorageBuffersPerShaderStage < 8) {
    throw new Error(
      "Reservation scheduling requires eight storage buffers per shader stage.",
    );
  }
  const maxDispatch = device.limits.maxComputeWorkgroupsPerDimension;
  if (
    Math.ceil(capacity / WORKGROUP_SIZE) > maxDispatch ||
    Math.ceil(junctionCount / WORKGROUP_SIZE) > maxDispatch
  ) {
    throw new RangeError(
      "Vehicle population or junction count exceeds the device compute dispatch limit.",
    );
  }

  const uniformStride = alignUp(
    uniformBytes,
    device.limits.minUniformBufferOffsetAlignment,
  );
  const stateSize = checkedBufferSize(
    device,
    "Vehicle state buffer",
    capacity * VEHICLE_STATE_BYTES,
    true,
  );
  const proposalSize = checkedBufferSize(
    device,
    "Vehicle proposal buffer",
    capacity * PROPOSAL_BYTES,
    true,
  );
  const junctionSize = checkedBufferSize(
    device,
    "Vehicle junction buffer",
    junctionCount * JUNCTION_BYTES,
    true,
  );
  const renderSize = checkedBufferSize(
    device,
    "Vehicle render buffer",
    capacity * RENDER_STATE_BYTES,
    true,
  );
  const roadSize = checkedBufferSize(
    device,
    "Vehicle road buffer",
    packed.roads.byteLength,
    true,
  );
  const connectorSize = checkedBufferSize(
    device,
    "Vehicle connector buffer",
    Math.max(208, packed.connectors.byteLength),
    true,
  );
  const transitionSize = checkedBufferSize(
    device,
    "Vehicle transition buffer",
    packed.transitionConnectorIds.byteLength,
    true,
  );
  const uniformSize = checkedBufferSize(
    device,
    "Vehicle uniform buffer",
    uniformStride * UNIFORM_SLOT_COUNT,
    false,
  );

  const owned: GPUBuffer[] = [];
  device.pushErrorScope("validation");
  let scopeOpen = true;
  let profiler: SchedulerProfiler | undefined;
  let forecast: LiveForecast | undefined;
  try {
    const uniform = createOwnedBuffer(device, owned, {
      label: "Vehicle step uniforms",
      size: uniformSize,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const roads = createOwnedBuffer(device, owned, {
      label: "Vehicle road adapter data",
      size: roadSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const connectors = createOwnedBuffer(device, owned, {
      label: "Vehicle cubic connector data",
      size: connectorSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const transitionConnectorIds = createOwnedBuffer(device, owned, {
      label: "Vehicle flattened transition IDs",
      size: transitionSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const state0 = createOwnedBuffer(device, owned, {
      label: "Vehicle simulation state A",
      size: stateSize,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    const state1 = createOwnedBuffer(device, owned, {
      label: "Vehicle simulation state B",
      size: stateSize,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    const proposals = createOwnedBuffer(device, owned, {
      label: "Vehicle movement proposals",
      size: proposalSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const junctions = createOwnedBuffer(device, owned, {
      label: "Vehicle junction owners",
      size: junctionSize,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    const render = createOwnedBuffer(device, owned, {
      label: "Vehicle stable render poses",
      size: renderSize,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    const points = createOwnedBuffer(device, owned, { label: "Vehicle polyline geometry", size: checkedBufferSize(device, "Vehicle path points", packed.points.byteLength, true), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const connectorHeadBase = 4 + packed.spatialBinCount;
    const requestHeadBase = connectorHeadBase + roadData.segments.length;
    const linkBase = requestHeadBase + junctionCount;
    const spatial = createOwnedBuffer(device, owned, { label: "Vehicle spatial bins and local junction requests", size: checkedBufferSize(device, "Vehicle spatial index", (linkBase + 3 * capacity) * 4, true), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(spatial, 0, new Uint32Array([linkBase, capacity, connectorHeadBase, requestHeadBase]));
    writeWholeBuffer(device, points, packed.points);
    const masks = createOwnedBuffer(device, owned, {
      label: "Movement remaining-zone tables",
      size: checkedBufferSize(device, "Movement masks", maskData.byteLength, true),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    });
    const reservations = createOwnedBuffer(device, owned, {
      label: "Per-vehicle intersection reservations",
      size: checkedBufferSize(device, "Intersection reservations", (4 + junctionCount + capacity * 8 + junctionCount * 8) * 4, true),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
    });
    writeWholeBuffer(device, masks, maskData);
    const buffers: OwnedBuffers = {
      masks, reservations,
      points, spatial, spatialHeadCount: linkBase - 4,
      uniform,
      roads,
      connectors,
      transitionConnectorIds,
      states: [state0, state1],
      proposals,
      junctions,
      render,
    };

    writeWholeBuffer(device, roads, packed.roads);
    writeWholeBuffer(device, connectors, packed.connectors);
    writeWholeBuffer(
      device,
      transitionConnectorIds,
      packed.transitionConnectorIds,
    );

    const pipelines = await createPipelines(device, scheduler === "per-zone", signalLookupBytes, neighborhoods.length > 0);
    if (pipelines.forecastCounts) {
      forecast = await LiveForecast.create(device, neighborhoods, roadData.segments.length, pipelines.forecastCounts, buffers.states);
    }
    if (execution.profileScheduler) profiler = new SchedulerProfiler(device);
    const bindGroups = makeBindGroups(
      device,
      pipelines,
      buffers,
      uniformStride,
      uniformBytes,
    );
    const validationError = await device.popErrorScope();
    scopeOpen = false;
    if (validationError) {
      throw new Error(
        `Vehicle GPU resource validation failed: ${validationError.message}`,
      );
    }

    const system = new GpuVehicleSystem(
      device,
      roadData,
      junctionCount,
      capacity,
      signalLookupBytes,
      uniformStride,
      pipelines,
      bindGroups,
      buffers,
      settings,
      signalControl,
      forecast,
      profiler,
    );
    system.reset(options);
    return system;
  } catch (error) {
    if (scopeOpen) await device.popErrorScope();
    profiler?.destroy();
    forecast?.destroy();
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}
