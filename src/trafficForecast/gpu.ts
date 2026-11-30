import { compileShader } from "../graphics/gpuShader";
import {
  MAX_FORECAST_CELLS, MAX_FORECAST_JUNCTIONS, MAX_FORECAST_MOVEMENTS,
  validateForecastTopology,
} from "./model";
import type { ForecastTopology } from "./model";
import { FORECAST_STEPS, MAX_FORECAST_CANDIDATES, PLAN_WORDS } from "./phase";
import shader from "./forecast.wgsl?raw";

const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
const CELL_WORDS = 12;
const MOVEMENT_WORDS = 5;
const CELL_START = 4;
const MOVEMENT_START = CELL_START + MAX_FORECAST_CELLS * CELL_WORDS;
const INCOMING_START = MOVEMENT_START + MAX_FORECAST_MOVEMENTS * MOVEMENT_WORDS;
const OUTGOING_START = INCOMING_START + MAX_FORECAST_MOVEMENTS;
const TOPOLOGY_WORDS = OUTGOING_START + MAX_FORECAST_MOVEMENTS;
const REGION_WORDS = 3;
const INVALID_INDEX = 0xffff_ffff;

export const FORECAST_WINNER_BYTES = (1 + MAX_FORECAST_JUNCTIONS) * WORD_BYTES;

export type ForecastMode = "baseline" | "fused";

export interface ForecastGpuInputs {
  /** Ordered road-cell counts, one u32 per cell at offset zero. */
  readonly counts: GPUBuffer;
  /** Candidate-major u32 table from compileForecastPlans, at offset zero. */
  readonly plans: GPUBuffer;
  readonly candidateCount: number;
  readonly timestampWrites?: GPUComputePassTimestampWrites;
}

export interface ForecastEngine {
  /** The first candidateCount f32 scores, in plan order, after an encoded forecast. */
  readonly scoreBuffer: GPUBuffer;
  /** u32 [winning candidate index, J0 action, J1 action, J2 action]. */
  readonly winnerBuffer: GPUBuffer;
  /** Encode a decision. Consume or copy the outputs before encoding their next use. */
  encode(encoder: GPUCommandEncoder, mode: ForecastMode, inputs: ForecastGpuInputs): void;
  destroy(): void;
}

function packTopology(topology: ForecastTopology): Uint32Array<ArrayBuffer> {
  const packed = new Uint32Array(TOPOLOGY_WORDS);
  const floats = new Float32Array(packed.buffer);
  packed.set([topology.cells.length, topology.movements.length, topology.junctionNodeIds.length]);
  const incoming = topology.cells.map(() => [] as number[]);
  const outgoing = topology.cells.map(() => [] as number[]);

  topology.movements.forEach((movement, index) => {
    const start = MOVEMENT_START + index * MOVEMENT_WORDS;
    const allowedSignalBits = movement.junctionIndex === null
      ? INVALID_INDEX
      : movement.greenPhaseMask << (2 * movement.junctionIndex);
    packed.set([movement.fromCell, movement.toCell ?? INVALID_INDEX, allowedSignalBits], start);
    floats.set([movement.turnFraction, movement.flowLimit], start + 3);
    outgoing[movement.fromCell].push(index);
    if (movement.toCell !== null) incoming[movement.toCell].push(index);
  });

  let incomingOffset = 0;
  let outgoingOffset = 0;
  topology.cells.forEach((cell, index) => {
    const start = CELL_START + index * CELL_WORDS;
    floats.set([
      cell.capacity, cell.sendLimit, cell.receiveLimit, cell.sendFactor, cell.receiveFactor,
      cell.queueThreshold, cell.spillbackThreshold ?? cell.capacity, cell.spillbackWeight ?? 0,
    ], start);

    const incomingEnd = incomingOffset + incoming[index].length;
    const outgoingEnd = outgoingOffset + outgoing[index].length;
    packed.set([incomingOffset, incomingEnd, outgoingOffset, outgoingEnd], start + 8);
    packed.set(incoming[index], INCOMING_START + incomingOffset);
    packed.set(outgoing[index], OUTGOING_START + outgoingOffset);
    incomingOffset = incomingEnd;
    outgoingOffset = outgoingEnd;
  });
  return packed;
}

function bufferEntry(binding: number, buffer: GPUBuffer, size = buffer.size): GPUBindGroupEntry {
  return { binding, resource: { buffer, size } };
}

function requireStorageBuffer(buffer: GPUBuffer, bytes: number, label: string): void {
  if ((buffer.usage & GPUBufferUsage.STORAGE) === 0 || buffer.size < bytes) {
    throw new RangeError(`${label} needs STORAGE usage and at least ${bytes} bytes.`);
  }
}

function validateCandidateCount(candidateCount: number): void {
  if (!Number.isInteger(candidateCount) || candidateCount < 1 || candidateCount > MAX_FORECAST_CANDIDATES) {
    throw new RangeError(`Signal forecast needs 1–${MAX_FORECAST_CANDIDATES} candidates.`);
  }
}

function compileForecastShader(device: GPUDevice): Promise<GPUShaderModule> {
  const shaderConstants = [
    `const MAX_CELLS = ${MAX_FORECAST_CELLS}u;`,
    `const MAX_MOVEMENTS = ${MAX_FORECAST_MOVEMENTS}u;`,
    `const MAX_CANDIDATES = ${MAX_FORECAST_CANDIDATES}u;`,
    `const FORECAST_STEPS = ${FORECAST_STEPS}u;`,
    `const PLAN_WORDS = ${PLAN_WORDS}u;`,
    `const MAX_JUNCTIONS = ${MAX_FORECAST_JUNCTIONS}u;`,
  ].join("\n");
  return compileShader(device, "Signal forecast shader", `${shaderConstants}\n${shader}`);
}

function createOwnedBuffer(
  device: GPUDevice,
  owned: GPUBuffer[],
  label: string,
  size: number,
  usage: GPUBufferUsageFlags,
  data?: Uint32Array,
): GPUBuffer {
  const buffer = device.createBuffer({ label, size, usage, mappedAtCreation: data !== undefined });
  owned.push(buffer);
  if (data) {
    new Uint32Array(buffer.getMappedRange()).set(data);
    buffer.unmap();
  }
  return buffer;
}

/**
 * The topology and ordered cell bindings stay fixed for the engine's lifetime.
 * Callers may populate the input storage buffers in earlier GPU passes.
 */
export async function createForecastEngine(device: GPUDevice, topology: ForecastTopology): Promise<ForecastEngine> {
  validateForecastTopology(topology);
  const cellCount = topology.cells.length;
  const module = await compileForecastShader(device);

  const storageLayoutEntry = (binding: number, type: GPUBufferBindingType): GPUBindGroupLayoutEntry => ({
    binding, visibility: GPUShaderStage.COMPUTE, buffer: { type },
  });
  const baselineLayout = device.createBindGroupLayout({
    label: "Per-step forecast bindings",
    entries: [
      storageLayoutEntry(0, "read-only-storage"),
      storageLayoutEntry(1, "read-only-storage"),
      storageLayoutEntry(2, "read-only-storage"),
      storageLayoutEntry(3, "storage"),
      storageLayoutEntry(4, "read-only-storage"),
      storageLayoutEntry(5, "storage"),
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: {
        type: "uniform", hasDynamicOffset: true, minBindingSize: WORD_BYTES,
      } },
    ],
  });
  const [baseline, fused, reduce] = await Promise.all([
    device.createComputePipelineAsync({
      label: "Per-step signal forecast",
      layout: device.createPipelineLayout({ bindGroupLayouts: [baselineLayout] }),
      compute: { module, entryPoint: "forecastBaseline" },
    }),
    device.createComputePipelineAsync({
      label: "Fused signal forecast",
      layout: "auto",
      compute: { module, entryPoint: "forecastFused" },
    }),
    device.createComputePipelineAsync({
      label: "Best signal forecast",
      layout: "auto",
      compute: { module, entryPoint: "reduceScores" },
    }),
  ]);

  const owned: GPUBuffer[] = [];
  const buffer = (label: string, size: number, usage: GPUBufferUsageFlags, data?: Uint32Array) =>
    createOwnedBuffer(device, owned, label, size, usage, data);

  try {
    const topologyData = packTopology(topology);
    const topologyBuffer = buffer("Signal forecast topology", topologyData.byteLength, GPUBufferUsage.STORAGE, topologyData);

    // Distinct slots keep the step value stable for all dispatches in one submission.
    const stepStride = Math.max(WORD_BYTES, device.limits.minUniformBufferOffsetAlignment);
    const stepOffsets = new Uint32Array(FORECAST_STEPS);
    const stepData = new Uint32Array(FORECAST_STEPS * stepStride / WORD_BYTES);
    for (let step = 0; step < FORECAST_STEPS; step++) {
      stepOffsets[step] = step * stepStride;
      stepData[stepOffsets[step] / WORD_BYTES] = step;
    }
    const stepBuffer = buffer("Signal forecast step indices", stepData.byteLength, GPUBufferUsage.UNIFORM, stepData);

    const snapshotBytes = cellCount * WORD_BYTES;
    const scratchBytes = MAX_FORECAST_CANDIDATES * cellCount * 2 * WORD_BYTES;
    const stateBuffers = [
      buffer("Signal forecast state A", scratchBytes, GPUBufferUsage.STORAGE),
      buffer("Signal forecast state B", scratchBytes, GPUBufferUsage.STORAGE),
    ];
    const outputUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    const scoreBuffer = buffer("Signal forecast scores", MAX_FORECAST_CANDIDATES * WORD_BYTES, outputUsage);
    const winnerBuffer = buffer("Signal forecast winner", FORECAST_WINNER_BYTES, outputUsage);

    function createBindings(counts: GPUBuffer, plans: GPUBuffer, candidateCount: number) {
      const planBytes = candidateCount * PLAN_WORDS * WORD_BYTES;
      requireStorageBuffer(counts, snapshotBytes, "Signal forecast counts");
      requireStorageBuffer(plans, planBytes, "Signal forecast plans");
      if (counts === scoreBuffer || counts === winnerBuffer || plans === scoreBuffer || plans === winnerBuffer) {
        throw new TypeError("Signal forecast inputs must use buffers distinct from the outputs.");
      }

      const scoreBytes = candidateCount * WORD_BYTES;
      const common = [
        bufferEntry(0, topologyBuffer),
        bufferEntry(1, counts, snapshotBytes),
        bufferEntry(2, plans, planBytes),
        bufferEntry(3, scoreBuffer, scoreBytes),
      ];
      return {
        counts, plans, candidateCount,
        baseline: stateBuffers.map((previous, ping) => device.createBindGroup({
          layout: baselineLayout,
          entries: [
            ...common,
            bufferEntry(4, previous),
            bufferEntry(5, stateBuffers[1 - ping]),
            bufferEntry(6, stepBuffer, WORD_BYTES),
          ],
        })),
        fused: device.createBindGroup({ layout: fused.getBindGroupLayout(0), entries: common }),
        reduce: device.createBindGroup({
          layout: reduce.getBindGroupLayout(0),
          entries: [common[0], common[2], common[3], bufferEntry(7, winnerBuffer)],
        }),
      };
    }

    let bindings: ReturnType<typeof createBindings> | undefined;
    let destroyed = false;
    return {
      scoreBuffer,
      winnerBuffer,
      encode(encoder, mode, inputs) {
        if (destroyed) throw new Error("Signal forecast engine has been destroyed.");
        const { counts, plans, candidateCount, timestampWrites } = inputs;
        validateCandidateCount(candidateCount);
        if (!bindings || bindings.counts !== counts || bindings.plans !== plans || bindings.candidateCount !== candidateCount) {
          bindings = createBindings(counts, plans, candidateCount);
        }

        const pass = encoder.beginComputePass({ label: `Signal forecast (${mode})`, timestampWrites });
        if (mode === "baseline") {
          pass.setPipeline(baseline);
          for (let step = 0; step < FORECAST_STEPS; step++) {
            pass.setBindGroup(0, bindings.baseline[step % 2], stepOffsets, step, 1);
            pass.dispatchWorkgroups(candidateCount);
          }
        } else {
          pass.setPipeline(fused);
          pass.setBindGroup(0, bindings.fused);
          pass.dispatchWorkgroups(candidateCount);
        }
        pass.setPipeline(reduce);
        pass.setBindGroup(0, bindings.reduce);
        pass.dispatchWorkgroups(1);
        pass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        bindings = undefined;
        for (const resource of owned) resource.destroy();
      },
    };
  } catch (error) {
    for (const resource of owned) resource.destroy();
    throw error;
  }
}

export interface ForecastBatchNeighborhood {
  readonly topology: ForecastTopology;
  readonly candidateCount: number;
}

export interface ForecastBatchRegion {
  readonly cellOffset: number;
  readonly cellCount: number;
  readonly candidateOffset: number;
  readonly candidateCount: number;
}

export interface ForecastBatchEngine {
  /** Regions follow the input neighborhood order. Offsets are in cells and candidates. */
  readonly regions: readonly ForecastBatchRegion[];
  readonly countsBytes: number;
  readonly plansBytes: number;
  /** One f32 per candidate. Each region starts at candidateOffset. */
  readonly scoreBuffer: GPUBuffer;
  /** One FORECAST_WINNER_BYTES record per neighborhood, with a local candidate index. */
  readonly winnerBuffer: GPUBuffer;
  /**
   * Inputs may come from earlier GPU passes. Pack in region order, with plans at candidateOffset * PLAN_WORDS.
   * Consume or copy the outputs before the next encode.
   */
  encode(encoder: GPUCommandEncoder, inputs: Omit<ForecastGpuInputs, "candidateCount">): void;
  destroy(): void;
}

export async function createForecastBatchEngine(
  device: GPUDevice,
  neighborhoods: readonly ForecastBatchNeighborhood[],
): Promise<ForecastBatchEngine> {
  const dispatchLimit = device.limits.maxComputeWorkgroupsPerDimension;
  if (!neighborhoods.length || neighborhoods.length > dispatchLimit) {
    throw new RangeError(`Forecast batch requires 1–${dispatchLimit} neighborhoods.`);
  }

  let totalCells = 0;
  let totalCandidates = 0;
  let dispatchCandidates = 0;
  const regions = neighborhoods.map(({ topology, candidateCount }) => {
    validateForecastTopology(topology);
    validateCandidateCount(candidateCount);
    const cellCount = topology.cells.length;
    const region = { cellOffset: totalCells, cellCount, candidateOffset: totalCandidates, candidateCount };
    totalCells += cellCount;
    totalCandidates += candidateCount;
    dispatchCandidates = Math.max(dispatchCandidates, candidateCount);
    return region;
  });
  if (dispatchCandidates > dispatchLimit) {
    throw new RangeError("Forecast candidate count exceeds the available workgroup dimensions.");
  }

  const countsBytes = totalCells * WORD_BYTES;
  const plansBytes = totalCandidates * PLAN_WORDS * WORD_BYTES;
  const scoreBytes = totalCandidates * WORD_BYTES;
  const winnerBytes = regions.length * FORECAST_WINNER_BYTES;
  const topologyBytes = regions.length * TOPOLOGY_WORDS * WORD_BYTES;
  const regionBytes = regions.length * REGION_WORDS * WORD_BYTES;
  const bindingLimit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize);
  if ([countsBytes, plansBytes, scoreBytes, winnerBytes, topologyBytes, regionBytes].some(bytes => bytes > bindingLimit)) {
    throw new RangeError("A forecast batch buffer exceeds the device storage limit.");
  }

  const packedTopologies = new Uint32Array(topologyBytes / WORD_BYTES);
  const packedRegions = new Uint32Array(regionBytes / WORD_BYTES);
  neighborhoods.forEach(({ topology }, index) => {
    packedTopologies.set(packTopology(topology), index * TOPOLOGY_WORDS);
    const { cellOffset, candidateOffset, candidateCount } = regions[index];
    packedRegions.set([cellOffset, candidateOffset, candidateCount], index * REGION_WORDS);
  });

  const module = await compileForecastShader(device);
  const [fused, reduce] = await Promise.all([
    device.createComputePipelineAsync({
      label: "Batched signal forecast", layout: "auto", compute: { module, entryPoint: "forecastBatch" },
    }),
    device.createComputePipelineAsync({
      label: "Batched signal winners", layout: "auto", compute: { module, entryPoint: "reduceBatchScores" },
    }),
  ]);
  const owned: GPUBuffer[] = [];

  try {
    const topologyBuffer = createOwnedBuffer(device, owned, "Batch topologies", topologyBytes, GPUBufferUsage.STORAGE, packedTopologies);
    const regionBuffer = createOwnedBuffer(device, owned, "Batch regions", regionBytes, GPUBufferUsage.STORAGE, packedRegions);
    const outputUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
    const scoreBuffer = createOwnedBuffer(device, owned, "Batch candidate scores", scoreBytes, outputUsage);
    const winnerBuffer = createOwnedBuffer(device, owned, "Batch winners", winnerBytes, outputUsage);

    const common = [bufferEntry(0, topologyBuffer), bufferEntry(3, scoreBuffer), bufferEntry(8, regionBuffer)];
    function createBindings(counts: GPUBuffer, plans: GPUBuffer) {
      requireStorageBuffer(counts, countsBytes, "Batch counts");
      requireStorageBuffer(plans, plansBytes, "Batch plans");
      if ([counts, plans].some(buffer => buffer === scoreBuffer || buffer === winnerBuffer)) {
        throw new TypeError("Forecast batch inputs must use buffers distinct from the outputs.");
      }
      const planEntry = bufferEntry(2, plans, plansBytes);
      return {
        counts, plans,
        forecast: device.createBindGroup({ layout: fused.getBindGroupLayout(0),
          entries: [...common, bufferEntry(1, counts, countsBytes), planEntry] }),
        reduce: device.createBindGroup({ layout: reduce.getBindGroupLayout(0),
          entries: [...common, planEntry, bufferEntry(7, winnerBuffer)] }),
      };
    }

    let bindings: ReturnType<typeof createBindings> | undefined;
    let destroyed = false;
    return {
      regions, countsBytes, plansBytes, scoreBuffer, winnerBuffer,
      encode(encoder, { counts, plans, timestampWrites }) {
        if (destroyed) throw new Error("The forecast batch engine has been destroyed.");
        if (!bindings || bindings.counts !== counts || bindings.plans !== plans) bindings = createBindings(counts, plans);

        const pass = encoder.beginComputePass({ label: "Forecast neighborhoods", timestampWrites });
        pass.setPipeline(fused);
        pass.setBindGroup(0, bindings.forecast);
        pass.dispatchWorkgroups(dispatchCandidates, regions.length);
        pass.setPipeline(reduce);
        pass.setBindGroup(0, bindings.reduce);
        pass.dispatchWorkgroups(regions.length);
        pass.end();
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        bindings = undefined;
        for (const buffer of owned) buffer.destroy();
      },
    };
  } catch (error) {
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}
