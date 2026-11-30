import { createForecastBatchEngine, FORECAST_WINNER_BYTES } from "./gpu";
import type { ForecastBatchEngine } from "./gpu";
import type { ForecastNeighborhood } from "./corridor";
import { compileForecastPlans, generateCandidateDelays, PLAN_WORDS, SignalAction } from "./phase";
import { CORRIDOR_SIGNAL_TIMING } from "./signalControl";
import type { ControlledSignalState } from "./signalControl";

const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;
const GATHER_WORKGROUP_SIZE = 64;

interface NeighborhoodWinner {
  readonly junctionIds: readonly number[];
  readonly candidateIndex: number;
  readonly actions: readonly SignalAction[];
}

export interface LiveForecastDecision {
  readonly tick: number;
  readonly winners: readonly NeighborhoodWinner[];
}

interface PendingDecision {
  readonly tick: number;
  readonly startedAt: number;
  readonly generation: number;
  reading: boolean;
}

export interface ForecastCountPipelines {
  readonly count: GPUComputePipeline;
  readonly gather: GPUComputePipeline;
}

export class LiveForecast {
  private pending?: PendingDecision;
  private generation = 0;
  latencyMs: number | undefined;
  private readonly cityCounts: GPUBuffer;
  private readonly counts: GPUBuffer;
  private readonly roadByCell: GPUBuffer;
  private readonly plans: GPUBuffer;
  private readonly planWords: Uint32Array<ArrayBuffer>;
  private readonly staging: GPUBuffer;
  private readonly countBindings: readonly GPUBindGroup[];
  private readonly gatherBindings: GPUBindGroup;
  private readonly junctionGroups: readonly (readonly number[])[];

  static async create(
    device: GPUDevice,
    neighborhoods: readonly ForecastNeighborhood[],
    cityRoadCount: number,
    pipelines: ForecastCountPipelines,
    states: readonly GPUBuffer[],
  ): Promise<LiveForecast> {
    const engine = await createForecastBatchEngine(device, neighborhoods.map(({ topology }) => ({
      topology, candidateCount: generateCandidateDelays(topology.junctionNodeIds.length).length,
    })));
    return new LiveForecast(device, engine, neighborhoods, cityRoadCount, pipelines, states);
  }

  private constructor(
    private readonly device: GPUDevice,
    private readonly engine: ForecastBatchEngine,
    neighborhoods: readonly ForecastNeighborhood[],
    cityRoadCount: number,
    private readonly pipelines: ForecastCountPipelines,
    states: readonly GPUBuffer[],
  ) {
    this.junctionGroups = neighborhoods.map(({ topology }) => topology.junctionNodeIds);
    const cityRoadIds = new Uint32Array(neighborhoods.flatMap(({ roadIds }) => roadIds));
    this.cityCounts = device.createBuffer({ label: "City traffic counts by road", size: cityRoadCount * WORD_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.counts = device.createBuffer({ label: "Packed neighborhood counts", size: engine.countsBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.roadByCell = device.createBuffer({ label: "City road IDs by neighborhood cell", size: cityRoadIds.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.roadByCell, 0, cityRoadIds);
    this.plans = device.createBuffer({ label: "Live batched forecast plans", size: engine.plansBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.planWords = new Uint32Array(engine.plansBytes / WORD_BYTES);
    this.staging = device.createBuffer({ label: "Live forecast batch winner readback", size: engine.winnerBuffer.size,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const cityCountsBinding = { binding: 13, resource: { buffer: this.cityCounts } };
    this.countBindings = states.map(buffer => device.createBindGroup({
      layout: pipelines.count.getBindGroupLayout(0),
      entries: [{ binding: 1, resource: { buffer } }, cityCountsBinding],
    }));
    this.gatherBindings = device.createBindGroup({
      layout: pipelines.gather.getBindGroupLayout(0),
      entries: [cityCountsBinding, { binding: 14, resource: { buffer: this.roadByCell } },
        { binding: 15, resource: { buffer: this.counts } }],
    });
  }

  get waiting(): boolean {
    return this.pending !== undefined;
  }

  encode(
    encoder: GPUCommandEncoder,
    tick: number,
    source: number,
    vehicleWorkgroups: number,
    signals: readonly ControlledSignalState[],
  ): void {
    const startedAt = performance.now();
    const signalsById = new Map(signals.map(signal => [signal.junctionId, signal]));
    for (const [index, junctionIds] of this.junctionGroups.entries()) {
      const states = junctionIds.map(id => signalsById.get(id)!);
      const plans = compileForecastPlans(states, states.map(() => CORRIDOR_SIGNAL_TIMING));
      this.planWords.set(plans.words, this.engine.regions[index].candidateOffset * PLAN_WORDS);
    }
    this.device.queue.writeBuffer(this.plans, 0, this.planWords);

    encoder.clearBuffer(this.cityCounts);
    const pass = encoder.beginComputePass({ label: "Count city traffic and gather forecast cells" });
    if (vehicleWorkgroups > 0) {
      pass.setPipeline(this.pipelines.count);
      pass.setBindGroup(0, this.countBindings[source]);
      pass.dispatchWorkgroups(vehicleWorkgroups);
    }
    pass.setPipeline(this.pipelines.gather);
    pass.setBindGroup(0, this.gatherBindings);
    pass.dispatchWorkgroups(Math.ceil(this.counts.size / (WORD_BYTES * GATHER_WORKGROUP_SIZE)));
    pass.end();

    this.engine.encode(encoder, { counts: this.counts, plans: this.plans });
    encoder.copyBufferToBuffer(this.engine.winnerBuffer, 0, this.staging, 0, this.staging.size);
    this.pending = { tick, startedAt, generation: this.generation, reading: false };
  }

  finish(apply: (decision: LiveForecastDecision) => void): Promise<LiveForecastDecision | undefined> | undefined {
    const pending = this.pending;
    if (!pending || pending.reading) return undefined;
    pending.reading = true;
    return this.readWinners(pending, apply);
  }

  private async readWinners(pending: PendingDecision, apply: (decision: LiveForecastDecision) => void) {
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      if (pending.generation !== this.generation) return;
      const words = new Uint32Array(this.staging.getMappedRange());
      const winners = this.junctionGroups.map((junctionIds, index): NeighborhoodWinner => {
        const offset = index * FORECAST_WINNER_BYTES / WORD_BYTES;
        const candidateIndex = words[offset];
        const actions = Array.from(words.subarray(offset + 1, offset + 1 + junctionIds.length));
        const { candidateCount } = this.engine.regions[index];
        if (candidateIndex >= candidateCount || actions.some(action => action !== SignalAction.Hold && action !== SignalAction.RequestSwitch)) {
          throw new Error("The GPU returned an invalid forecast decision.");
        }
        return { junctionIds, candidateIndex, actions };
      });
      const decision: LiveForecastDecision = { tick: pending.tick, winners };
      this.latencyMs = performance.now() - pending.startedAt;
      apply(decision);
      return decision;
    } catch (error) {
      if (pending.generation === this.generation) throw error;
    } finally {
      if (this.staging.mapState === "mapped") this.staging.unmap();
      this.pending = undefined;
    }
  }

  async debugReadCounts(scope: "neighborhoods" | "city"): Promise<Uint32Array> {
    const counts = scope === "city" ? this.cityCounts : this.counts;
    const staging = this.device.createBuffer({ size: counts.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(counts, 0, staging, 0, counts.size);
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return new Uint32Array(staging.getMappedRange()).slice();
    } finally {
      if (staging.mapState === "mapped") staging.unmap();
      staging.destroy();
    }
  }

  reset(): void {
    this.generation++;
    if (!this.pending?.reading) this.pending = undefined;
    this.latencyMs = undefined;
  }

  destroy(): void {
    this.reset();
    this.staging.destroy();
    this.plans.destroy();
    this.counts.destroy();
    this.roadByCell.destroy();
    this.cityCounts.destroy();
    this.engine.destroy();
  }
}
