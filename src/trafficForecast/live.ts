import { createForecastEngine, FORECAST_WINNER_BYTES } from "./gpu";
import type { ForecastEngine } from "./gpu";
import type { ForecastTopology } from "./model";
import { compileForecastPlans, MAX_FORECAST_CANDIDATES, PLAN_WORDS, SignalAction } from "./phase";
import type { PhaseState } from "./phase";
import { CORRIDOR_SIGNAL_TIMING } from "./signalControl";

export interface LiveForecastDecision {
  readonly tick: number;
  readonly candidateIndex: number;
  /** Actions in the topology's junctionNodeIds order. */
  readonly actions: readonly SignalAction[];
}

interface PendingDecision {
  readonly tick: number;
  readonly generation: number; // reset counter for when forecast was encoded. Discard if counter change sbefore readback finishes
  readonly candidateCount: number; // How many plans GPU evals
  reading: boolean;
}

export class LiveForecast {
  private pending?: PendingDecision;
  private generation = 0;
  private readonly counts: GPUBuffer;
  private readonly plans: GPUBuffer;
  private readonly staging: GPUBuffer;
  private readonly countBindings: readonly GPUBindGroup[];
  private readonly timings: ReadonlyArray<typeof CORRIDOR_SIGNAL_TIMING>;

  static async create(
    device: GPUDevice,
    topology: ForecastTopology,
    countPipeline: GPUComputePipeline,
    states: readonly GPUBuffer[],
  ): Promise<LiveForecast> {
    const engine = await createForecastEngine(device, topology);
    return new LiveForecast(device, engine, topology, countPipeline, states);
  }

  private constructor(
    private readonly device: GPUDevice,
    private readonly engine: ForecastEngine,
    topology: ForecastTopology,
    private readonly countPipeline: GPUComputePipeline,
    states: readonly GPUBuffer[],
  ) {
    this.timings = topology.junctionNodeIds.map(() => CORRIDOR_SIGNAL_TIMING);
    this.counts = device.createBuffer({ label: "Live road-cell counts", size: topology.cells.length * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.plans = device.createBuffer({ label: "Live forecast plans", size: MAX_FORECAST_CANDIDATES * PLAN_WORDS * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.staging = device.createBuffer({ label: "Live forecast winner readback", size: FORECAST_WINNER_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.countBindings = states.map(buffer => device.createBindGroup({
      layout: countPipeline.getBindGroupLayout(0),
      entries: [{ binding: 1, resource: { buffer } }, { binding: 13, resource: { buffer: this.counts } }],
    }));
  }

  get waiting(): boolean {
    return this.pending !== undefined;
  }

  encode(encoder: GPUCommandEncoder, tick: number, source: number, vehicleWorkgroups: number, signals: readonly PhaseState[]): void {
    const plans = compileForecastPlans(signals, this.timings);
    this.device.queue.writeBuffer(this.plans, 0, plans.words);

    encoder.clearBuffer(this.counts);
    if (vehicleWorkgroups > 0) {
      const pass = encoder.beginComputePass({ label: "Count vehicles by forecast cell" });
      pass.setPipeline(this.countPipeline);
      pass.setBindGroup(0, this.countBindings[source]);
      pass.dispatchWorkgroups(vehicleWorkgroups);
      pass.end();
    }

    this.engine.encode(encoder, "fused", { counts: this.counts, plans: this.plans, candidateCount: plans.candidateCount });
    encoder.copyBufferToBuffer(this.engine.winnerBuffer, 0, this.staging, 0, FORECAST_WINNER_BYTES);
    this.pending = { tick, generation: this.generation, candidateCount: plans.candidateCount, reading: false };
  }

  finish(apply: (decision: LiveForecastDecision) => void): Promise<LiveForecastDecision | undefined> | undefined {
    const pending = this.pending;
    if (!pending || pending.reading) return undefined;
    pending.reading = true;
    return this.readWinner(pending, apply);
  }

  private async readWinner(pending: PendingDecision, apply: (decision: LiveForecastDecision) => void) {
    try {
      await this.staging.mapAsync(GPUMapMode.READ);
      if (pending.generation !== this.generation) return;
      const words = new Uint32Array(this.staging.getMappedRange());
      const actions = Array.from(words.subarray(1, 1 + this.timings.length));
      if (words[0] >= pending.candidateCount || actions.some(action => action !== SignalAction.Hold && action !== SignalAction.RequestSwitch)) {
        throw new Error("The GPU returned an invalid forecast decision.");
      }
      const decision: LiveForecastDecision = { tick: pending.tick, candidateIndex: words[0], actions };
      apply(decision);
      return decision;
    } catch (error) {
      if (pending.generation === this.generation) throw error;
    } finally {
      if (this.staging.mapState === "mapped") this.staging.unmap();
      this.pending = undefined;
    }
  }

  async debugReadCounts(): Promise<Uint32Array> {
    const staging = this.device.createBuffer({ size: this.counts.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(this.counts, 0, staging, 0, this.counts.size);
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
  }

  destroy(): void {
    this.reset();
    this.staging.destroy();
    this.plans.destroy();
    this.counts.destroy();
    this.engine.destroy();
  }
}
