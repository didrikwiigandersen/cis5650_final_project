/** Optional GPU timestamps. Read only after submitting the frame's encoder. */
export class SchedulerProfiler {
  private readonly queries: GPUQuerySet;
  private readonly resolved: GPUBuffer;
  private samples = 0;

  constructor(private readonly device: GPUDevice) {
    if (!device.features.has("timestamp-query")) {
      throw new Error("Scheduler profiling requires the timestamp-query device feature.");
    }
    this.queries = device.createQuerySet({ type: "timestamp", count: 8 });
    this.resolved = device.createBuffer({ label: "Scheduler GPU timestamps", size: 4 * 256,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  }

  beginFrame(): void { this.samples = 0; }

  writes(slot: number): GPUComputePassTimestampWrites {
    this.samples = Math.max(this.samples, slot + 1);
    return { querySet: this.queries, beginningOfPassWriteIndex: slot * 2,
      endOfPassWriteIndex: slot * 2 + 1 };
  }

  resolve(encoder: GPUCommandEncoder, slot: number): void {
    encoder.resolveQuerySet(this.queries, slot * 2, 2, this.resolved, slot * 256);
  }

  async readMilliseconds(): Promise<number[]> {
    const count = this.samples;
    if (!count) return [];
    const staging = this.device.createBuffer({ size: count * 256,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.resolved, 0, staging, 0, count * 256);
    this.device.queue.submit([encoder.finish()]);
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const values = new BigUint64Array(staging.getMappedRange());
      return Array.from({ length: count }, (_, i) =>
        Number(values[i * 32 + 1] - values[i * 32]) / 1e6);
    } finally {
      if (staging.mapState === "mapped") staging.unmap();
      staging.destroy();
    }
  }

  destroy(): void { this.queries.destroy(); this.resolved.destroy(); }
}
