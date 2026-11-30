# Milestone 3 forecast engine

The forecast evaluates joint signal plans for two or three intersections over 60 one-second steps. The TypeScript reference and both WGSL paths share the same inputs. The baseline dispatches each step separately and stores state in GPU storage buffers. The fused path keeps a candidate’s forecast state in its workgroup. Both use the same GPU winner reduction.

The traffic model uses sending, receiving, conservation, and green gating. Kernel City jointly enumerates first-switch delays and scores queueing and spillback. The forecast starts from observed counts and models departures through capped exit movements. Live demand arrives through Rayyan’s simulator. [Hao et al., Sections 2.2 and 2.4](https://www.mdpi.com/2076-3417/16/19/9713)

## Headless demo and benchmark

```sh
npm ci
npm run build
npm run test:unit
GPU_HEADLESS=1 npm run test:gpu -- tests/gpu/forecast.spec.ts
GPU_HEADLESS=1 npm run benchmark:forecast
```

The runner requires Chrome with a hardware WebGPU adapter. It prints each scenario’s selected plan and timings and writes the report to `test-results/forecast/benchmark.json`. The wall-clock interval covers input upload, encoding, submission, and winner readback. Candidate forecasts per second divides the number of candidates evaluated by the total measured wall time. The optional GPU timestamps cover computation and winner reduction in a separate set of trials.

The two-junction demo changes only the count on the connecting block. At `1/10` vehicles the winner is candidate `14`, with delays `[6, 4]` and immediate actions `[Hold, Hold]`. At `10/10` the winner is candidate `0`, with delays `[0, 0]` and immediate actions `[RequestSwitch, RequestSwitch]`. The latter gives the downstream approach green after clearance while stopping additional feeds from the upstream approach. The three-junction case exercises 64 candidates.

## Live handoff

1. Build `ForecastTopology` with stable arrays for cells and movements and a dense `junctionNodeIds` mapping. The engine supports up to 64 cells, 256 movements, and three junctions. Cell positions determine the indexing of the GPU count buffer, and counts must fit the corresponding capacities. A junction index selects an entry in `junctionNodeIds`. The movement’s green mask uses bit 0 for east–west and bit 1 for north–south. A `null` junction index marks an ungated movement. A `null` destination marks an exit.
2. Use `resolveSignalPhase` for timing and feed the same current phase snapshot and timing rules to `compileForecastPlans`. For each plan the output contains one `u32` with first-action bits followed by 60 `u32` words with two green bits per junction. Clearance leaves both bits zero. Plan ordering is lexicographic by junction index, with the last junction varying fastest.
3. Every 120 fixed simulation ticks, aggregate the latest vehicle state into a `STORAGE` buffer of `u32` counts in cell order. Use phase state from that same decision boundary. Upload the compiled plan words to a `STORAGE` buffer. Give each in-flight decision a stable plan upload until its dispatch finishes.
4. Call `createForecastEngine(device, topology)` once per topology and `encode(encoder, "fused", { counts, plans, candidateCount })` after aggregation. The first `candidateCount` words of the `f32` score buffer contain the scores. The `u32[4]` winner record contains the candidate index followed by three action slots in junction order. `0` means hold or an unused slot, and `1` means request a switch. Consume or copy the result before another decision overwrites it. A host-phase controller can copy only the winner record to staging, apply it through `resolveSignalPhase`, and publish the resulting state to admission and signal rendering before the next traffic step. Destroy the engine after queued work completes.

The current fixture uses synthetic cells and provisional timings. Run the same parity check with Rayyan’s shared geometry and timing rules when they become available.
