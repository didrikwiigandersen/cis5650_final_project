import { expect, test, type Page } from "@playwright/test";
import type { VehicleHarness } from "./harness";

type HarnessWindow = Window & { vehicleHarness: VehicleHarness };

async function ready(page: Page, spacing = 40) {
  await page.goto(`/tests/gpu/harness.html?spacing=${spacing}`);
  await page.waitForFunction(() => window.vehicleHarness || window.harnessError);
  const error = await page.evaluate(() => window.harnessError);
  expect(error, "Hardware WebGPU harness initialization").toBeUndefined();
}

test.beforeEach(async ({ page }) => {
  await ready(page);
});

test.afterEach(async ({ page }) => {
  expect(await page.evaluate(() => window.vehicleHarness?.errors ?? []), "Uncaptured WebGPU errors").toEqual([]);
});

test("uses hardware WebGPU and initializes finite, nonoverlapping vehicle bodies", async ({ page }, testInfo) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const state = await h.snapshot();
    return { hardware: h.hardware, count: h.count(), state };
  });
  expect(result.hardware.isFallbackAdapter).toBe(false);
  expect(result.count).toBe(20);
  expect(result.state.vehicles).toHaveLength(20);
  expect(result.state.finite).toBe(true);
  expect(result.state.validState).toBe(true);
  expect(result.state.overlaps).toEqual([]);
  await testInfo.attach("webgpu-adapter.json", {
    body: JSON.stringify(result.hardware, null, 2), contentType: "application/json",
  });
  console.info("Hardware WebGPU adapter:", result.hardware);
});

test("seeded reset is repeatable, admission is bounded, and zero population is valid", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const options = { count: 20, seed: 42, busFraction: 0.25 };
    const firstCounts = h.reset(options);
    const first = await h.snapshot();
    await h.advance(30);
    h.reset(options);
    const second = await h.snapshot();
    h.reset({ ...options, seed: 43 });
    const third = await h.snapshot();
    const saturated = h.reset({ ...options, count: 100_000 });
    h.reset({ ...options, count: 0 });
    await h.advance(4);
    return { firstCounts, first, second, third, saturated, empty: await h.snapshot(), count: h.count() };
  });
  expect(result.firstCounts).toMatchObject({ requested: 20, admitted: 20, cars: 15, buses: 5 });
  expect(result.first.vehicles).toEqual(result.second.vehicles);
  expect(result.first.vehicles).not.toEqual(result.third.vehicles);
  expect(result.saturated.admitted).toBeLessThan(result.saturated.requested);
  expect(result.saturated.admitted).toBeGreaterThan(0);
  expect(result.count).toBe(0);
  expect(result.empty.vehicles).toEqual([]);
});

test("accelerates on a free lane and keeps pause and four-substep frames deterministic", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const vehicle = { segmentId: 0, s: 15, speed: 0, type: 0 as const };
    h.load([vehicle]);
    await h.advance(60);
    const moved = await h.snapshot();
    const time = h.time();
    h.pause(true);
    await h.advance(20);
    const paused = await h.snapshot();
    const pausedTime = h.time();
    h.pause(false);
    h.load([vehicle]);
    await h.advance(1, 4 / 60);
    const combined = await h.snapshot();
    h.load([vehicle]);
    await h.advance(4);
    const separate = await h.snapshot();
    h.load([vehicle]);
    await h.advance(1, 5);
    const stalledTime = h.time();
    return { moved, paused, time, pausedTime, combined, separate, stalledTime };
  });
  expect(result.moved.vehicles[0].s).toBeGreaterThan(15);
  expect(result.moved.vehicles[0].speed).toBeGreaterThan(0);
  expect(result.paused.vehicles).toEqual(result.moved.vehicles);
  expect(result.pausedTime).toBe(result.time);
  expect(result.combined.vehicles).toEqual(result.separate.vehicles);
  expect(result.stalledTime).toBeCloseTo(4 / 60, 6);
});

test("brakes behind a red-light queue without bumper overlap", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const stopCenter = 40 - guard - 4.5 / 2;
    h.load([
      { segmentId: 0, s: stopCenter, speed: 0, type: 0 as const },
      { segmentId: 0, s: stopCenter - 8, speed: 6, type: 0 as const },
    ], { simulationTime: 13 });
    let minimumGap = Infinity;
    for (let i = 0; i < 180; i++) {
      await h.advance(1);
      const snapshot = await h.snapshot();
      minimumGap = Math.min(minimumGap, snapshot.vehicles[0].s - snapshot.vehicles[1].s - 4.5);
    }
    return { minimumGap, stopCenter, state: await h.snapshot() };
  });
  expect(result.minimumGap).toBeGreaterThanOrEqual(1.99);
  expect(result.state.vehicles[0].s).toBeLessThanOrEqual(result.stopCenter + 0.01);
  expect(result.state.vehicles[1].speed).toBeLessThan(0.1);
});

test("checks receiving space before granting an intersection", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const incoming = h.graph.segments.find((segment) => segment.fromNodeId === 3 && segment.toNodeId === 4)!;
    const outgoing = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 5)!;
    const stopCenter = incoming.length - guard - 2.25;
    const sufficientRear = guard + 4.5 + 2;
    const states = (difference: number) => [
      { segmentId: incoming.id, s: stopCenter, speed: 0, type: 0 as const, nextSegmentId: outgoing.id },
      { segmentId: outgoing.id, s: sufficientRear + 2.25 + difference, speed: 0, type: 0 as const },
    ];
    h.load(states(-0.05));
    await h.advance(1);
    const blocked = await h.snapshot();
    h.load(states(0.05));
    await h.advance(1);
    const admitted = await h.snapshot();
    return { blocked, admitted, stopCenter };
  });
  expect(result.blocked.vehicles[0].s).toBeLessThanOrEqual(result.stopCenter + 0.001);
  expect(result.admitted.vehicles[0].s).toBeGreaterThan(result.stopCenter);
});

test("arbitrates against the signal phase displayed at fixed-step boundaries", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const west = h.graph.segments.find((segment) => segment.fromNodeId === 3 && segment.toNodeId === 4)!;
    const north = h.graph.segments.find((segment) => segment.fromNodeId === 1 && segment.toNodeId === 4)!;
    const receiving = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 5)!;
    h.load([{ segmentId: west.id, s: west.length - guard - 2.25, nextSegmentId: receiving.id }],
      { simulationTime: 10 - 1 / 60 });
    await h.advance(1);
    const amber = await h.snapshot();
    h.load([{ segmentId: north.id, s: north.length - guard - 2.25, nextSegmentId: receiving.id }],
      { simulationTime: 13 - 1 / 60 });
    await h.advance(1);
    const green = await h.snapshot();
    return { amber, green };
  });
  expect(result.amber.simulationTime).toBeCloseTo(10, 6);
  expect(result.amber.junctionOwners[4]).toBeNull();
  expect(result.green.simulationTime).toBeCloseTo(13, 6);
  expect(result.green.junctionOwners[4]).toBe(0);
});

test("releases a bus at the exact reserved clearance behind a stationary receiving-lane car", async ({ page }) => {
  const guard = 3.5 + Math.hypot(6, 1.25) + 2;
  // This spacing puts the stopped car's rear exactly at D + busLength + gap.
  await ready(page, 2 * guard + 12 + 4.5 + 2);
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const outgoing = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 7)!;
    const next = h.graph.segments.find((segment) => segment.fromNodeId === 7 && segment.toNodeId === 6)!;
    h.load([
      { segmentId: outgoing.id, s: guard + 6 - 0.5, speed: 0.5, type: 1,
        nextSegmentId: next.id, ownedJunctionId: 4 },
      { segmentId: outgoing.id, s: outgoing.length - guard - 2.25, speed: 0, type: 0,
        nextSegmentId: next.id },
    ]);
    await h.advance(600);
    return { snapshot: await h.snapshot(), guard };
  });
  expect(result.snapshot.vehicles[1].speed).toBe(0);
  expect(result.snapshot.vehicles[0].s - 6).toBeGreaterThanOrEqual(result.guard - 0.001);
  expect(result.snapshot.vehicles[0].ownedJunctionId).toBeNull();
  expect(result.snapshot.junctionOwners[4]).toBeNull();
  expect(result.snapshot.overlaps).toEqual([]);
  expect(result.snapshot.validState).toBe(true);
});

test("serializes opposing requests that enter the same receiving lane", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const west = h.graph.segments.find((segment) => segment.fromNodeId === 3 && segment.toNodeId === 4)!;
    const east = h.graph.segments.find((segment) => segment.fromNodeId === 5 && segment.toNodeId === 4)!;
    const receiving = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 7)!;
    h.load([
      { segmentId: west.id, s: west.length - guard - 2.25, nextSegmentId: receiving.id },
      { segmentId: east.id, s: east.length - guard - 2.25, nextSegmentId: receiving.id },
    ]);
    const samples = [];
    for (let sample = 0; sample < 480; sample++) {
      await h.advance(5);
      samples.push(await h.snapshot());
    }
    return samples;
  });
  const observedOwners = new Set(result.map((snapshot) => snapshot.junctionOwners[4]));
  expect(observedOwners.has(0)).toBe(true);
  expect(observedOwners.has(1), "Both approaches must eventually receive permission").toBe(true);
  for (const snapshot of result) {
    expect(snapshot.vehicles.filter((vehicle) => vehicle.ownedJunctionId === 4).length).toBeLessThanOrEqual(1);
    expect(snapshot.overlaps).toEqual([]);
    expect(snapshot.finite).toBe(true);
    expect(snapshot.validState).toBe(true);
  }
});

test("a turning bus retains exclusive ownership across phase changes and clears stopped cars", async ({ page }) => {
  // A longer existing grid spacing fits a legitimate follower behind the bus.
  await ready(page, 80);
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const guard = 3.5 + Math.hypot(6, 1.25) + 2;
    const incoming = h.graph.segments.find((segment) => segment.fromNodeId === 3 && segment.toNodeId === 4)!;
    const outgoing = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 7)!;
    const perpendicular = h.graph.segments.find((segment) => segment.fromNodeId === 1 && segment.toNodeId === 4)!;
    const perpendicularExit = h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 3)!;
    h.load([
      { segmentId: incoming.id, s: incoming.length - guard - 6, type: 1, nextSegmentId: outgoing.id },
      { segmentId: perpendicular.id, s: perpendicular.length - guard - 2.25, type: 0 as const, nextSegmentId: perpendicularExit.id },
      { segmentId: incoming.id, s: incoming.length - guard - 6 - 10.25, type: 0,
        nextSegmentId: h.graph.segments.find((segment) => segment.fromNodeId === 4 && segment.toNodeId === 5)!.id },
    ], { simulationTime: 9.5 });
    const samples = [];
    for (let i = 0; i < 1_200; i++) {
      await h.advance(1);
      if (i % 5 === 0) samples.push(await h.snapshot());
    }
    return { samples, final: await h.snapshot(), incomingId: incoming.id, outgoingId: outgoing.id };
  });
  expect(result.final.vehicles[0].segmentId).not.toBe(result.incomingId);
  expect(result.samples.length).toBeGreaterThan(100);
  expect(result.samples.some((snapshot) => snapshot.vehicles[0].phase === 1), "Bus must actually traverse a connector").toBe(true);
  expect(result.samples.some((snapshot) => snapshot.simulationTime >= 13
    && snapshot.vehicles[0].ownedJunctionId === 4), "Bus must retain ownership when the perpendicular signal turns green").toBe(true);
  expect(result.final.vehicles[0].ownedJunctionId).not.toBe(4);
  expect(result.final.junctionOwners[4]).not.toBe(0);
  for (const snapshot of result.samples) {
    expect(snapshot.finite).toBe(true);
    expect(snapshot.validState).toBe(true);
    expect(snapshot.overlaps, `Vehicle body overlap at simulation tick ${snapshot.tick}`).toEqual([]);
    if (snapshot.vehicles[0].ownedJunctionId === 4) {
      expect(snapshot.junctionOwners[4]).toBe(0);
      expect(snapshot.vehicles[0].speed, "Junction traversal is capped at 3 m/s").toBeLessThanOrEqual(3.001);
      expect(snapshot.vehicles[1].ownedJunctionId).not.toBe(4);
      expect(snapshot.vehicles[2].ownedJunctionId).not.toBe(4);
    }
  }
  for (let i = 1; i < result.samples.length; i++) {
    for (let vehicle = 0; vehicle < result.samples[i].poses.length; vehicle++) {
      const previous = result.samples[i - 1].poses[vehicle];
      const current = result.samples[i].poses[vehicle];
      const distance = Math.hypot(current.x - previous.x, current.z - previous.z);
      expect(distance, "Five simulation steps must not teleport the vehicle").toBeLessThan(11.17 * 5 / 60 + 0.03);
    }
  }
});

test("mixed seeded traffic keeps finite valid state and separated bodies through repeated transitions", async ({ page }) => {
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const samples = [];
    for (let frame = 0; frame < 180; frame++) {
      await h.advance(10);
      samples.push(await h.snapshot());
    }
    return { samples, segmentCount: h.graph.segments.length };
  });
  for (const snapshot of result.samples) {
    expect(snapshot.finite).toBe(true);
    expect(snapshot.validState).toBe(true);
    expect(snapshot.overlaps, `Vehicle body overlap at simulation tick ${snapshot.tick}`).toEqual([]);
    for (const vehicle of snapshot.vehicles) {
      expect(vehicle.segmentId).toBeGreaterThanOrEqual(0);
      expect(vehicle.segmentId).toBeLessThan(result.segmentCount);
      expect(vehicle.nextSegmentId).toBeGreaterThanOrEqual(0);
      expect(vehicle.nextSegmentId).toBeLessThan(result.segmentCount);
      expect(Number.isFinite(vehicle.s) && Number.isFinite(vehicle.speed)).toBe(true);
      expect(vehicle.speed).toBeGreaterThanOrEqual(0);
      expect(vehicle.speed).toBeLessThanOrEqual(vehicle.typeId === 1 ? 8.901 : 11.171);
      if (vehicle.phase === 1) expect(vehicle.speed).toBeLessThanOrEqual(3.001);
    }
  }
});
