import { expect, test } from "@playwright/test";
import type { VehicleHarness } from "./harness";
type HarnessWindow = Window & { vehicleHarness: VehicleHarness };

for (const topology of ["grid", "district"]) test(`${topology}: 2,000 integrated vehicles remain valid and separated for 60 seconds`, async ({ page }) => {
  test.setTimeout(180_000);
  await page.goto(`/tests/gpu/harness.html?topology=${topology}&blocks=16&spacing=65&vehicles=2000`);
  await page.waitForFunction(() => window.vehicleHarness || window.harnessError);
  expect(await page.evaluate(() => window.harnessError)).toBeUndefined();
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    const initial = await h.snapshot();
    const failures: string[] = [];
    for (let batch = 0; batch < 30; batch++) {
      await h.advance(120);
      const snapshot = await h.snapshot();
      if (!snapshot.validState || !snapshot.finite || snapshot.overlaps.length) {
        failures.push(`batch ${batch}: valid=${snapshot.validState}, finite=${snapshot.finite}, overlaps=${JSON.stringify(snapshot.overlaps.slice(0, 5))}`);
        break;
      }
    }
    const final = await h.snapshot();
    const transitions = final.vehicles.filter((v, id) => v.rngState !== initial.vehicles[id].rngState || v.phase === 1).length;
    return { failures, transitions, time: h.time(), count: h.count(), errors: h.errors };
  });
  expect(result.failures).toEqual([]);
  expect(result.errors).toEqual([]);
  expect(result.count).toBe(2000);
  expect(result.time).toBeCloseTo(60, 5);
  expect(result.transitions).toBeGreaterThan(1000);
});

test("one-way sink traffic stops safely without invalid route reads", async ({ page }) => {
  await page.goto("/tests/gpu/harness.html?sink=1&vehicles=6");
  await page.waitForFunction(() => window.vehicleHarness || window.harnessError);
  expect(await page.evaluate(() => window.harnessError)).toBeUndefined();
  const result = await page.evaluate(async () => {
    const h = (window as HarnessWindow).vehicleHarness;
    await h.advance(3600);
    return { snapshot: await h.snapshot(), errors: h.errors };
  });
  expect(result.errors).toEqual([]);
  expect(result.snapshot.validState).toBe(true);
  expect(result.snapshot.overlaps).toEqual([]);
  expect(result.snapshot.vehicles.every(v => v.phase === 0 && v.speed < 0.001)).toBe(true);
});
