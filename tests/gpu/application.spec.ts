import { expect, test } from "@playwright/test";

test("renders the city and integrates pause, camera, reset, validation, and capacity feedback", async ({ page }, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  await page.goto("/");
  await expect(page.locator("#pause")).toBeEnabled({ timeout: 30_000 });
  await expect(page.locator("#population")).toHaveText("Vehicles: 2,000 / 2,000 Cars: 1,800 Buses: 200");
  await expect(page.locator("#status")).toHaveAttribute("data-error", "false");
  const canvas = page.locator("#scene");
  await page.locator("#pause").click();
  await expect(page.locator("#simulation-clock")).toContainText("Paused");
  const pausedClock = await page.locator("#simulation-clock").innerText();
  const beforeCamera = await canvas.screenshot();
  await page.waitForTimeout(250);
  await expect(page.locator("#simulation-clock")).toHaveText(pausedClock);
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
  await page.keyboard.down("w");
  await page.waitForTimeout(250);
  await page.keyboard.up("w");
  const afterCamera = await canvas.screenshot();
  expect(afterCamera.equals(beforeCamera), "Camera should remain movable while traffic is paused").toBe(false);
  await expect(page.locator("#simulation-clock")).toHaveText(pausedClock);
  await page.screenshot({ path: testInfo.outputPath("kernel-city.png"), fullPage: true });

  await page.locator("#vehicle-count").fill("0");
  await page.locator("#reset").click();
  await expect(page.locator("#population")).toHaveText("Vehicles: 0 / 0 Cars: 0 Buses: 0");
  await expect(page.locator("#simulation-clock")).toHaveText("Paused: 0.0 s");

  await page.locator("#vehicle-count").fill("42");
  await page.locator("#bus-percent").fill("50");
  await page.locator("#population-seed").fill("77");
  await page.locator("#reset").click();
  await expect(page.locator("#population")).toHaveText("Vehicles: 42 / 42 Cars: 21 Buses: 21");

  await page.locator("#vehicle-count").fill("-1");
  await page.locator("#reset").click();
  expect(await page.locator("#vehicle-count").evaluate((input: HTMLInputElement) => input.checkValidity())).toBe(false);
  await expect(page.locator("#population")).toHaveText("Vehicles: 42 / 42 Cars: 21 Buses: 21");

  await page.locator("#vehicle-count").fill("100000");
  await page.locator("#reset").click();
  await expect(page.locator("#population")).toContainText("/ 100,000");
  await expect(page.locator("#status")).toContainText("did not fit");
  await page.locator("#pause").click();
  await expect(page.locator("#simulation-clock")).toContainText("Simulation");
  await expect(page.locator("#status")).toHaveAttribute("data-error", "false");
  expect(errors, "Browser and GPU shader validation errors").toEqual([]);
});
