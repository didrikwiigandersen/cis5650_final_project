import { expect, test } from "@playwright/test";

const HARNESS_PATH = "/tests/benchmarks/forecast/harness.html";

const cases = [
  { name: "open", candidateCount: 16, winner: [14, 0, 0, 0], score: 230, delays: [6, 4] },
  { name: "full", candidateCount: 16, winner: [0, 1, 1, 0], score: 489, delays: [0, 0] },
  { name: "tie", candidateCount: 16, winner: [0, 1, 1, 0], score: 0, allCandidatesTie: true },
  { name: "merge", candidateCount: 16, winner: [0, 1, 1, 0], score: 120, allCandidatesTie: true },
  { name: "scale", candidateCount: 64 },
] as const;

for (const fixture of cases) {
  test(`forecast ${fixture.name} agrees with the reference and feeds a later GPU pass`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(HARNESS_PATH);
    await page.waitForFunction(() => typeof window.runForecastCheck === "function");
    const result = await page.evaluate((fixtureName) => window.runForecastCheck(fixtureName), fixture.name);

    expect(errors).toEqual([]);
    expect(await page.locator("canvas").count()).toBe(0);
    expect(result.candidateCount).toBe(fixture.candidateCount);
    expect(result.reference.scores).toHaveLength(fixture.candidateCount);
    expect(result.results.map(({ mode }) => mode)).toEqual(["baseline", "fused"]);

    if ("winner" in fixture) expect(result.reference.winner).toEqual(fixture.winner);
    if ("delays" in fixture) expect(result.winningDelays).toEqual(fixture.delays);
    if ("score" in fixture) expect(result.reference.scores[result.reference.winner[0]]).toBe(fixture.score);

    for (const mode of result.results) {
      expect(mode.winner).toEqual(result.reference.winner);
      expect(mode.consumedWinner).toEqual(result.reference.winner);
      if ("allCandidatesTie" in fixture) {
        expect(mode.scores).toEqual(new Array(fixture.candidateCount).fill(fixture.score));
      }
    }
  });
}
