import { expect, open, test } from "nsh/test";

test("renders Stage 0 DesktopTwin probe and handles taps", async () => {
  const app = await open("./App.tsx");
  expect(app.texts()).toContain("petit-kit · Stage 0 NSH Probe");
  expect(app.texts()).toContain("Interactive taps: 0");

  await app.press("Tap Check");
  await app.press("Tap Check");
  expect(app.texts()).toContain("Interactive taps: 2");

  await app.press("Reset");
  expect(app.texts()).toContain("Interactive taps: 0");
});
