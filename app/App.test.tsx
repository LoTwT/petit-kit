import { expect, open, test } from "nsh/test";

test("renders Stage 0 DesktopTwin probe and handles taps", async () => {
  const app = await open("./App.tsx", { platform: "windows", width: 760 });
  expect(app.texts()).toContain("petit-kit · Stage 0 NSH Probe");
  expect(app.texts()).toContain("Interactive taps: 0");

  await app.press("Tap Check");
  await app.press("Tap Check");
  expect(app.texts()).toContain("Interactive taps: 2");

  await app.press("Reset");
  expect(app.texts()).toContain("Interactive taps: 0");
});

test("loads petit-native bridge on Windows viewport and calls statusSnapshot, loadConfig, and logsAfter", async () => {
  const app = await open("./App.tsx", { platform: "windows", width: 760 });
  const texts = app.texts();

  const statusLine = texts.find((t) => t.startsWith("Native Bridge: "));
  expect(statusLine).toBeDefined();
  expect(
    statusLine === "Native Bridge: idle (live)" ||
      statusLine === "Native Bridge: idle (mock)",
  ).toBe(true);

  const configLine = texts.find((t) => t.startsWith("Bridge Config: "));
  expect(configLine).toBeDefined();
  expect(configLine).toContain("Bridge Config: ok");

  const logsLine = texts.find((t) => t.startsWith("Bridge Logs: "));
  expect(logsLine).toBeDefined();
  expect(logsLine).toContain("latest_seq=");
});
