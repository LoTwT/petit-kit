import { expect, open, test } from "nsh/test";
import process from "process";
import { PetitBridge } from "petit-native";

interface BridgeEnvelope<T> {
  ok: boolean;
  data?: T;
  error?: { code: string; message: string; detail: unknown };
}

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

test("loads petit-native bridge on Windows viewport and independently verifies live vs mock env mode", async () => {
  // T1: Derive expected backend independently from host process.env (granted via nsh.json
  // capabilities.process.env) so a broken PETIT_BRIDGE_MOCK passthrough fails this test instead
  // of silently falling back to live assertions.
  const rawMockEnv = (process.env.PETIT_BRIDGE_MOCK ?? "").trim().toLowerCase();
  const expectMock = rawMockEnv === "1" || rawMockEnv === "true";
  const expectedBackend: "live" | "mock" = expectMock ? "mock" : "live";

  const app = await open("./App.tsx", { platform: "windows", width: 760 });
  const texts = app.texts();

  const statusLine = texts.find((t) => t.startsWith("Native Bridge: "));
  expect(statusLine).toBe(`Native Bridge: idle (${expectedBackend})`);

  const configLine = texts.find((t) => t.startsWith("Bridge Config: "));
  expect(configLine).toBeDefined();
  expect(configLine).toContain("Bridge Config: ok");

  const logsLine = texts.find((t) => t.startsWith("Bridge Logs: "));
  expect(logsLine).toBeDefined();
  expect(logsLine).toContain("latest_seq=");

  // Direct bridge contract check over the real NSH native module boundary.
  const bridge = new PetitBridge();
  const snap = JSON.parse(bridge.statusSnapshot()) as BridgeEnvelope<{
    phase: { kind: string };
    backend: "live" | "mock";
    starting: boolean;
    wedged: boolean;
    config_load_error: string | null;
  }>;
  expect(snap.ok).toBe(true);
  expect(snap.data?.phase.kind).toBe("idle");
  expect(snap.data?.backend).toBe(expectedBackend);
  expect(snap.data?.starting).toBe(false);
  expect(snap.data?.wedged).toBe(false);
  expect(snap.data?.config_load_error).toBeNull();

  // Strict JSON validation (R9) & readiness (H5) across both modes.
  const blankVal = JSON.parse(
    await bridge.validateTask("cooking", "   "),
  ) as BridgeEnvelope<unknown>;
  expect(blankVal.ok).toBe(false);
  expect(blankVal.error?.code).toBe("invalid_json");

  const readiness = JSON.parse(
    await bridge.refreshReadiness(),
  ) as BridgeEnvelope<{
    templates: { embedded_core_count: number };
    ort_dylib: { status: string; path: string | null; ready: boolean };
  }>;
  expect(readiness.ok).toBe(true);
  expect(readiness.data?.templates.embedded_core_count).toBe(10);

  // T1 / T1a: Match ort_dylib expectation against host PETIT_ORT_DYLIB / ORT_DYLIB_PATH using
  // the exact same whitespace-trimming fallback order as Rust `AssetPaths::resolve_with_env`.
  const customOrtDylib =
    process.env.PETIT_ORT_DYLIB?.trim() ||
    process.env.ORT_DYLIB_PATH?.trim() ||
    "";
  if (customOrtDylib === "") {
    expect(readiness.data?.ort_dylib.status).toBe("system_default");
    expect(readiness.data?.ort_dylib.ready).toBe(true);
  } else {
    expect(
      readiness.data?.ort_dylib.status === "custom_ready" ||
        readiness.data?.ort_dylib.status === "custom_missing",
    ).toBe(true);
    expect(readiness.data?.ort_dylib.path).not.toBeNull();
  }

  if (expectMock) {
    // PETIT_BRIDGE_MOCK=1 mode: verify full async startTask -> Running -> stopTask lifecycle
    // using `pond` with `null` config override (zero disk writes in repo workspace).
    const startRes = JSON.parse(
      await bridge.startTask("pond", null),
    ) as BridgeEnvelope<{ run_id: number }>;
    expect(startRes.ok).toBe(true);
    expect((startRes.data?.run_id ?? 0) >= 1).toBe(true);

    const runningSnap = JSON.parse(bridge.statusSnapshot()) as BridgeEnvelope<{
      phase: { kind: string };
    }>;
    expect(runningSnap.ok).toBe(true);
    expect(runningSnap.data?.phase.kind).toBe("running");

    const stopRes = JSON.parse(await bridge.stopTask()) as BridgeEnvelope<{
      stopped: boolean;
      timed_out: boolean;
      wedged: boolean;
    }>;
    expect(stopRes.ok).toBe(true);
    expect(stopRes.data?.stopped).toBe(true);
    expect(stopRes.data?.timed_out).toBe(false);
    expect(stopRes.data?.wedged).toBe(false);
  } else {
    // Default live mode: verify stopSync is safe on idle and logsAfter returns structured envelope.
    const logs = JSON.parse(bridge.logsAfter(0, 20)) as BridgeEnvelope<{
      entries: unknown[];
      latest_seq: number;
    }>;
    expect(logs.ok).toBe(true);
    expect(Array.isArray(logs.data?.entries)).toBe(true);

    const stopSync = JSON.parse(bridge.stopSync()) as BridgeEnvelope<{
      stopped: boolean;
      timed_out: boolean;
      wedged: boolean;
    }>;
    expect(stopSync.ok).toBe(true);
    expect(stopSync.data?.stopped).toBe(true);
    expect(stopSync.data?.wedged).toBe(false);
  }

  bridge.dispose();
});
