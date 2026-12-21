import { expect, open, test } from "nsh/test";
import process from "process";
import { PetitBridge } from "petit-native";
import type { AppConfig, BridgeEnvelope } from "./src/types";

const WIN_DEFAULT = { platform: "windows" as const, width: 760, height: 620 };
const WIN_MIN = { platform: "windows" as const, width: 640, height: 520 };

interface RecordedCall {
  method: string;
  args: unknown[];
}

function readMockCalls(storage: Record<string, string>): RecordedCall[] {
  const raw = storage.mock_calls;
  if (!raw) return [];
  return JSON.parse(raw) as RecordedCall[];
}

// ============================================================================
// 1. Real Native Bridge End-to-End Tests (`App.tsx` + `PetitBridge`)
// ============================================================================

test("real App.tsx verifies live vs mock backend badge, 4 tabs, readiness, and bridge contract", async () => {
  const rawMockEnv = (process.env.PETIT_BRIDGE_MOCK ?? "").trim().toLowerCase();
  const expectMock = rawMockEnv === "1" || rawMockEnv === "true";
  const expectedBackend: "live" | "mock" = expectMock ? "mock" : "live";

  const app = await open("./App.tsx", WIN_DEFAULT);
  await app.wait(120);

  // Header status, hotkey badge, and H2 MOCK badge strictly gated on backend === "mock".
  expect(app.shows("status-phase-label")).toBe(true);
  expect(app.texts()).toContain("空闲");
  expect(app.texts()).toContain("急停 F10");
  expect(app.shows("mock-backend-badge")).toBe(expectMock);
  expect(app.shows("alert-banner")).toBe(false);

  // Tab 1: 自动做菜 (default active)
  expect(app.shows("panel-cooking")).toBe(true);
  expect(app.shows("cooking-max-rounds")).toBe(true);
  expect(app.shows("cooking-quality-blue")).toBe(true);
  expect(app.shows("cooking-auto-max-batch")).toBe(true);
  const cookReadiness = app.texts().find((t) => t.includes("内置 10 模板"));
  expect(cookReadiness).toBeDefined();

  // Tab 2: 池塘钓鱼
  await app.press("tab-pond");
  await app.wait(80);
  expect(app.shows("panel-pond")).toBe(true);
  expect(app.shows("pond-max-catches")).toBe(true);
  expect(app.shows("pond-max-duration")).toBe(true);
  expect(app.shows("pond-no-catch-timeout")).toBe(true);
  expect(app.texts()).toContain("开始 · 池塘钓鱼");

  // Tab 3: 海钓
  await app.press("tab-coastal");
  await app.wait(80);
  expect(app.shows("panel-coastal")).toBe(true);
  expect(app.shows("coastal-pier-bypass")).toBe(true);
  expect(app.texts()).toContain("开始 · 海钓");

  // Tab 4: 设置 (primary button remembers last selected task "海钓")
  await app.press("tab-settings");
  await app.wait(80);
  expect(app.shows("panel-settings")).toBe(true);
  expect(app.shows("settings-diagnostics-dir")).toBe(true);
  expect(app.shows("open-diagnostics-btn")).toBe(true);
  expect(app.shows("save-config-btn")).toBe(true);
  expect(app.shows("refresh-readiness-btn")).toBe(true);
  expect(app.shows("reset-config-btn")).toBe(true);
  expect(app.texts()).toContain("开始 · 海钓");
  expect(app.texts()).toContain("修改 ORT 路径需重启应用");

  // Direct native bridge contract checks (zero disk writes).
  const bridge = new PetitBridge();
  const snap = JSON.parse(bridge.statusSnapshot()) as BridgeEnvelope<{
    phase: { kind: string };
    backend: "live" | "mock";
    starting: boolean;
    wedged: boolean;
    config_load_error: string | null;
  }>;
  expect(snap.ok).toBe(true);
  if (snap.ok) {
    expect(snap.data.phase.kind).toBe("idle");
    expect(snap.data.backend).toBe(expectedBackend);
    expect(snap.data.starting).toBe(false);
    expect(snap.data.wedged).toBe(false);
    expect(snap.data.config_load_error).toBeNull();
  }

  const blankVal = JSON.parse(
    await bridge.validateTask("cooking", "   "),
  ) as BridgeEnvelope<unknown>;
  expect(blankVal.ok).toBe(false);
  if (!blankVal.ok) {
    expect(blankVal.error.code).toBe("invalid_json");
  }

  const readiness = JSON.parse(
    await bridge.refreshReadiness(),
  ) as BridgeEnvelope<{
    templates: { embedded_core_count: number };
    ort_dylib: { status: string; path: string | null; ready: boolean };
  }>;
  expect(readiness.ok).toBe(true);
  if (readiness.ok) {
    expect(readiness.data.templates.embedded_core_count).toBe(10);
    const customOrtDylib =
      process.env.PETIT_ORT_DYLIB?.trim() ||
      process.env.ORT_DYLIB_PATH?.trim() ||
      "";
    if (customOrtDylib === "") {
      expect(readiness.data.ort_dylib.status).toBe("system_default");
      expect(readiness.data.ort_dylib.ready).toBe(true);
      expect(app.texts()).toContain("系统默认");
    } else {
      expect(
        readiness.data.ort_dylib.status === "custom_ready" ||
          readiness.data.ort_dylib.status === "custom_missing",
      ).toBe(true);
    }
  }

  const stopSync = JSON.parse(bridge.stopSync()) as BridgeEnvelope<{
    stopped: boolean;
    wedged: boolean;
  }>;
  expect(stopSync.ok).toBe(true);
  if (stopSync.ok) {
    expect(stopSync.data.stopped).toBe(true);
    expect(stopSync.data.wedged).toBe(false);
  }
  bridge.dispose();
});

test("PETIT_BRIDGE_MOCK=1 real bridge E2E: start -> Running + controls locked + incremental logs -> stop without error banner", async () => {
  const rawMockEnv = (process.env.PETIT_BRIDGE_MOCK ?? "").trim().toLowerCase();
  const isMock = rawMockEnv === "1" || rawMockEnv === "true";
  if (!isMock) {
    return;
  }

  const app = await open("./src/testing/RealMockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(100);
  expect(app.shows("mock-backend-badge")).toBe(true);

  // Switch to 池塘钓鱼 (`pond` with null config override -> zero disk writes).
  await app.press("tab-pond");
  await app.wait(100);
  expect(app.enabled("primary-action-btn")).toBe(true);

  await app.press("primary-action-btn");
  await app.wait(180);

  // Running state: button turns to 立即停止, config controls disabled, timer visible, real logs received.
  expect(app.texts()).toContain("立即停止");
  expect(app.shows("running-elapsed")).toBe(true);
  expect(app.enabled("pond-max-catches")).toBe(false);
  expect(app.enabled("pond-patrol-water_edge")).toBe(false);
  expect(app.shows("log-empty-text")).toBe(false);

  // Stop via primary button -> returns cleanly without error banner (H6 normal stop).
  await app.press("primary-action-btn");
  await app.wait(180);

  expect(app.texts()).toContain("开始 · 池塘钓鱼");
  expect(app.shows("alert-banner")).toBe(false);
  expect(app.enabled("pond-max-catches")).toBe(true);
});

// ============================================================================
// 2. Isolated Injectable `PetitApp` State Machine Tests (Zero Disk Writes)
// ============================================================================

test("editing all tabs marks dirty, explicit save persists config, and dirty start passes configJson while clean start passes null", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { backend: "live" } },
  });
  await app.wait(80);
  expect(app.shows("mock-backend-badge")).toBe(false);

  // Clean start passes null configJson.
  expect(app.enabled("primary-action-btn")).toBe(true);
  await app.press("primary-action-btn");
  await app.wait(80);
  let calls = readMockCalls(app.storage());
  const firstStart = calls.find((c) => c.method === "startTask");
  expect(firstStart).toEqual({ method: "startTask", args: ["cooking", null] });

  // Stop so we can edit configs.
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("alert-banner")).toBe(false);

  // Edit 自动做菜: max_rounds -> 5 via NumberInput, max_quality -> purple, toggle auto_max_batch -> false.
  await app.clear("cooking-max-rounds");
  await app.wait(40);
  // Clearing a NumberInput must never write NaN and must disable Start until filled.
  expect(app.enabled("primary-action-btn")).toBe(false);
  expect(app.texts()).toContain("请输入有效数值");

  await app.type("cooking-max-rounds", "5");
  await app.submit("cooking-max-rounds");
  await app.press("cooking-quality-purple");
  await app.press("cooking-auto-max-batch");
  await app.wait(60);
  expect(app.enabled("primary-action-btn")).toBe(true);

  // Edit 池塘钓鱼: patrol_mode -> water_edge, route_mode -> turnaround, aim_mode -> direct_flick, target_quality -> gold_only.
  await app.press("tab-pond");
  await app.wait(60);
  await app.press("pond-quality-gold_only");
  await app.press("pond-patrol-water_edge");
  await app.press("pond-route-turnaround");
  await app.press("pond-aim-direct_flick");
  await app.wait(60);

  // Edit 海钓: toggle pier_bypass_enabled -> false.
  await app.press("tab-coastal");
  await app.wait(60);
  await app.press("coastal-pier-bypass");
  await app.wait(60);

  // Edit 设置: estop_vk -> F11 (0x7A), diagnostics_dir -> "custom_diag".
  await app.press("tab-settings");
  await app.wait(60);
  expect(app.shows("dirty-indicator")).toBe(true);
  expect(app.texts()).toContain("有未保存更改");

  await app.press("settings-estop-f11");
  await app.clear("settings-freeze-threshold");
  await app.type("settings-freeze-threshold", "2400");
  await app.submit("settings-freeze-threshold");
  await app.clear("settings-diagnostics-dir");
  await app.type("settings-diagnostics-dir", "custom_diag");
  await app.wait(60);

  // Explicit save persists all edited fields and clears dirty indicator.
  await app.press("save-config-btn");
  await app.wait(80);
  expect(app.shows("dirty-indicator")).toBe(false);
  expect(app.texts()).toContain("急停 F11");

  calls = readMockCalls(app.storage());
  const saveCall = calls.find((c) => c.method === "saveConfig");
  expect(saveCall).toBeDefined();
  const savedCfg = JSON.parse(saveCall!.args[0] as string) as AppConfig;
  expect(savedCfg.cooking.max_rounds).toBe(5);
  expect(savedCfg.cooking.max_quality).toBe("purple");
  expect(savedCfg.cooking.auto_max_batch).toBe(false);
  expect(savedCfg.pond.target_quality).toBe("gold_only");
  expect(savedCfg.pond.patrol_mode).toBe("water_edge");
  expect(savedCfg.pond.route_mode).toBe("turnaround");
  expect(savedCfg.pond.aim_mode).toBe("direct_flick");
  expect(savedCfg.coastal.pier_bypass_enabled).toBe(false);
  expect(savedCfg.estop_vk).toBe(0x7a);
  expect(savedCfg.freeze_threshold_ms).toBe(2400);
  expect(savedCfg.diagnostics_dir).toBe("custom_diag");

  // Make config dirty again (change estop back to F12) and press Start directly -> passes configJson!
  await app.press("settings-estop-f12");
  await app.wait(60);
  expect(app.shows("dirty-indicator")).toBe(true);

  await app.press("primary-action-btn");
  await app.wait(80);
  calls = readMockCalls(app.storage());
  const startCalls = calls.filter((c) => c.method === "startTask");
  expect(startCalls.length).toBe(2);
  expect(startCalls[1].args[0]).toBe("coastal");
  expect(typeof startCalls[1].args[1]).toBe("string");
  const dirtyStartedCfg = JSON.parse(startCalls[1].args[1] as string) as AppConfig;
  expect(dirtyStartedCfg.estop_vk).toBe(0x7b);
});

test("server validateTask blocker disables Start and displays blocker message (zero TSX rules)", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        validationBlockers: [
          {
            code: "custom_rust_rule",
            message: "Rust 引擎返回自定义阻断原因",
          },
        ],
      },
    },
  });
  await app.wait(100);

  expect(app.enabled("primary-action-btn")).toBe(false);
  expect(app.shows("validation-blockers")).toBe(true);
  const blockerText = app
    .texts()
    .find((t) => t.includes("custom_rust_rule") && t.includes("Rust 引擎返回自定义阻断原因"));
  expect(blockerText).toBeDefined();
});

test("SafetyStop and EngineError show dismissible Chinese banners with raw codes; normal stops show no banner", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startError: {
          code: "hdr_unsupported",
          message: "display is in HDR mode (white_nits=400.0); v1 requires SDR",
          detail: { white_nits: 400.0 },
        },
      },
    },
  });
  await app.wait(80);

  // EngineError (hdr_unsupported) -> dismissible error banner with Chinese title + raw code.
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("alert-banner")).toBe(true);
  expect(
    app.texts().some((t) => t.includes("HDR") && t.includes("hdr_unsupported")),
  ).toBe(true);

  await app.press("dismiss-alert-btn");
  await app.wait(40);
  expect(app.shows("alert-banner")).toBe(false);

  // Normal stops (focus_lost, user_requested, completed, hotkey) -> NO error banner!
  for (const kind of ["focus_lost", "user_requested", "completed", "hotkey"] as const) {
    await app.host.send("mock_cmd", {
      type: "set_stopped",
      reason: { kind },
    });
    await app.wait(90);
    expect(app.shows("alert-banner")).toBe(false);
  }

  // SafetyStop -> dismissible warning banner with raw code & detail.
  await app.host.send("mock_cmd", {
    type: "set_stopped",
    reason: {
      kind: "safety_stop",
      detail: { code: "backpack_full", message: "检测到背包已满，已安全停机" },
    },
  });
  await app.wait(90);
  expect(app.shows("alert-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("backpack_full"))).toBe(true);
  expect(app.texts().some((t) => t.includes("检测到背包已满"))).toBe(true);

  await app.press("dismiss-alert-btn");
  await app.wait(40);
  expect(app.shows("alert-banner")).toBe(false);
});

test("wedged state shows non-dismissible restart banner and locks Start and Save", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { wedged: true } },
  });
  await app.wait(100);

  expect(app.shows("wedged-banner")).toBe(true);
  expect(app.shows("dismiss-alert-btn")).toBe(false);
  expect(
    app.texts().some((t) => t.includes("后台线程未在限定时间内退出") && t.includes("请重启应用")),
  ).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(false);

  await app.press("tab-settings");
  await app.wait(60);
  expect(app.enabled("save-config-btn")).toBe(false);
  expect(app.enabled("reset-config-btn")).toBe(false);
});

test("corrupt petit-kit.json shows recovery banner and reset-corrupt-config-btn restores normal state", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        configLoadError: "parse petit-kit.json: unknown field `max_batches`",
      },
    },
  });
  await app.wait(100);

  expect(app.shows("config-load-error-banner")).toBe(true);
  expect(app.shows("reset-corrupt-config-btn")).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(false);
  expect(app.texts().some((t) => t.includes("max_batches"))).toBe(true);

  await app.press("reset-corrupt-config-btn");
  await app.wait(100);

  expect(app.shows("config-load-error-banner")).toBe(false);
  expect(app.enabled("primary-action-btn")).toBe(true);

  const calls = readMockCalls(app.storage());
  expect(calls.some((c) => c.method === "resetConfig")).toBe(true);
});

test("open diagnostics directory calls ensureDiagnosticsDir -> openPath and surfaces inline errors", async () => {
  const appOk = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await appOk.wait(80);
  await appOk.press("tab-settings");
  await appOk.wait(60);
  await appOk.press("open-diagnostics-btn");
  await appOk.wait(60);

  const okCalls = readMockCalls(appOk.storage());
  expect(okCalls.some((c) => c.method === "ensureDiagnosticsDir")).toBe(true);
  expect(okCalls.some((c) => c.method === "openPath" && c.args[0] === "/mock/diagnostics")).toBe(
    true,
  );
  expect(appOk.shows("diagnostics-dir-error")).toBe(false);

  const appErr = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { openPathError: "ERR_ACCESS_DENIED: outside granted root" } },
  });
  await appErr.wait(80);
  await appErr.press("tab-settings");
  await appErr.wait(60);
  await appErr.press("open-diagnostics-btn");
  await appErr.wait(60);

  expect(appErr.shows("diagnostics-dir-error")).toBe(true);
  expect(appErr.texts().some((t) => t.includes("ERR_ACCESS_DENIED"))).toBe(true);
});

test("LogPanel filters ALL/WARN+/ERROR, copies to clipboard, and clears view without dropping newer seq logs", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        initialLogs: [
          { level: "INFO", message: "info-entry-1" },
          { level: "WARN", message: "warn-entry-2" },
          { level: "ERROR", message: "error-entry-3" },
        ],
      },
    },
  });
  await app.wait(80);

  expect(app.texts()).toContain("info-entry-1");
  expect(app.texts()).toContain("warn-entry-2");
  expect(app.texts()).toContain("error-entry-3");

  // WARN+ filter
  await app.press("log-filter-warn");
  await app.wait(40);
  expect(app.texts()).not.toContain("info-entry-1");
  expect(app.texts()).toContain("warn-entry-2");
  expect(app.texts()).toContain("error-entry-3");

  // ERROR filter
  await app.press("log-filter-error");
  await app.wait(40);
  expect(app.texts()).not.toContain("warn-entry-2");
  expect(app.texts()).toContain("error-entry-3");

  // Copy visible (ERROR) logs to clipboard
  await app.press("log-copy-btn");
  await app.wait(40);
  expect(app.clipboard()).toContain("error-entry-3");

  // Back to ALL and clear UI view -> old entries gone, newer higher-seq log still appears!
  await app.press("log-filter-all");
  await app.press("log-clear-btn");
  await app.wait(40);
  expect(app.shows("log-empty-text")).toBe(true);

  await app.host.send("mock_cmd", {
    type: "push_log",
    level: "INFO",
    message: "fresh-after-clear-4",
  });
  await app.wait(100);
  expect(app.shows("log-empty-text")).toBe(false);
  expect(app.texts()).toContain("fresh-after-clear-4");
  expect(app.texts()).not.toContain("info-entry-1");
});

test("minimum window 640x520 renders cleanly with all core controls visible", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_MIN);
  await app.wait(80);

  expect(app.shows("primary-action-btn")).toBe(true);
  expect(app.shows("tab-cooking")).toBe(true);
  expect(app.shows("tab-pond")).toBe(true);
  expect(app.shows("tab-coastal")).toBe(true);
  expect(app.shows("tab-settings")).toBe(true);
  expect(app.shows("panel-cooking")).toBe(true);
  expect(app.shows("log-panel")).toBe(true);

  const headerBtn = app.layout("primary-action-btn");
  const logPanel = app.layout("log-panel");
  expect(headerBtn).not.toBeNull();
  expect(logPanel).not.toBeNull();
  expect((headerBtn?.width ?? 0) > 0).toBe(true);
  expect((logPanel?.height ?? 0) > 0).toBe(true);
  expect((headerBtn?.x ?? 0) + (headerBtn?.width ?? 0) <= 640).toBe(true);
  expect((logPanel?.y ?? 0) + (logPanel?.height ?? 0) <= 520).toBe(true);
});
