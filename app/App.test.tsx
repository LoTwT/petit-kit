import { expect, open, test } from "nsh/test";
import process from "process";
import { PetitBridge } from "petit-native";
import { createFallbackConfig, parseEnvelope } from "./src/bridge";
import type {
  AppConfig,
  BridgeEnvelope,
  OrtDylibReadiness,
} from "./src/types";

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

function normalizePathForMatch(p: string): string {
  const slashed = p.replace(/\\/g, "/");
  return slashed.length > 1 ? slashed.replace(/\/+$/, "") : slashed;
}

function matchesModelsDirOverride(actualDir: string, overrideDir: string): boolean {
  const actual = normalizePathForMatch(actualDir);
  const expected = normalizePathForMatch(overrideDir);
  if (expected === "/") {
    return actual === "/";
  }
  return actual === expected || actual.endsWith(`/${expected}`);
}

// ============================================================================
// 1. Real Native Bridge End-to-End Tests (`App.tsx` + `PetitBridge`)
// ============================================================================

test("real App.tsx verifies live vs mock backend badge, 4 tabs, readiness, and bridge contract", async () => {
  const rawMockEnv = (process.env.PETIT_BRIDGE_MOCK ?? "").trim().toLowerCase();
  const expectMock = rawMockEnv === "1" || rawMockEnv === "true";
  const expectedBackend: "live" | "mock" = expectMock ? "mock" : "live";
  const customModelsDir = process.env.PETIT_MODELS_DIR?.trim() || "";
  const customOrtDylib =
    process.env.PETIT_ORT_DYLIB?.trim() ||
    process.env.ORT_DYLIB_PATH?.trim() ||
    "";

  const app = await open("./App.tsx", WIN_DEFAULT);
  await app.wait(120);

  // Header status, hotkey badge, and H2 MOCK badge strictly gated on backend === "mock".
  expect(app.shows("status-phase-label")).toBe(true);
  expect(app.texts()).toContain("空闲");
  expect(app.texts()).toContain("急停 F10");
  expect(app.shows("mock-backend-badge")).toBe(expectMock);
  expect(app.shows("alert-banner")).toBe(false);

  // Tab 1: 自动做菜 (default active; max_rounds=20 and hint 0 = 一直做到材料不足)
  expect(app.shows("panel-cooking")).toBe(true);
  expect(app.shows("cooking-max-rounds")).toBe(true);
  expect(app.shows("cooking-quality-blue")).toBe(true);
  expect(app.shows("cooking-auto-max-batch")).toBe(true);
  expect(app.texts()).toContain("0 = 一直做到材料不足");
  const cookReadiness = app.texts().find((t) => t.includes("内置 10 模板"));
  expect(cookReadiness).toBeDefined();

  // Tab 2: 池塘钓鱼 (default repo-root bundled models ready; custom PETIT_MODELS_DIR checked against readiness)
  await app.press("tab-pond");
  await app.wait(80);
  expect(app.shows("panel-pond")).toBe(true);
  expect(app.shows("pond-max-catches")).toBe(true);
  expect(app.shows("pond-max-duration")).toBe(true);
  expect(app.shows("pond-no-catch-timeout")).toBe(true);
  expect(app.shows("pond-readiness-summary")).toBe(true);
  const pondTabTexts = app.texts();
  expect(pondTabTexts).toContain("开始 · 池塘钓鱼");
  if (customModelsDir === "") {
    expect(pondTabTexts.some((t) => t.includes("池塘模型已就绪 (3/3)"))).toBe(
      true,
    );
  }

  // Tab 3: 海钓 (default repo-root bundled models ready; custom PETIT_MODELS_DIR checked against readiness)
  await app.press("tab-coastal");
  await app.wait(80);
  expect(app.shows("panel-coastal")).toBe(true);
  expect(app.shows("coastal-pier-bypass")).toBe(true);
  expect(app.shows("coastal-readiness-summary")).toBe(true);
  const coastalTabTexts = app.texts();
  expect(coastalTabTexts).toContain("开始 · 海钓");
  if (customModelsDir === "") {
    expect(
      coastalTabTexts.some((t) => t.includes("海钓模型已就绪 (3/3)")),
    ).toBe(true);
  }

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
    telemetry: unknown;
    backend: "live" | "mock";
    starting: boolean;
    wedged: boolean;
    config_load_error: string | null;
  }>;
  expect(snap.ok).toBe(true);
  if (snap.ok) {
    expect(snap.data.phase.kind).toBe("idle");
    expect(snap.data.telemetry).toBeNull();
    expect(snap.data.backend).toBe(expectedBackend);
    expect(snap.data.starting).toBe(false);
    expect(snap.data.wedged).toBe(false);
    expect(snap.data.config_load_error).toBeNull();
  }

  const daily = JSON.parse(bridge.fishingDailyReport()) as BridgeEnvelope<{
    game_day: string;
    reset_hour: number;
    hourly_slots: unknown[];
  }>;
  expect(daily.ok).toBe(true);
  if (daily.ok) {
    expect(daily.data.reset_hour).toBe(6);
    expect(Array.isArray(daily.data.hourly_slots)).toBe(true);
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
    pond_models: {
      dir: string;
      ready: boolean;
      files: Array<{ name: string; exists: boolean; non_empty: boolean }>;
    };
    coastal_models: {
      dir: string;
      ready: boolean;
      files: Array<{ name: string; exists: boolean; non_empty: boolean }>;
    };
    ort_dylib: { status: string; path: string | null; ready: boolean };
  }>;
  expect(readiness.ok).toBe(true);
  let pondModelsReady = false;
  let coastalModelsReady = false;
  if (readiness.ok) {
    expect(readiness.data.templates.embedded_core_count).toBe(10);
    expect(readiness.data.pond_models.files.length).toBe(3);
    expect(readiness.data.coastal_models.files.length).toBe(3);
    pondModelsReady = readiness.data.pond_models.ready;
    coastalModelsReady = readiness.data.coastal_models.ready;
    expect(pondModelsReady).toBe(
      readiness.data.pond_models.files.every((f) => f.exists && f.non_empty),
    );
    expect(coastalModelsReady).toBe(
      readiness.data.coastal_models.files.every((f) => f.exists && f.non_empty),
    );

    if (customModelsDir === "") {
      expect(pondModelsReady).toBe(true);
      expect(coastalModelsReady).toBe(true);
    } else {
      expect(
        matchesModelsDirOverride(
          readiness.data.pond_models.dir,
          customModelsDir,
        ),
      ).toBe(true);
      expect(
        normalizePathForMatch(readiness.data.coastal_models.dir),
      ).toBe(normalizePathForMatch(readiness.data.pond_models.dir));
      expect(
        pondTabTexts.some((t) =>
          t.includes(pondModelsReady ? "池塘模型已就绪 (3/3)" : "池塘模型缺失"),
        ),
      ).toBe(true);
      expect(
        coastalTabTexts.some((t) =>
          t.includes(
            coastalModelsReady ? "海钓模型已就绪 (3/3)" : "海钓模型缺失",
          ),
        ),
      ).toBe(true);
    }

    if (customOrtDylib === "") {
      const expectedDefaultOrtStatus =
        process.platform === "win32" ? "bundled_ready" : "system_default";
      expect(readiness.data.ort_dylib.status).toBe(expectedDefaultOrtStatus);
      expect(readiness.data.ort_dylib.ready).toBe(true);
      if (process.platform === "win32") {
        expect(app.texts().some((t) => t.includes("（内置已就绪）"))).toBe(true);
      } else {
        expect(app.texts()).toContain("系统默认");
      }
    } else {
      expect(
        readiness.data.ort_dylib.status === "custom_ready" ||
          readiness.data.ort_dylib.status === "custom_missing",
      ).toBe(true);
    }
  }

  // Verify default cooking config (max_rounds=20) AND max_rounds=0 without bag_full template both validate as valid: true.
  const loadedCfg = JSON.parse(bridge.loadConfig()) as BridgeEnvelope<{
    config: AppConfig;
  }>;
  expect(loadedCfg.ok).toBe(true);
  if (loadedCfg.ok) {
    expect(loadedCfg.data.config.cooking.max_rounds).toBe(20);
  }
  const cookingDefaultVal = JSON.parse(
    await bridge.validateTask("cooking", null),
  ) as BridgeEnvelope<{
    valid: boolean;
    blockers: Array<{ code: string; message: string }>;
    warnings: Array<{ code: string; message: string }>;
  }>;
  expect(cookingDefaultVal.ok).toBe(true);
  if (cookingDefaultVal.ok) {
    expect(cookingDefaultVal.data.valid).toBe(true);
    expect(cookingDefaultVal.data.blockers.length).toBe(0);
  }
  const unlimitedCookingCfg: AppConfig = {
    ...createFallbackConfig(),
    cooking: {
      ...createFallbackConfig().cooking,
      max_rounds: 0,
    },
  };
  const cookingUnlimitedVal = JSON.parse(
    await bridge.validateTask("cooking", JSON.stringify(unlimitedCookingCfg)),
  ) as BridgeEnvelope<{
    valid: boolean;
    blockers: Array<{ code: string; message: string }>;
    warnings: Array<{ code: string; message: string }>;
  }>;
  expect(cookingUnlimitedVal.ok).toBe(true);
  if (cookingUnlimitedVal.ok) {
    expect(cookingUnlimitedVal.data.valid).toBe(true);
    expect(cookingUnlimitedVal.data.blockers.length).toBe(0);
    expect(
      cookingUnlimitedVal.data.warnings.some(
        (w) => w.code === "bag_full_template_missing",
      ),
    ).toBe(true);
  }

  for (const taskKind of ["pond", "coastal"] as const) {
    const val = JSON.parse(
      await bridge.validateTask(taskKind, null),
    ) as BridgeEnvelope<{
      valid: boolean;
      blockers: Array<{ code: string; message: string }>;
    }>;
    expect(val.ok).toBe(true);
    if (val.ok) {
      const poolReady =
        taskKind === "pond" ? pondModelsReady : coastalModelsReady;
      const hasMissingModelBlocker = val.data.blockers.some(
        (b) => b.code === "model_files_missing",
      );
      expect(hasMissingModelBlocker).toBe(!poolReady);
      if (poolReady && customOrtDylib === "") {
        expect(val.data.valid).toBe(true);
        expect(val.data.blockers.length).toBe(0);
      } else if (!poolReady) {
        expect(val.data.valid).toBe(false);
      }
    }
  }

  expect(typeof bridge.openDiagnosticsDir).toBe("function");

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

  const customModelsDir = process.env.PETIT_MODELS_DIR?.trim() || "";
  const customOrtDylib =
    process.env.PETIT_ORT_DYLIB?.trim() ||
    process.env.ORT_DYLIB_PATH?.trim() ||
    "";

  const probe = new PetitBridge();
  const pondVal = JSON.parse(
    await probe.validateTask("pond", null),
  ) as BridgeEnvelope<{
    valid: boolean;
    blockers: Array<{ code: string; message: string }>;
  }>;
  probe.dispose();
  expect(pondVal.ok).toBe(true);
  const pondCanStart = pondVal.ok && pondVal.data.valid;
  if (customModelsDir === "" && customOrtDylib === "") {
    expect(pondCanStart).toBe(true);
  }

  const app = await open("./src/testing/RealMockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(100);
  expect(app.shows("mock-backend-badge")).toBe(true);

  // Switch to 池塘钓鱼 (`pond` with null config override -> zero disk writes).
  await app.press("tab-pond");
  await app.wait(100);

  if (!pondCanStart) {
    // External PETIT_MODELS_DIR / PETIT_ORT_DYLIB override points to missing assets:
    // verify UI faithfully surfaces blockers and disables Start without false failure.
    expect(app.enabled("primary-action-btn")).toBe(false);
    expect(app.shows("validation-blockers")).toBe(true);
    return;
  }

  expect(app.enabled("primary-action-btn")).toBe(true);

  await app.press("primary-action-btn");
  await app.wait(180);

  // Running state: button turns to 立即停止, config controls disabled, timer visible, real logs received.
  expect(app.texts()).toContain("立即停止");
  expect(app.shows("running-elapsed")).toBe(true);
  expect(app.enabled("pond-max-catches")).toBe(false);
  expect(app.enabled("pond-patrol-water_edge")).toBe(false);
  expect(app.enabled("pond-auto-eat")).toBe(false);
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

  // Edit 池塘钓鱼: patrol_mode -> water_edge, route_mode -> turnaround, aim_mode -> direct_flick, target_quality -> gold_only, auto_eat -> false.
  await app.press("tab-pond");
  await app.wait(60);
  await app.press("pond-quality-gold_only");
  await app.press("pond-patrol-water_edge");
  await app.press("pond-route-turnaround");
  await app.press("pond-aim-direct_flick");
  await app.press("pond-auto-eat");
  await app.wait(60);

  // Edit 海钓: toggle pier_bypass_enabled -> false, auto_eat -> false.
  await app.press("tab-coastal");
  await app.wait(60);
  await app.press("coastal-pier-bypass");
  await app.press("coastal-auto-eat");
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
  expect(savedCfg.pond.auto_eat).toBe(false);
  expect(savedCfg.coastal.pier_bypass_enabled).toBe(false);
  expect(savedCfg.coastal.auto_eat).toBe(false);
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
    .find(
      (t) =>
        t.includes("custom_rust_rule") &&
        t.includes("Rust 引擎返回自定义阻断原因"),
    );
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
  for (const kind of [
    "focus_lost",
    "user_requested",
    "completed",
    "hotkey",
  ] as const) {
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
    app
      .texts()
      .some((t) => t.includes("已触发输入急停，后台线程未及时退出，请重启应用。")),
  ).toBe(true);
  expect(
    app.texts().some((t) => t.includes("物理输入已解除保护")),
  ).toBe(false);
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

// ============================================================================
// 3. Astra Round 1 Regression Tests (R1–R9)
// ============================================================================

test("R1: preflight_hold allows immediate stop preemption without error banner", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { preflightHold: true } },
  });
  await app.wait(80);

  await app.press("primary-action-btn");
  await app.wait(40);

  // During preflight_hold, button immediately turns into enabled 立即停止.
  expect(app.texts()).toContain("立即停止");
  expect(app.enabled("primary-action-btn")).toBe(true);

  await app.press("primary-action-btn");
  await app.wait(100);

  const calls = readMockCalls(app.storage());
  expect(calls.some((c) => c.method === "stopTask")).toBe(true);
  expect(app.texts()).toContain("开始 · 自动做菜");
  expect(app.shows("alert-banner")).toBe(false);
});

test("R2: dirty start re-syncs savedConfig on both pre-persist and post-persist failures", async () => {
  // Case A: Pre-persist failure (Rust did NOT save B).
  const appPre = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startError: {
          code: "path_conflict",
          message: "calibration path conflict",
          persistBeforeFail: false,
        },
      },
    },
  });
  await appPre.wait(80);
  await appPre.press("tab-settings");
  await appPre.press("settings-estop-f11");
  await appPre.wait(50);
  expect(appPre.shows("dirty-indicator")).toBe(true);

  await appPre.press("primary-action-btn");
  await appPre.wait(80);
  // Pre-persist fail: savedConfig is still F10, draft kept as F11 -> still dirty.
  expect(appPre.shows("dirty-indicator")).toBe(true);

  // Revert draft back to F10 -> clean -> next start sends null.
  await appPre.host.send("mock_cmd", { type: "set_start_error", startError: null });
  await appPre.press("settings-estop-f10");
  await appPre.wait(50);
  expect(appPre.shows("dirty-indicator")).toBe(false);
  await appPre.press("primary-action-btn");
  await appPre.wait(80);
  const preStarts = readMockCalls(appPre.storage()).filter(
    (c) => c.method === "startTask",
  );
  expect(preStarts.length).toBe(2);
  expect(preStarts[1].args[1]).toBeNull();

  // Case B: Post-persist failure (Rust persisted F11 before hdr_unsupported).
  const appPost = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startError: {
          code: "hdr_unsupported",
          message: "HDR mode",
          detail: { white_nits: 400 },
          persistBeforeFail: true,
        },
      },
    },
  });
  await appPost.wait(80);
  await appPost.press("tab-settings");
  await appPost.press("settings-estop-f11");
  await appPost.wait(50);

  await appPost.press("primary-action-btn");
  await appPost.wait(80);
  // Post-persist fail: savedConfig re-synced to F11 -> draft F11 matches savedConfig -> not dirty.
  expect(appPost.shows("dirty-indicator")).toBe(false);

  // Now change draft back to F10 -> MUST become dirty and send configJson with F10 on next start!
  await appPost.host.send("mock_cmd", { type: "set_start_error", startError: null });
  await appPost.press("settings-estop-f10");
  await appPost.wait(50);
  expect(appPost.shows("dirty-indicator")).toBe(true);

  await appPost.press("primary-action-btn");
  await appPost.wait(80);
  const postStarts = readMockCalls(appPost.storage()).filter(
    (c) => c.method === "startTask",
  );
  expect(postStarts.length).toBe(2);
  expect(typeof postStarts[1].args[1]).toBe("string");
  const sentCfg = JSON.parse(postStarts[1].args[1] as string) as AppConfig;
  expect(sentCfg.estop_vk).toBe(0x79);
});

test("R3: unmount before first 250ms poll still calls stopSync and window close + cleanup is idempotent", async () => {
  // Part A: Start in preflight_hold with huge pollIntervalMs (5000ms) -> unmount immediately before any poll.
  const appUnmount = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { preflightHold: true, pollIntervalMs: 5000 } },
  });
  await appUnmount.wait(60);
  await appUnmount.press("primary-action-btn");
  await appUnmount.wait(20);
  await appUnmount.host.send("mock_cmd", { type: "unmount" });
  await appUnmount.wait(60);

  const unmountStopCalls = readMockCalls(appUnmount.storage()).filter(
    (c) => c.method === "stopSync",
  );
  expect(unmountStopCalls.length).toBe(1);

  // Part B: Window close (onClosePress) + unmount cleanup while running -> stopSync called exactly once.
  const appClose = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { pollIntervalMs: 5000 } },
  });
  await appClose.wait(60);
  await appClose.press("primary-action-btn");
  await appClose.wait(40);
  await appClose.window("main").pressClose();
  await appClose.host.send("mock_cmd", { type: "unmount" });
  await appClose.wait(60);

  const closeStopCalls = readMockCalls(appClose.storage()).filter(
    (c) => c.method === "stopSync",
  );
  expect(closeStopCalls.length).toBe(1);
});

test("R4: startTask code=stopped suppresses normal stop reasons and formats safety_stop consistently", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(80);

  for (const kind of ["hotkey", "user_requested", "focus_lost"] as const) {
    await app.host.send("mock_cmd", {
      type: "set_start_error",
      startError: {
        code: "stopped",
        message: `startup cancelled (${kind})`,
        detail: { kind },
      },
    });
    await app.press("primary-action-btn");
    await app.wait(60);
    expect(app.shows("alert-banner")).toBe(false);
  }

  // Structured safety_stop detail in code="stopped" -> structured SafetyStop warning banner.
  await app.host.send("mock_cmd", {
    type: "set_start_error",
    startError: {
      code: "stopped",
      message: "startup cancelled (safety_stop)",
      detail: {
        kind: "safety_stop",
        detail: { code: "backpack_full", message: "背包已满安全停机" },
      },
    },
  });
  await app.press("primary-action-btn");
  await app.wait(60);
  expect(app.shows("alert-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("安全停机 (backpack_full)"))).toBe(
    true,
  );
  expect(app.texts().some((t) => t.includes("背包已满安全停机"))).toBe(true);
  expect(app.texts().some((t) => t.includes("启动已取消"))).toBe(false);
});

test("R5: rebuilt Engine reusing run_id=1 still surfaces second SafetyStop without re-popping on polls", async () => {
  const safetyReason = {
    kind: "safety_stop" as const,
    detail: { code: "backpack_full", message: "第 N 次背包满" },
  };
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        resetRunIdOnSave: true,
        immediateStopOnStart: safetyReason,
      },
    },
  });
  await app.wait(80);

  // First run (run_id = 1) -> SafetyStop banner shown.
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("alert-banner")).toBe(true);

  // Dismiss and verify subsequent polls do NOT re-open banner.
  await app.press("dismiss-alert-btn");
  await app.wait(120);
  expect(app.shows("alert-banner")).toBe(false);

  // Save config -> Engine rebuilt -> run_id resets to 1.
  await app.press("tab-settings");
  await app.press("settings-estop-f11");
  await app.press("save-config-btn");
  await app.wait(80);

  // Second run (run_id = 1 again!) -> SafetyStop banner MUST appear again!
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("alert-banner")).toBe(true);

  // Dismiss again -> subsequent polls must NOT re-open it.
  await app.press("dismiss-alert-btn");
  await app.wait(120);
  expect(app.shows("alert-banner")).toBe(false);
});

test("R6: parseEnvelope rejects missing data, loadConfig failure locks Start with retry, readiness & poll errors surface and recover", async () => {
  // 1. parseEnvelope('{"ok":true}') missing data field -> invalid_json error.
  const malformed = parseEnvelope<unknown>('{"ok":true}');
  expect(malformed.ok).toBe(false);
  if (!malformed.ok) {
    expect(malformed.error.code).toBe("invalid_json");
  }

  // 2. Startup loadConfig failure (non config_load_error) -> config-unavailable-banner + disabled Start/Save + retry recovery.
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        loadConfigError: { code: "io_error", message: "transient read lock" },
        readinessError: { code: "io_error", message: "probe permission denied" },
      },
    },
  });
  await app.wait(90);

  expect(app.shows("config-unavailable-banner")).toBe(true);
  expect(app.shows("retry-load-config-btn")).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(false);
  expect(app.shows("readiness-error")).toBe(true);
  expect(app.texts().some((t) => t.includes("probe permission denied"))).toBe(
    true,
  );

  // Recover loadConfig + readiness and retry.
  await app.host.send("mock_cmd", {
    type: "set_load_config_error",
    loadConfigError: null,
  });
  await app.host.send("mock_cmd", {
    type: "set_readiness_error",
    readinessError: null,
  });
  await app.press("retry-load-config-btn");
  await app.wait(90);

  expect(app.shows("config-unavailable-banner")).toBe(false);
  expect(app.shows("readiness-error")).toBe(false);
  expect(app.enabled("primary-action-btn")).toBe(true);

  // 3. Transient polling failure shows poll-error-banner and clears automatically on recovery.
  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: { code: "internal", message: "bridge timeout" },
    logsError: null,
  });
  await app.wait(100);
  expect(app.shows("poll-error-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("bridge timeout"))).toBe(true);

  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: null,
    logsError: null,
  });
  await app.wait(100);
  expect(app.shows("poll-error-banner")).toBe(false);
});

test("R7: unsaved diagnostics_dir blocks open-diagnostics-btn, saved openDiagnosticsDir receives exact abs path, and error offers copy-path recovery", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(80);
  await app.press("tab-settings");
  await app.wait(60);

  // Edit diagnostics_dir without saving -> button disabled + dirty hint shown, openDiagnosticsDir NOT called.
  await app.clear("settings-diagnostics-dir");
  await app.type("settings-diagnostics-dir", "custom_diag");
  await app.wait(60);
  expect(app.enabled("open-diagnostics-btn")).toBe(false);
  expect(app.shows("diagnostics-dir-dirty-hint")).toBe(true);
  expect(app.texts()).toContain("诊断目录尚未保存，请先保存配置后再打开");
  expect(
    readMockCalls(app.storage()).some(
      (c) =>
        c.method === "openDiagnosticsDir" ||
        c.method === "ensureDiagnosticsDir",
    ),
  ).toBe(false);

  // Save config -> button enabled -> Rust openDiagnosticsDir succeeds with exact absolute path!
  await app.press("save-config-btn");
  await app.wait(80);
  expect(app.enabled("open-diagnostics-btn")).toBe(true);

  await app.press("open-diagnostics-btn");
  await app.wait(80);
  expect(app.shows("diagnostics-dir-error")).toBe(false);
  const successOpenCalls = readMockCalls(app.storage()).filter(
    (c) => c.method === "openDiagnosticsDir",
  );
  expect(successOpenCalls).toEqual([
    { method: "openDiagnosticsDir", args: ["/mock/custom_diag"] },
  ]);

  // Inject openDiagnosticsDir launcher error (with detail.path) -> shows error + copy-path recovery!
  await app.host.send("mock_cmd", {
    type: "set_open_path_error",
    openPathError: "spawn explorer.exe failed: permission denied",
  });
  await app.press("open-diagnostics-btn");
  await app.wait(80);
  expect(app.shows("diagnostics-dir-error")).toBe(true);
  expect(app.texts().some((t) => t.includes("/mock/custom_diag"))).toBe(true);
  expect(app.shows("copy-diagnostics-path-btn")).toBe(true);

  await app.press("copy-diagnostics-path-btn");
  await app.wait(50);
  expect(app.clipboard()).toBe("/mock/custom_diag");
});

test("R8: single-poll 250-log burst loses zero entries, UI caps at 500, and seq gap displays overflow notice", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        initialLogs: [{ level: "INFO", message: "seed-1" }],
      },
    },
  });
  await app.wait(80);

  // Burst 250 logs (seq 2..251, with seq 2 as ERROR) in one poll interval.
  await app.host.send("mock_cmd", {
    type: "push_log_burst",
    count: 250,
    startSeq: 2,
  });
  await app.wait(100);
  expect(app.shows("log-overflow-notice")).toBe(false);
  expect(app.texts()).toContain("burst-msg-2");
  expect(app.texts()).toContain("burst-msg-251");

  // Push another 300 logs (seq 252..551) -> total 551 > 500 UI cap -> capped at 500.
  await app.host.send("mock_cmd", {
    type: "push_log_burst",
    count: 300,
    startSeq: 252,
  });
  await app.wait(100);
  expect(app.texts()).toContain("500");
  expect(app.texts()).toContain("burst-msg-551");
  expect(app.texts()).not.toContain("seed-1");

  // Simulate ring-buffer overflow gap (seq jumps from 551 to 600 -> 48 skipped).
  await app.host.send("mock_cmd", {
    type: "push_log",
    level: "WARN",
    message: "after-gap-600",
    startSeq: 600,
  });
  await app.wait(100);
  expect(app.shows("log-overflow-notice")).toBe(true);
  expect(
    app.texts().some((t) => t.includes("已跳过 48 条超出环形缓冲区的历史日志")),
  ).toBe(true);

  // Clearing UI view resets overflow notice and keeps receiving newer logs.
  await app.press("log-clear-btn");
  await app.wait(50);
  expect(app.shows("log-overflow-notice")).toBe(false);
  expect(app.shows("log-empty-text")).toBe(true);
  await app.host.send("mock_cmd", {
    type: "push_log",
    level: "INFO",
    message: "fresh-after-clear-601",
  });
  await app.wait(100);
  expect(app.texts()).toContain("fresh-after-clear-601");
});

test("R9: LogPanel shows failure feedback when Clipboard.writeText returns failed and copies only filtered ERROR entries", async () => {
  // Part A: Clipboard returns "failed" -> displays 复制失败 (never 已复制).
  const appFail = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        clipboardResult: "failed",
        initialLogs: [{ level: "ERROR", message: "clip-fail-entry" }],
      },
    },
  });
  await appFail.wait(80);
  await appFail.press("log-copy-btn");
  await appFail.wait(50);
  expect(appFail.texts()).toContain("复制失败");
  expect(appFail.texts()).not.toContain("已复制");

  // Part B: Filtering to ERROR copies ONLY ERROR entries (excludes INFO and WARN).
  const appFilter = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        initialLogs: [
          { level: "INFO", message: "info-only-1" },
          { level: "WARN", message: "warn-only-2" },
          { level: "ERROR", message: "error-only-3" },
        ],
      },
    },
  });
  await appFilter.wait(80);

  await appFilter.press("log-filter-warn");
  await appFilter.wait(40);
  expect(appFilter.texts()).not.toContain("info-only-1");
  expect(appFilter.texts()).toContain("warn-only-2");

  await appFilter.press("log-filter-error");
  await appFilter.wait(40);
  expect(appFilter.texts()).not.toContain("warn-only-2");
  expect(appFilter.texts()).toContain("error-only-3");

  await appFilter.press("log-copy-btn");
  await appFilter.wait(50);
  const copied = appFilter.clipboard() ?? "";
  expect(copied).toContain("error-only-3");
  expect(copied).not.toContain("info-only-1");
  expect(copied).not.toContain("warn-only-2");
});

// ============================================================================
// 4. Astra Round 2 Regression Tests (RR1–RR5)
// ============================================================================

test("RR1: quitRequest engages synchronous quit lock blocking Start/Save/Reset/editing and controls exact stopSync call count", async () => {
  // Part A: Idle state + delayed stopTask -> quitRequest immediately locks Start, editing, Save, and Reset.
  const appIdle = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: { stopTaskDelayMs: 220 } },
  });
  await appIdle.wait(80);
  expect(appIdle.enabled("primary-action-btn")).toBe(true);
  expect(appIdle.enabled("cooking-max-rounds")).toBe(true);
  expect(appIdle.enabled("cooking-quality-purple")).toBe(true);

  const quitPromise = appIdle.quitRequest();
  await appIdle.wait(30);
  expect(appIdle.enabled("primary-action-btn")).toBe(false);
  expect(appIdle.enabled("cooking-max-rounds")).toBe(false);
  expect(appIdle.enabled("cooking-quality-purple")).toBe(false);
  await expect(appIdle.press("primary-action-btn")).rejects.toMatchObject({
    code: "ERR_NSH_TEST_DISABLED",
  });

  // Switch to Settings tab while quitRequest is still awaiting stopTask -> Save & Reset must be disabled.
  await appIdle.press("tab-settings");
  await appIdle.wait(20);
  expect(appIdle.enabled("save-config-btn")).toBe(false);
  expect(appIdle.enabled("reset-config-btn")).toBe(false);
  expect(appIdle.enabled("settings-estop-f11")).toBe(false);

  await quitPromise;
  await appIdle.host.send("mock_cmd", { type: "unmount" });
  await appIdle.wait(40);
  const idleCalls = readMockCalls(appIdle.storage());
  expect(idleCalls.some((c) => c.method === "startTask")).toBe(false);
  expect(idleCalls.filter((c) => c.method === "stopTask").length).toBe(1);
  // Clean idle stopTask completed with stopped=true -> exitStopDone=true -> stopSync called 0 times.
  expect(idleCalls.filter((c) => c.method === "stopSync").length).toBe(0);

  // Part B: Concurrent in-flight preflight start when stopTask returns stale stopped=true ->
  // quitRequest must NOT set exitStopDone=true, so quit/cleanup invokes stopSync() exactly once.
  const appPreflight = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        preflightHold: true,
        stopTaskDelayMs: 40,
        stopTaskIgnoresPendingStart: true,
      },
    },
  });
  await appPreflight.wait(80);
  await appPreflight.press("primary-action-btn");
  await appPreflight.wait(20);
  await appPreflight.quitRequest();
  await appPreflight.host.send("mock_cmd", { type: "unmount" });
  await appPreflight.wait(60);

  const preflightCalls = readMockCalls(appPreflight.storage());
  expect(preflightCalls.filter((c) => c.method === "stopTask").length).toBe(1);
  expect(preflightCalls.filter((c) => c.method === "stopSync").length).toBe(1);
});

test("RR2: statusPollError locks Start/Save when idle, and keeps Stop clickable after confirmed startTask ok", async () => {
  // Part A: Idle + statusSnapshot error -> Start and Save are disabled (true run state unknown).
  const appIdleErr = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await appIdleErr.wait(80);
  expect(appIdleErr.enabled("primary-action-btn")).toBe(true);

  await appIdleErr.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: { code: "internal", message: "snapshot timeout" },
    logsError: null,
  });
  await appIdleErr.wait(90);
  expect(appIdleErr.shows("poll-error-banner")).toBe(true);
  expect(appIdleErr.enabled("primary-action-btn")).toBe(false);

  await appIdleErr.press("tab-settings");
  await appIdleErr.wait(40);
  expect(appIdleErr.enabled("save-config-btn")).toBe(false);
  expect(appIdleErr.enabled("reset-config-btn")).toBe(false);

  // Part B: startTask succeeds, then statusSnapshot fails continuously -> primary button stays clickable 立即停止!
  const appRunErr = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        statusFailAfterStart: {
          code: "internal",
          message: "status channel broken",
        },
      },
    },
  });
  await appRunErr.wait(80);
  await appRunErr.press("primary-action-btn");
  await appRunErr.wait(100);

  expect(appRunErr.shows("poll-error-banner")).toBe(true);
  expect(appRunErr.texts()).toContain("立即停止");
  expect(appRunErr.enabled("primary-action-btn")).toBe(true);

  // Clicking 立即停止 truly invokes stopTask() even while statusSnapshot is failing!
  await appRunErr.press("primary-action-btn");
  await appRunErr.wait(80);
  const runErrCalls = readMockCalls(appRunErr.storage());
  expect(runErrCalls.some((c) => c.method === "stopTask")).toBe(true);
});

test("RR3: dismissed historical SafetyStop never re-pops during starting=true pre-publish or pre-publish start failure", async () => {
  const safetyReason = {
    kind: "safety_stop" as const,
    detail: { code: "backpack_full", message: "历史背包已满" },
  };
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        immediateStopOnStart: safetyReason,
      },
    },
  });
  await app.wait(80);

  // First run triggers SafetyStop -> user dismisses banner.
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("alert-banner")).toBe(true);
  await app.press("dismiss-alert-btn");
  await app.wait(60);
  expect(app.shows("alert-banner")).toBe(false);

  // Next launch stays in pre-publish (`starting = true` while snapshot still reports historical Stopped).
  await app.host.send("mock_cmd", {
    type: "set_prepublish_hold",
    startPrePublishHold: true,
  });
  await app.press("primary-action-btn");
  await app.wait(150);
  // Historical SafetyStop MUST NOT re-pop during pre-publish polls!
  expect(app.shows("alert-banner")).toBe(false);

  // Pre-publish start is cancelled before publishing a new RunHandle -> historical SafetyStop still MUST NOT re-pop!
  await app.host.send("mock_cmd", {
    type: "resolve_prepublish",
    resolvePrePublish: {
      ok: false,
      error: {
        code: "stopped",
        message: "startup cancelled",
        detail: { kind: "user_requested" },
      },
    },
  });
  await app.wait(120);
  expect(app.shows("alert-banner")).toBe(false);
});

test("RR4: retrying failed loadConfig after dirty start preserves user draft and keeps isDirty accurate", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startError: {
          code: "path_conflict",
          message: "calibration path conflict",
          persistBeforeFail: false,
        },
      },
    },
  });
  await app.wait(80);

  // Change estop F10 -> F11 (dirty draft).
  await app.press("tab-settings");
  await app.press("settings-estop-f11");
  await app.wait(50);
  expect(app.shows("dirty-indicator")).toBe(true);

  // Inject transient loadConfig failure so post-dirty-start baseline reload fails too.
  await app.host.send("mock_cmd", {
    type: "set_load_config_error",
    loadConfigError: { code: "io_error", message: "transient reload lock" },
  });
  await app.press("primary-action-btn");
  await app.wait(80);
  expect(app.shows("config-unavailable-banner")).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(false);

  // Clear both errors and click 重试加载 -> savedConfig reloads F10 while draft F11 is preserved!
  await app.host.send("mock_cmd", {
    type: "set_load_config_error",
    loadConfigError: null,
  });
  await app.host.send("mock_cmd", {
    type: "set_start_error",
    startError: null,
  });
  await app.press("retry-load-config-btn");
  await app.wait(90);

  expect(app.shows("config-unavailable-banner")).toBe(false);
  expect(app.shows("dirty-indicator")).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(true);

  // Starting now must send configJson containing the preserved F11 draft (0x7A)!
  await app.press("primary-action-btn");
  await app.wait(80);
  const startCalls = readMockCalls(app.storage()).filter(
    (c) => c.method === "startTask",
  );
  expect(startCalls.length).toBe(2);
  expect(typeof startCalls[1].args[1]).toBe("string");
  const sentCfg = JSON.parse(startCalls[1].args[1] as string) as AppConfig;
  expect(sentCfg.estop_vk).toBe(0x7a);
});

test("RR5: first ring-buffer overflow starting from empty logs (latest_seq=0) displays exact skipped count", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        initialLogs: [],
      },
    },
  });
  await app.wait(80);
  expect(app.shows("log-empty-text")).toBe(true);
  expect(app.shows("log-overflow-notice")).toBe(false);

  // Burst 600 logs from seq 1..600 -> 512-entry native ring keeps seq 89..600 -> 88 skipped!
  await app.host.send("mock_cmd", {
    type: "push_log_burst",
    count: 600,
    startSeq: 1,
  });
  await app.wait(100);

  expect(app.shows("log-overflow-notice")).toBe(true);
  expect(
    app.texts().some((t) => t.includes("已跳过 88 条超出环形缓冲区的历史日志")),
  ).toBe(true);
  expect(app.texts()).toContain("burst-msg-600");
});

// ============================================================================
// 5. Astra Round 3 Regression Tests (R3-1, R3-2)
// ============================================================================

test("R3-1: authoritative stopTask response reconciles cached running status when statusSnapshot keeps failing", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(80);

  // Start task and let polling observe cached `running` state.
  await app.press("primary-action-btn");
  await app.wait(90);
  expect(app.texts().some((t) => t.startsWith("运行中"))).toBe(true);
  expect(app.texts()).toContain("立即停止");

  // Inject persistent statusSnapshot failures while running.
  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: { code: "internal", message: "status poll broken" },
    logsError: null,
  });
  await app.wait(90);
  expect(app.shows("poll-error-banner")).toBe(true);
  expect(app.enabled("primary-action-btn")).toBe(true);

  // Stop succeeds with authoritative phase={kind:"stopped", reason:{kind:"user_requested"}} while
  // subsequent statusSnapshot() calls continue failing.
  await app.press("primary-action-btn");
  await app.wait(120);

  // Header must leave `运行中` and `立即停止` immediately, showing `已停止 · 手动停止`.
  expect(app.texts()).toContain("已停止 · 手动停止");
  expect(app.texts()).not.toContain("立即停止");
  expect(app.texts().some((t) => t.startsWith("运行中"))).toBe(false);
  expect(app.shows("alert-banner")).toBe(false);

  // Start & Save must remain disabled while statusError is active, preventing duplicate stopTask calls.
  expect(app.enabled("primary-action-btn")).toBe(false);
  await expect(app.press("primary-action-btn")).rejects.toMatchObject({
    code: "ERR_NSH_TEST_DISABLED",
  });
  await app.press("tab-settings");
  await app.wait(40);
  expect(app.enabled("save-config-btn")).toBe(false);

  const stopCalls = readMockCalls(app.storage()).filter(
    (c) => c.method === "stopTask",
  );
  expect(stopCalls.length).toBe(1);
});

test("R3-2: stale historical Stopped(UserRequested) snapshot never swallows a new startTask SafetyStop and recovery poll does not re-pop it", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(80);

  // Seed historical Stopped(UserRequested) and let poll record its handledStopKey.
  await app.host.send("mock_cmd", {
    type: "set_stopped",
    reason: { kind: "user_requested" },
  });
  await app.wait(90);
  expect(app.texts()).toContain("已停止 · 手动停止");
  expect(app.shows("alert-banner")).toBe(false);

  // Next launch fails with code="stopped" carrying a NEW SafetyStop("no_stamina") while
  // statusSnapshot starts failing simultaneously (so cached status stays historical UserRequested).
  const staminaReason = {
    kind: "safety_stop" as const,
    detail: { code: "no_stamina", message: "体力耗尽" },
  };
  await app.host.send("mock_cmd", {
    type: "set_start_error",
    startError: {
      code: "stopped",
      message: "startup cancelled (safety_stop)",
      detail: staminaReason,
      backendStoppedReason: staminaReason,
      triggerStatusError: { code: "internal", message: "snapshot temporarily unavailable" },
    },
  });

  await app.press("primary-action-btn");
  await app.wait(90);

  // New SafetyStop banner MUST appear (never swallowed by stale historical UserRequested!).
  expect(app.shows("alert-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("no_stamina"))).toBe(true);
  expect(app.texts().some((t) => t.includes("体力耗尽"))).toBe(true);

  // Dismiss banner, then recover statusSnapshot returning the same SafetyStop -> must NOT re-pop!
  await app.press("dismiss-alert-btn");
  await app.wait(40);
  expect(app.shows("alert-banner")).toBe(false);

  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: null,
    logsError: null,
  });
  await app.wait(120);
  expect(app.shows("poll-error-banner")).toBe(false);
  expect(app.texts()).toContain("已停止 · 安全停机");
  expect(app.shows("alert-banner")).toBe(false);
});

// ============================================================================
// 6. Astra Round 4 Regression Test (R4-1)
// ============================================================================

test("R4-1: SafetyStop surfaced and dismissed during in-flight startTask is never re-popped when delayed startTask settles with the same reason", async () => {
  const staminaReason = {
    kind: "safety_stop" as const,
    detail: { code: "no_stamina", message: "体力耗尽:需补给" },
  };
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startPrePublishHold: true,
      },
    },
  });
  await app.wait(80);

  // Start task while Promise stays pending (`startPrePublishHold = true`).
  await app.press("primary-action-btn");
  await app.wait(30);

  // Periodic poll observes SafetyStop(no_stamina) first and displays the banner.
  await app.host.send("mock_cmd", {
    type: "set_stopped",
    reason: staminaReason,
  });
  await app.wait(100);
  expect(app.shows("alert-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("no_stamina"))).toBe(true);

  // User explicitly dismisses the banner while startTask Promise is still pending.
  await app.press("dismiss-alert-btn");
  await app.wait(40);
  expect(app.shows("alert-banner")).toBe(false);

  // Delayed startTask Promise settles with the exact same SafetyStop reason -> MUST NOT re-pop!
  await app.host.send("mock_cmd", {
    type: "resolve_prepublish",
    resolvePrePublish: {
      ok: false,
      error: {
        code: "stopped",
        message: "startup cancelled (safety_stop)",
        detail: staminaReason,
      },
    },
  });
  await app.wait(120);
  expect(app.shows("alert-banner")).toBe(false);
});

// ============================================================================
// 7. Astra Round 5 Regression Test (R5-1)
// ============================================================================

test("R5-1: SafetyStop dismissed during in-flight startTask stays dismissed even when statusSnapshot fails before delayed startTask settles", async () => {
  const staminaReason = {
    kind: "safety_stop" as const,
    detail: { code: "no_stamina", message: "体力耗尽:需补给" },
  };
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        startPrePublishHold: true,
      },
    },
  });
  await app.wait(80);

  await app.press("primary-action-btn");
  await app.wait(30);

  // Poll surfaces SafetyStop(no_stamina) during this in-flight start, and user dismisses it.
  await app.host.send("mock_cmd", {
    type: "set_stopped",
    reason: staminaReason,
  });
  await app.wait(100);
  expect(app.shows("alert-banner")).toBe(true);
  await app.press("dismiss-alert-btn");
  await app.wait(40);
  expect(app.shows("alert-banner")).toBe(false);

  // Status polling degrades BEFORE delayed startTask settles with the same SafetyStop.
  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: { code: "internal", message: "status poll lost" },
    logsError: null,
  });
  await app.host.send("mock_cmd", {
    type: "resolve_prepublish",
    resolvePrePublish: {
      ok: false,
      error: {
        code: "stopped",
        message: "startup cancelled (safety_stop)",
        detail: staminaReason,
      },
    },
  });
  await app.wait(120);

  // Poll error banner is visible, while the already-dismissed SafetyStop banner NEVER re-pops.
  expect(app.shows("poll-error-banner")).toBe(true);
  expect(app.shows("alert-banner")).toBe(false);
});

// ============================================================================
// 8. Stage 3 Follow-up Hardening Regression Tests (F-UI-1..5)
// ============================================================================

test("F-UI-1: logsError alone shows poll-error-banner without locking Start, Save, Reset, or editing, and clears on recovery", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", WIN_DEFAULT);
  await app.wait(80);

  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: null,
    logsError: { code: "internal", message: "log ring read failed" },
  });
  await app.wait(90);

  expect(app.shows("poll-error-banner")).toBe(true);
  expect(app.texts().some((t) => t.includes("log ring read failed"))).toBe(true);
  // Start and cooking editing controls remain enabled!
  expect(app.enabled("primary-action-btn")).toBe(true);
  expect(app.enabled("cooking-max-rounds")).toBe(true);
  expect(app.enabled("cooking-quality-purple")).toBe(true);

  // Settings tab Save, Reset, and editing controls also remain enabled!
  await app.press("tab-settings");
  await app.wait(40);
  expect(app.enabled("save-config-btn")).toBe(true);
  expect(app.enabled("reset-config-btn")).toBe(true);
  expect(app.enabled("settings-estop-f11")).toBe(true);
  await app.press("settings-estop-f11");
  await app.wait(40);
  expect(app.shows("dirty-indicator")).toBe(true);

  // Recovery clears poll-error-banner automatically.
  await app.host.send("mock_cmd", {
    type: "set_poll_errors",
    statusError: null,
    logsError: null,
  });
  await app.wait(90);
  expect(app.shows("poll-error-banner")).toBe(false);
});

test("F-UI-2: Clipboard.writeText returning requested displays 已提交复制 feedback", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        clipboardResult: "requested",
        initialLogs: [{ level: "INFO", message: "clip-requested-entry" }],
      },
    },
  });
  await app.wait(80);

  await app.press("log-copy-btn");
  await app.wait(50);
  expect(app.texts()).toContain("已提交复制");
  expect(app.texts()).not.toContain("已复制");
  expect(app.texts()).not.toContain("复制失败");
});

test("F-UI-3: single 512-log burst loses zero entries within native 512 capacity", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        initialLogs: [],
      },
    },
  });
  await app.wait(80);
  expect(app.shows("log-empty-text")).toBe(true);

  // Single burst of exactly 512 logs (seq 1..512) -> fits inside 512 native ring with zero gap!
  await app.host.send("mock_cmd", {
    type: "push_log_burst",
    count: 512,
    startSeq: 1,
  });
  await app.wait(100);

  // Zero overflow notice (entries[0].seq === 1 === prevSeq + 1 -> zero dropped in native ring).
  expect(app.shows("log-overflow-notice")).toBe(false);
  // UI retains latest 500 entries (seq 13..512) cleanly.
  expect(app.texts()).toContain("500");
  expect(app.texts()).toContain("burst-msg-13");
  expect(app.texts()).toContain("burst-msg-512");
});

test("F-UI-4: clearing NumberInput invalidates in-flight validateTask and prevents stale blockers across tab switches", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        validationBlockersByTask: {
          cooking: [
            {
              code: "cooking_only_blocker",
              message: "仅做菜页签的旧阻断",
            },
          ],
          pond: [],
        },
      },
    },
  });
  await app.wait(100);

  // Cooking tab shows its blocker initially.
  expect(app.shows("validation-blockers")).toBe(true);
  expect(app.texts().some((t) => t.includes("cooking_only_blocker"))).toBe(true);

  // Clear NumberInput on cooking tab -> clears validation immediately.
  await app.clear("cooking-max-rounds");
  await app.wait(40);
  expect(app.shows("validation-blockers")).toBe(false);
  expect(app.enabled("primary-action-btn")).toBe(false);

  // Switch to pond tab while cooking-max-rounds is still empty -> stale cooking blocker MUST NOT appear!
  await app.press("tab-pond");
  await app.wait(80);
  expect(app.shows("panel-pond")).toBe(true);
  expect(app.shows("validation-blockers")).toBe(false);
  expect(app.texts().some((t) => t.includes("cooking_only_blocker"))).toBe(
    false,
  );

  // Switch back to cooking, fill a valid value with delayed validateTask, then immediately clear
  // BEFORE the delayed validateTask settles -> stale in-flight response must be invalidated!
  await app.press("tab-cooking");
  await app.host.send("mock_cmd", {
    type: "set_validate_delay",
    validateDelayMs: 120,
  });
  await app.type("cooking-max-rounds", "3");
  await app.submit("cooking-max-rounds");
  await app.wait(20);
  await app.clear("cooking-max-rounds");
  await app.wait(180);
  expect(app.shows("validation-blockers")).toBe(false);
  expect(app.texts().some((t) => t.includes("cooking_only_blocker"))).toBe(
    false,
  );
});

test("F-UI-5: CookingTab displays 内置 10 模板已就绪 alongside bag_full_error when cook_bag_full.png is corrupt", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        bagFullError: "decode png: invalid signature",
      },
    },
  });
  await app.wait(100);

  expect(
    app.texts().some((t) => t.includes("内置 10 模板已就绪")),
  ).toBe(true);
  expect(app.shows("cooking-bag-full-error")).toBe(true);
  expect(
    app.texts().some((t) => t.includes("decode png: invalid signature")),
  ).toBe(true);
});

test("PR-15: 5-state OrtDylibStatus renders accurately in PondTab and SettingsTab, and CookingTab defaults to 20 with free 0 input", async () => {
  expect(createFallbackConfig().cooking.max_rounds).toBe(20);

  const cases: ReadonlyArray<{
    ort: OrtDylibReadiness;
    pondSummary: string;
    settingsText: string;
  }> = [
    {
      ort: {
        status: "bundled_ready",
        path: "C:\\petit\\assets\\runtime\\win-x64\\onnxruntime.dll",
        ready: true,
        detail: null,
      },
      pondSummary: "ORT 内置就绪",
      settingsText: "（内置已就绪）",
    },
    {
      ort: {
        status: "bundled_missing",
        path: "C:\\petit\\assets\\runtime\\win-x64\\onnxruntime.dll",
        ready: false,
        detail: "missing",
      },
      pondSummary: "ORT 内置缺失",
      settingsText: "（内置文件缺失）",
    },
    {
      ort: {
        status: "custom_ready",
        path: "D:\\ort\\onnxruntime.dll",
        ready: true,
        detail: null,
      },
      pondSummary: "ORT 自定义就绪",
      settingsText: "（自定义已就绪）",
    },
    {
      ort: {
        status: "custom_missing",
        path: "D:\\ort\\missing.dll",
        ready: false,
        detail: "missing",
      },
      pondSummary: "ORT 自定义缺失",
      settingsText: "（自定义文件缺失）",
    },
    {
      ort: {
        status: "system_default",
        path: null,
        ready: true,
        detail: null,
      },
      pondSummary: "ORT 系统默认",
      settingsText: "系统默认",
    },
  ];

  for (const item of cases) {
    const app = await open("./src/testing/MockBridgeHarness.tsx", {
      ...WIN_DEFAULT,
      host: { params: { ortDylibReadiness: item.ort } },
    });
    await app.wait(80);
    await app.press("tab-pond");
    await app.wait(60);
    expect(app.texts().some((t) => t.includes(item.pondSummary))).toBe(true);

    await app.press("tab-settings");
    await app.wait(60);
    expect(app.texts().some((t) => t.includes(item.settingsText))).toBe(true);
  }
});

test("PR1: SettingsTab and LogPanel handle logs_dir dirty guard, openLogsDir failure copy fallback, and log_max_files", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: {
      params: {
        openPathError: "cannot launch file manager",
        clipboardResult: "written",
      },
    },
  });
  await app.wait(80);

  // Quick open button exists on LogPanel and triggers openLogsDir.
  expect(app.shows("log-open-dir-btn")).toBe(true);
  expect(app.enabled("log-open-dir-btn")).toBe(true);

  await app.press("tab-settings");
  await app.wait(60);
  expect(app.shows("settings-logs-dir")).toBe(true);
  expect(app.shows("settings-log-max-files")).toBe(true);
  expect(app.shows("open-logs-btn")).toBe(true);
  expect(app.enabled("open-logs-btn")).toBe(true);

  // Open failure surfaces error + copyable path button.
  await app.press("open-logs-btn");
  await app.wait(80);
  expect(app.shows("logs-dir-error")).toBe(true);
  expect(app.shows("copy-logs-path-btn")).toBe(true);
  await app.press("copy-logs-path-btn");
  await app.wait(60);
  expect(app.texts().some((t) => t.includes("已复制"))).toBe(true);

  // Editing logs_dir marks it dirty and disables both open buttons until saved.
  await app.type("settings-logs-dir", "custom_logs");
  await app.wait(60);
  expect(app.shows("logs-dir-dirty-hint")).toBe(true);
  expect(app.enabled("open-logs-btn")).toBe(false);
  expect(app.enabled("log-open-dir-btn")).toBe(false);

  // Saving clears dirty state and re-enables open buttons.
  await app.press("save-config-btn");
  await app.wait(80);
  expect(app.shows("logs-dir-dirty-hint")).toBe(false);
  expect(app.enabled("open-logs-btn")).toBe(true);
  expect(app.enabled("log-open-dir-btn")).toBe(true);
});

test("PR2b: LiveTelemetryStrip and FishingDailyReportCard render fishing/cooking stats cleanly including at WIN_MIN 640x520", async () => {
  // 1. Idle with no telemetry hides LiveTelemetryStrip cleanly; Stopped with null telemetry
  //    (e.g. cancelled/failed Preflight) must ALSO hide LiveTelemetryStrip without misleading text.
  const idleApp = await open("./src/testing/MockBridgeHarness.tsx", WIN_MIN);
  await idleApp.wait(80);
  expect(idleApp.shows("live-telemetry-strip")).toBe(false);

  await idleApp.host.send("mock_cmd", {
    type: "set_stopped",
    reason: { kind: "user_requested" },
  });
  await idleApp.wait(90);
  expect(idleApp.shows("live-telemetry-strip")).toBe(false);

  // 1b. Clicking Start from Stopped (with stale historical telemetry) during preflightHold must
  //     immediately show "正在预检并准备采集…" rather than stale previous-session metrics.
  const preflightApp = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_MIN,
    host: {
      params: {
        preflightHold: true,
        initialPhase: {
          kind: "stopped",
          run_id: 1,
          reason: { kind: "completed" },
        },
        initialTelemetry: {
          kind: "cooking",
          phase: "menu",
          detail: "已完成设定轮次",
          rounds_completed: 3,
          max_rounds: 3,
          hq_confirmed: 0,
          elapsed_secs: 90,
          rounds_per_hour: 120.0,
        },
      },
    },
  });
  await preflightApp.wait(80);
  expect(preflightApp.shows("live-telemetry-strip")).toBe(true);
  expect(preflightApp.texts().some((t) => t.includes("3/3 轮"))).toBe(true);
  await preflightApp.press("primary-action-btn");
  await preflightApp.wait(80);
  expect(preflightApp.shows("live-telemetry-empty")).toBe(true);
  expect(
    preflightApp.texts().some((t) => t.includes("正在预检并准备采集…")),
  ).toBe(true);
  expect(preflightApp.texts().some((t) => t.includes("3/3 轮"))).toBe(false);
  await preflightApp.press("primary-action-btn");
  await preflightApp.wait(80);

  // 2. Active fishing telemetry + rich daily report with post-midnight slot order & <60s estimate.
  const sampleReport = {
    game_day: "2027-01-01",
    reset_hour: 6,
    sessions: 2,
    pond_catches: 14,
    coastal_catches: 6,
    stats: {
      casts: 25,
      catches: 20,
      new_catches: 2,
      gold_shadow_catches: 5,
      escaped: 3,
      cancelled: 1,
      timed_out: 1,
      red_line_releases: 7,
      dialogues_dismissed: 2,
      auto_eats: 3,
    },
    active_secs: 1800,
    catches_per_hour: 40.0,
    catch_rate_pct: 80.0,
    current_hour: 1,
    current_hour_catches: 2,
    current_hour_active_secs: 35,
    current_hour_estimated_per_hour: null,
    previous_hour: 0,
    previous_hour_catches: 10,
    previous_hour_active_secs: 900,
    previous_hour_per_hour: 40.0,
    hourly_slots: [
      {
        hour: 23,
        label: "23:00",
        catches: 8,
        casts: 10,
        gold_shadow_catches: 2,
        auto_eats: 1,
        active_secs: 865,
        catches_per_hour: 33.3,
        is_current_hour: false,
      },
      {
        hour: 0,
        label: "00:00",
        catches: 10,
        casts: 12,
        gold_shadow_catches: 2,
        auto_eats: 2,
        active_secs: 900,
        catches_per_hour: 40.0,
        is_current_hour: false,
      },
      {
        hour: 1,
        label: "01:00",
        catches: 2,
        casts: 3,
        gold_shadow_catches: 1,
        auto_eats: 0,
        active_secs: 35,
        catches_per_hour: null,
        is_current_hour: true,
      },
    ],
  };

  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_MIN,
    host: {
      params: {
        initialPhase: {
          kind: "running",
          run_id: 1,
          task_name: "pond_fishing",
          phase_label: "pond_reel",
          started_ms: Date.now() - 60000,
        },
        initialTelemetry: {
          kind: "fishing",
          mode: "pond",
          phase: "reel",
          danger: true,
          progress: 0.4,
          detail: "红线松手避险",
          stats: {
            casts: 10,
            catches: 8,
            new_catches: 1,
            gold_shadow_catches: 2,
            escaped: 1,
            cancelled: 1,
            timed_out: 0,
            red_line_releases: 3,
            dialogues_dismissed: 1,
            auto_eats: 1,
          },
          elapsed_secs: 600,
          catches_per_hour: 48.0,
          catch_rate_pct: 80.0,
          last_catch_ms: Date.now() - 10000,
        },
        initialDailyReport: sampleReport,
      },
    },
  });
  await app.wait(80);

  // LiveTelemetryStrip shows danger badge, catches, gold shadow, rate, and fits WIN_MIN cleanly.
  expect(app.shows("live-telemetry-strip")).toBe(true);
  expect(app.shows("primary-action-btn")).toBe(true);
  expect(app.shows("log-panel")).toBe(true);
  const stripBox = app.layout("live-telemetry-strip");
  const logBox = app.layout("log-panel");
  expect(stripBox).not.toBeNull();
  expect(logBox).not.toBeNull();
  if (stripBox && logBox) {
    expect(stripBox.height).toBe(28);
    expect(stripBox.x + stripBox.width).toBeLessThanOrEqual(640);
    expect(logBox.y + logBox.height).toBeLessThanOrEqual(520);
  }
  const textsRunning = app.texts();
  expect(textsRunning.some((t) => t.includes("拉线·红线避险"))).toBe(true);
  expect(textsRunning.some((t) => t.includes("钓获 8 · 金影 2"))).toBe(true);

  // Switch to PondTab -> FishingDailyReportCard shows 06:00 daily report, gold shadow, -- estimate, and 23:00/01:00 slots.
  await app.press("tab-pond");
  await app.wait(80);
  expect(app.shows("pond-daily-report")).toBe(true);
  const pondTexts = app.texts();
  expect(pondTexts.some((t) => t.includes("今日钓鱼日报 (2027-01-01 · 06:00 日切)"))).toBe(true);
  expect(pondTexts.some((t) => t.includes("池塘 14 / 海钓 6"))).toBe(true);
  expect(pondTexts.some((t) => t.includes("预估 --"))).toBe(true);
  expect(pondTexts.some((t) => t.includes("23:00  8条"))).toBe(true);
  expect(pondTexts.some((t) => t.includes("01:00  2条"))).toBe(true);

  // Switch to CoastalTab -> same shared daily report card renders cleanly.
  await app.press("tab-coastal");
  await app.wait(80);
  expect(app.shows("coastal-daily-report")).toBe(true);

  // Switch telemetry dynamically to Cooking -> strip updates to cooking rounds & rate.
  await app.host.send("mock_cmd", {
    type: "set_telemetry",
    telemetry: {
      kind: "cooking",
      phase: "cutscene",
      detail: "跳过过场/结算",
      rounds_completed: 6,
      max_rounds: 20,
      hq_confirmed: 1,
      elapsed_secs: 180,
      rounds_per_hour: 120.0,
    },
  });
  await app.wait(100);
  const cookTexts = app.texts();
  expect(cookTexts.some((t) => t.includes("6/20 轮 · 120.0 轮/h"))).toBe(true);
  expect(cookTexts.some((t) => t.includes("高品质确认 1"))).toBe(true);
});

test("PR3: SettingsTab overlay controls, DesktopTwin anti_capture hint, custom coords, and idle preview drag sync", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: {} },
  });
  await app.wait(80);

  await app.press("tab-settings");
  await app.wait(80);

  expect(app.shows("settings-overlay-section")).toBe(true);
  expect(app.shows("settings-overlay-anti-capture-hint")).toBe(true);
  expect(app.shows("settings-overlay-custom-coords")).toBe(false);
  expect(
    app.texts().some((t) => t.includes("DesktopTwin") && t.includes("WGC")),
  ).toBe(true);

  // Switch overlay position to Custom -> reveals custom_x/custom_y and marks overlay dirty (blocks preview until saved).
  await app.press("settings-overlay-pos-custom");
  await app.wait(60);
  expect(app.shows("settings-overlay-custom-coords")).toBe(true);
  expect(app.shows("overlay-preview-dirty-hint")).toBe(true);

  // Save config -> clears dirty hint and persists custom position.
  await app.press("save-config-btn");
  await app.wait(80);
  expect(app.shows("overlay-preview-dirty-hint")).toBe(false);

  // Enable idle overlay preview -> calls setOverlayPreview(true) and shows active hint.
  await app.press("overlay-preview-btn");
  await app.wait(80);
  expect(app.shows("overlay-preview-active-hint")).toBe(true);

  // Simulate dragging the native overlay in idle preview -> syncs coordinates into draft and marks dirty.
  await app.host.send("mock_cmd", {
    type: "set_overlay_dragged",
    draggedCustom: [120, 88],
  });
  await app.wait(100);
  expect(app.shows("dirty-indicator")).toBe(true);

  // Turning preview OFF stays enabled even while dragged coords made overlay dirty.
  await app.press("overlay-preview-btn");
  await app.wait(80);
  expect(app.shows("overlay-preview-active-hint")).toBe(false);

  // Choosing toggle_vk matching estop_vk shows inline conflict warning and disables save-config-btn.
  await app.press("settings-estop-f9");
  await app.press("settings-overlay-toggle-f9");
  await app.wait(60);
  expect(app.shows("overlay-toggle-vk-conflict")).toBe(true);
  expect(app.enabled("save-config-btn")).toBe(false);

  const callsRaw = app.storage()["mock_calls"];
  const calls = JSON.parse(callsRaw ?? "[]") as Array<{
    method: string;
    args: unknown[];
  }>;
  expect(
    calls.some((c) => c.method === "setOverlayPreview" && c.args[0] === true),
  ).toBe(true);
  expect(
    calls.some((c) => c.method === "setOverlayPreview" && c.args[0] === false),
  ).toBe(true);
});

test("P2: PondTab exposes inner_bank patrol mode and knock_sound_gate toggle cleanly", async () => {
  const app = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_DEFAULT,
    host: { params: {} },
  });
  await app.wait(80);

  await app.press("tab-pond");
  await app.wait(80);
  expect(app.shows("pond-patrol-inner_bank")).toBe(true);
  expect(app.shows("pond-knock-sound-gate")).toBe(true);

  await app.press("pond-patrol-inner_bank");
  await app.press("pond-knock-sound-gate");
  await app.wait(80);

  await app.press("tab-settings");
  await app.wait(80);
  expect(app.shows("dirty-indicator")).toBe(true);

  await app.press("save-config-btn");
  await app.wait(120);
  expect(app.shows("dirty-indicator")).toBe(false);

  const callsRaw = app.storage()["mock_calls"];
  const calls = JSON.parse(callsRaw ?? "[]") as Array<{
    method: string;
    args: unknown[];
  }>;
  const saveCall = calls.find((c) => c.method === "saveConfig");
  expect(saveCall).toBeDefined();
  const savedCfg = JSON.parse(String(saveCall!.args[0])) as {
    pond: { patrol_mode: string; knock_sound_gate: boolean };
  };
  expect(savedCfg.pond.patrol_mode).toBe("inner_bank");
  expect(savedCfg.pond.knock_sound_gate).toBe(true);

  // Verify `WIN_MIN` (640x520) keeps both new PondTab controls within viewport width.
  const minApp = await open("./src/testing/MockBridgeHarness.tsx", {
    ...WIN_MIN,
    host: { params: {} },
  });
  await minApp.wait(80);
  await minApp.press("tab-pond");
  await minApp.wait(80);
  expect(minApp.shows("pond-patrol-inner_bank")).toBe(true);
  expect(minApp.shows("pond-knock-sound-gate")).toBe(true);
  const innerBox = minApp.layout("pond-patrol-inner_bank");
  const knockBox = minApp.layout("pond-knock-sound-gate");
  expect(innerBox).not.toBeNull();
  expect(knockBox).not.toBeNull();
  if (innerBox && knockBox) {
    expect(innerBox.x + innerBox.width).toBeLessThanOrEqual(640);
    expect(knockBox.x + knockBox.width).toBeLessThanOrEqual(640);
  }
});
