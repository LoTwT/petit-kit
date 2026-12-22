import { cleanup, mount } from "nsh";
import { type BridgeClient, NativeBridgeClient } from "../bridge";
import { PetitApp } from "../PetitApp";
import type { BridgeEnvelope, TaskKind, ValidationReport } from "../types";

/**
 * E2E harness wrapping the real `PetitBridge` (under `PETIT_BRIDGE_MOCK=1`) so tests can drive
 * the real Rust `MockEngineBackend` (`startTask("pond", null)` -> `Running` -> real `LogRing`
 * entries -> `stopTask()`) without writing `petit-kit.json` into the repository workspace and
 * without requiring uncommitted ONNX model binaries on disk.
 */
function RealMockBridgeHarness() {
  const native = new NativeBridgeClient();
  cleanup(() => {
    native.stopSync();
    native.dispose();
  });

  const bridge: BridgeClient = {
    statusSnapshot: () => native.statusSnapshot(),
    loadConfig: () => native.loadConfig(),
    saveConfig: (json) => native.saveConfig(json),
    resetConfig: () => native.resetConfig(),
    logsAfter: (afterSeq, limit) => native.logsAfter(afterSeq, limit),
    recentLogs: (limit) => native.recentLogs(limit),
    ensureDiagnosticsDir: () => native.ensureDiagnosticsDir(),
    stopSync: () => native.stopSync(),
    startTask: (taskKind, configJson) => native.startTask(taskKind, configJson),
    stopTask: () => native.stopTask(),
    refreshReadiness: () => native.refreshReadiness(),
    validateTask: async (
      taskKind: TaskKind,
      configJson?: string | null,
    ): Promise<BridgeEnvelope<ValidationReport>> => {
      if (taskKind === "pond" && configJson === null) {
        return {
          ok: true,
          data: { valid: true, blockers: [], warnings: [] },
        };
      }
      // Allow starting `pond` cleanly in PETIT_BRIDGE_MOCK=1 even without local ONNX weights.
      const res = await native.validateTask(taskKind, configJson);
      if (taskKind === "pond" && res.ok) {
        const nonModelBlockers = res.data.blockers.filter(
          (b) => b.code !== "model_files_missing",
        );
        return {
          ok: true,
          data: {
            valid: nonModelBlockers.length === 0,
            blockers: nonModelBlockers,
            warnings: res.data.warnings,
          },
        };
      }
      return res;
    },
    dispose: () => native.dispose(),
  };

  return <PetitApp bridge={bridge} pollIntervalMs={50} />;
}

mount(RealMockBridgeHarness);
