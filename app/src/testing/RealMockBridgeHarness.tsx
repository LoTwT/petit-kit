import { cleanup, mount } from "nsh";
import { NativeBridgeClient } from "../bridge";
import { PetitApp } from "../PetitApp";

/**
 * E2E harness wrapping the real `PetitBridge` (under `PETIT_BRIDGE_MOCK=1`) so tests can drive
 * the real Rust `MockEngineBackend` (`startTask("pond", null)` -> `Running` -> real `LogRing`
 * entries -> `stopTask()`) with a 50ms poll interval and real bundled `assets/models/`
 * validation, without writing `petit-kit.json` into the repository workspace.
 */
function RealMockBridgeHarness() {
  const native = new NativeBridgeClient();
  cleanup(() => {
    native.stopSync();
    native.dispose();
  });

  return <PetitApp bridge={native} pollIntervalMs={50} />;
}

mount(RealMockBridgeHarness);
