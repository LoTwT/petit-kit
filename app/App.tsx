import { cleanup, mount, signal, Text, View } from "nsh";
import { Application } from "nsh/desktop";
import { PetitBridge } from "petit-native";

interface BridgeEnvelope<T> {
  ok: boolean;
  data?: T;
  error?: { code: string; message: string; detail: unknown };
}

interface StatusSnapshotData {
  phase: { kind: string };
  estop_vk: number;
  freeze_threshold_ms: number;
  starting: boolean;
  wedged: boolean;
  backend: "live" | "mock";
  config_path: string;
  base_dir: string;
  config_load_error: string | null;
}

interface LoadConfigData {
  config: { estop_vk: number; freeze_threshold_ms: number };
  config_path: string;
  base_dir: string;
}

interface LogsData {
  entries: Array<{ seq: number; level: string; message: string }>;
  latest_seq: number;
}

function parseEnvelope<T>(raw: string): BridgeEnvelope<T> {
  return JSON.parse(raw) as BridgeEnvelope<T>;
}

function App() {
  const bridge = new PetitBridge();
  const initialStatus = parseEnvelope<StatusSnapshotData>(bridge.statusSnapshot());
  const initialConfig = parseEnvelope<LoadConfigData>(bridge.loadConfig());
  const initialLogs = parseEnvelope<LogsData>(bridge.logsAfter(0, 20));

  const ticks = signal(0);
  const taps = signal(0);
  const highContrast = signal(false);

  const timer = setInterval(() => {
    ticks.update((n) => n + 1);
  }, 250);
  const offQuit = Application.on("quit", () => {
    bridge.stopSync();
  });
  cleanup(() => {
    clearInterval(timer);
    offQuit();
  });

  const bridgeStatusText = initialStatus.ok && initialStatus.data
    ? `Native Bridge: ${initialStatus.data.phase.kind} (${initialStatus.data.backend})`
    : `Native Bridge: error (${initialStatus.error?.code ?? "unknown"})`;

  const configSummaryText = initialConfig.ok && initialConfig.data
    ? `Bridge Config: ok · estop_vk=0x${initialConfig.data.config.estop_vk.toString(16).toUpperCase()}`
    : `Bridge Config: error (${initialConfig.error?.code ?? "unknown"})${initialStatus.data?.config_load_error ? " · reset required" : ""}`;

  const logsSummaryText = initialLogs.ok && initialLogs.data
    ? `Bridge Logs: ${initialLogs.data.entries.length} entries (latest_seq=${initialLogs.data.latest_seq})`
    : `Bridge Logs: error (${initialLogs.error?.code ?? "unknown"})`;

  return (
    <View class="flex-1 bg-background p-6 gap-4">
      <View class="gap-1">
        <Text class="text-2xl font-semibold text-foreground">
          petit-kit · Stage 0 NSH Probe
        </Text>
        <Text class="text-sm text-muted-foreground">
          DesktopTwin Child Session: rendering, DPI scaling &amp; background survival
        </Text>
      </View>

      <View
        class={
          highContrast()
            ? "rounded-(--radius) bg-primary p-4 gap-2"
            : "rounded-(--radius) bg-card border border-border p-4 gap-2"
        }
      >
        <Text
          class={
            highContrast()
              ? "text-base font-medium text-primary-foreground"
              : "text-base font-medium text-card-foreground"
          }
        >
          Heartbeat (250ms): {ticks()}
        </Text>
        <Text
          class={
            highContrast()
              ? "text-sm text-primary-foreground"
              : "text-sm text-muted-foreground"
          }
        >
          Interactive taps: {taps()}
        </Text>
        <Text
          testID="bridge-status"
          class={
            highContrast()
              ? "text-xs text-primary-foreground"
              : "text-xs text-muted-foreground"
          }
        >
          {bridgeStatusText}
        </Text>
        <Text
          testID="bridge-config"
          class={
            highContrast()
              ? "text-xs text-primary-foreground"
              : "text-xs text-muted-foreground"
          }
        >
          {configSummaryText}
        </Text>
        <Text
          testID="bridge-logs"
          class={
            highContrast()
              ? "text-xs text-primary-foreground"
              : "text-xs text-muted-foreground"
          }
        >
          {logsSummaryText}
        </Text>
      </View>

      <View class="flex-row gap-3">
        <View
          onPress={() => taps.update((n) => n + 1)}
          role="button"
          class="rounded-(--radius) bg-primary px-4 py-2 active:bg-primary/90"
        >
          <Text class="text-sm font-medium text-primary-foreground">
            Tap Check
          </Text>
        </View>

        <View
          onPress={() => highContrast.update((v) => !v)}
          role="button"
          class="rounded-(--radius) bg-secondary px-4 py-2 active:bg-secondary/90"
        >
          <Text class="text-sm font-medium text-secondary-foreground">
            Toggle Contrast
          </Text>
        </View>

        <View
          onPress={() => {
            ticks.set(0);
            taps.set(0);
          }}
          role="button"
          class="rounded-(--radius) bg-secondary px-4 py-2 active:bg-secondary/90"
        >
          <Text class="text-sm font-medium text-secondary-foreground">
            Reset
          </Text>
        </View>
      </View>

      <View class="rounded-(--radius) bg-muted p-4 gap-1">
        <Text class="text-sm font-semibold text-foreground">
          DesktopTwin Checklist
        </Text>
        <Text class="text-xs text-muted-foreground">
          1. Compare `nsh run app` (Win32) vs `nsh run app --target gpui`
        </Text>
        <Text class="text-xs text-muted-foreground">
          2. Verify text &amp; borders at 100% / 125% / 150% DPI scaling
        </Text>
        <Text class="text-xs text-muted-foreground">
          3. Occlude behind game / minimize / leave Child Session &amp; return — heartbeat must keep ticking with no black screen
        </Text>
      </View>
    </View>
  );
}

mount(App);
