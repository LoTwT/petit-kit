import { Text, View } from "nsh";
import type { EnginePhase, TaskTelemetry } from "../types";

export interface LiveTelemetryStripProps {
  phase: () => EnginePhase;
  starting: () => boolean;
  telemetry: () => TaskTelemetry | null;
}

const FISHING_PHASE_LABELS: Record<string, string> = {
  patrol: "巡逻",
  approach: "靠近",
  aim: "瞄准",
  wait_bite: "等咬钩",
  reel: "拉线",
  auto_eat: "进食",
  sidestep: "侧移",
  turnaround: "掉头",
};

const COOKING_PHASE_LABELS: Record<string, string> = {
  preflight: "预检",
  menu: "菜单",
  fire: "开火",
  cutscene: "过场",
};

export function formatDurationShort(totalSecs: number): string {
  const secs = Math.max(0, Math.floor(totalSecs));
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = secs % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function LiveTelemetryStrip(props: LiveTelemetryStripProps) {
  return (
    <>
      {() => {
        const t = props.telemetry();
        const phase = props.phase();
        const isStarting = props.starting();
        const isPreflightTransition =
          phase.kind === "preflight" ||
          (isStarting &&
            phase.kind !== "running" &&
            phase.kind !== "stopping");

        if (isPreflightTransition) {
          return (
            <View
              testID="live-telemetry-strip"
              class="h-[28px] px-4 border-b border-border bg-muted/40 flex-row items-center justify-between gap-2"
            >
              <Text
                testID="live-telemetry-empty"
                class="text-[11px] text-muted-foreground tabular-nums"
              >
                正在预检并准备采集…
              </Text>
            </View>
          );
        }

        if (t === null) {
          if (phase.kind !== "running") {
            return null;
          }
          return (
            <View
              testID="live-telemetry-strip"
              class="h-[28px] px-4 border-b border-border bg-muted/40 flex-row items-center justify-between gap-2"
            >
              <Text
                testID="live-telemetry-empty"
                class="text-[11px] text-muted-foreground tabular-nums"
              >
                等待任务遥测数据…
              </Text>
            </View>
          );
        }

        if (t.kind === "fishing") {
          const modeLabel = t.mode === "coastal" ? "海钓" : "池塘";
          const phaseText = FISHING_PHASE_LABELS[t.phase] ?? t.phase;
          const isDanger = t.danger && phase.kind === "running";
          return (
            <View
              testID="live-telemetry-strip"
              class="h-[28px] px-4 border-b border-border bg-muted/40 flex-row items-center justify-between gap-2"
            >
              <View class="flex-row items-center gap-2">
                <Text
                  testID="live-telemetry-mode"
                  class="text-[11px] font-semibold text-foreground"
                >
                  {modeLabel}
                </Text>
                <Text
                  testID="live-telemetry-phase"
                  class={
                    isDanger
                      ? "text-[11px] font-semibold text-destructive"
                      : "text-[11px] font-medium text-muted-foreground"
                  }
                >
                  {isDanger ? `${phaseText}·红线避险` : phaseText}
                </Text>
                <Text
                  testID="live-telemetry-metrics"
                  class="text-[11px] text-foreground tabular-nums"
                >
                  {`钓获 ${t.stats.catches} · 金影 ${t.stats.gold_shadow_catches} · ${t.catches_per_hour.toFixed(1)}/h · 命中 ${t.catch_rate_pct.toFixed(0)}%`}
                </Text>
              </View>
              <Text
                testID="live-telemetry-elapsed"
                class="text-[11px] text-muted-foreground tabular-nums"
              >
                {`${t.detail} · ${formatDurationShort(t.elapsed_secs)}`}
              </Text>
            </View>
          );
        }

        const cookPhaseText = COOKING_PHASE_LABELS[t.phase] ?? t.phase;
        const roundText =
          t.max_rounds > 0
            ? `${t.rounds_completed}/${t.max_rounds} 轮`
            : `${t.rounds_completed} 轮`;
        return (
          <View
            testID="live-telemetry-strip"
            class="h-[28px] px-4 border-b border-border bg-muted/40 flex-row items-center justify-between gap-2"
          >
            <View class="flex-row items-center gap-2">
              <Text
                testID="live-telemetry-mode"
                class="text-[11px] font-semibold text-foreground"
              >
                做菜
              </Text>
              <Text
                testID="live-telemetry-phase"
                class="text-[11px] font-medium text-muted-foreground"
              >
                {cookPhaseText}
              </Text>
              <Text
                testID="live-telemetry-metrics"
                class="text-[11px] text-foreground tabular-nums"
              >
                {`${roundText} · ${t.rounds_per_hour.toFixed(1)} 轮/h${t.hq_confirmed > 0 ? ` · 高品质确认 ${t.hq_confirmed}` : ""}`}
              </Text>
            </View>
            <Text
              testID="live-telemetry-elapsed"
              class="text-[11px] text-muted-foreground tabular-nums"
            >
              {`${t.detail} · ${formatDurationShort(t.elapsed_secs)}`}
            </Text>
          </View>
        );
      }}
    </>
  );
}
