import { Text, View } from "nsh";
import { Button } from "nsh/base";
import {
  formatElapsedMs,
  formatPhaseLabel,
  formatTaskLabel,
  formatVkLabel,
  isEngineActivePhase,
} from "../bridge";
import type { EngineStatusSnapshot, TaskKind } from "../types";

export interface ControlHeaderProps {
  status: () => EngineStatusSnapshot;
  selectedTask: () => TaskKind;
  nowMs: () => number;
  canStart: () => boolean;
  startInFlight: () => boolean;
  stopInFlight: () => boolean;
  confirmedRunning: () => boolean;
  statusDegraded: () => boolean;
  quitting: () => boolean;
  onStart: () => void;
  onStop: () => void;
}

export function ControlHeader(props: ControlHeaderProps) {
  const isActive = () => {
    const s = props.status();
    return (
      props.startInFlight() ||
      props.confirmedRunning() ||
      isEngineActivePhase(s.phase, s.starting)
    );
  };

  const phaseText = () => {
    const s = props.status();
    if (
      props.confirmedRunning() &&
      props.statusDegraded() &&
      s.phase.kind !== "running" &&
      !s.wedged
    ) {
      return "运行中 · 状态同步中断";
    }
    return formatPhaseLabel(
      s.phase,
      s.starting || props.startInFlight(),
      s.wedged,
    );
  };

  const statusDotClass = () => {
    const s = props.status();
    if (s.wedged || s.config_load_error !== null) {
      return "w-2 h-2 rounded-full bg-destructive";
    }
    if (
      props.startInFlight() ||
      props.stopInFlight() ||
      props.quitting() ||
      s.starting ||
      s.phase.kind === "preflight" ||
      s.phase.kind === "stopping"
    ) {
      return "w-2 h-2 rounded-full bg-amber-500";
    }
    if (s.phase.kind === "running" || props.confirmedRunning()) {
      return "w-2 h-2 rounded-full bg-emerald-500";
    }
    if (s.phase.kind === "stopped") {
      const k = s.phase.reason.kind;
      if (
        k === "completed" ||
        k === "user_requested" ||
        k === "hotkey" ||
        k === "focus_lost"
      ) {
        return "w-2 h-2 rounded-full bg-muted-foreground/60";
      }
      return "w-2 h-2 rounded-full bg-destructive";
    }
    return "w-2 h-2 rounded-full bg-muted-foreground/50";
  };

  const elapsedLabel = () => {
    const phase = props.status().phase;
    if (phase.kind !== "running") return null;
    return formatElapsedMs(Math.max(0, props.nowMs() - phase.started_ms));
  };

  const primaryLabel = () => {
    const s = props.status();
    if (isActive()) {
      return s.phase.kind === "stopping" || props.stopInFlight()
        ? "正在停止…"
        : "立即停止";
    }
    return `开始 · ${formatTaskLabel(props.selectedTask())}`;
  };

  const primaryDisabled = () => {
    const s = props.status();
    if (s.wedged || props.quitting()) return true;
    if (isActive()) {
      return s.phase.kind === "stopping" || props.stopInFlight();
    }
    return !props.canStart();
  };

  return (
    <View class="flex-row items-center justify-between px-4 py-3 border-b border-border bg-card gap-3">
      <View class="flex-1 flex-row items-center gap-3">
        <View class="flex-row items-center gap-2">
          <View class={statusDotClass()} />
          <Text
            testID="status-phase-label"
            class="text-[14px] font-semibold text-foreground"
          >
            {phaseText()}
          </Text>
        </View>

        {elapsedLabel() !== null && (
          <Text
            testID="running-elapsed"
            class="text-[13px] font-medium text-foreground tabular-nums"
          >
            {elapsedLabel()}
          </Text>
        )}

        <View class="px-2 py-1 rounded-[4px] bg-muted">
          <Text
            testID="estop-hotkey-badge"
            class="text-[12px] font-medium text-muted-foreground tabular-nums"
          >
            急停 {formatVkLabel(props.status().estop_vk)}
          </Text>
        </View>

        {props.status().backend === "mock" && (
          <View
            testID="mock-backend-badge"
            class="px-2 py-1 rounded-[4px] bg-amber-500/15 border border-amber-500/40"
          >
            <Text class="text-[12px] font-semibold text-amber-700 dark:text-amber-300">
              MOCK
            </Text>
          </View>
        )}
      </View>

      <Button
        testID="primary-action-btn"
        disabled={primaryDisabled()}
        busy={props.stopInFlight()}
        onPress={() => {
          if (isActive()) {
            props.onStop();
          } else {
            props.onStart();
          }
        }}
        class={
          isActive()
            ? "px-4 py-2 rounded-[4px] bg-destructive hover:bg-destructive/90 active:bg-destructive/80 disabled:opacity-50"
            : "px-4 py-2 rounded-[4px] bg-primary hover:bg-primary/90 active:bg-primary/80 disabled:opacity-50"
        }
      >
        <Text class="text-[13px] font-semibold text-primary-foreground">
          {primaryLabel()}
        </Text>
      </Button>
    </View>
  );
}
