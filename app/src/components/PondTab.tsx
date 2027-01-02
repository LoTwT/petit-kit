import { Text, View } from "nsh";
import type {
  FishingDailyReport,
  PondAimMode,
  PondFishingConfig,
  PondPatrolMode,
  PondRouteMode,
  ReadinessReport,
  TargetFishQuality,
  ValidationReport,
} from "../types";
import { FishingDailyReportCard } from "./FishingDailyReportCard";
import {
  formatOrtSummary,
  NumberField,
  SegmentedRadioField,
  SwitchField,
  U32_MAX,
  ValidationIssuesList,
} from "./FormPrimitives";

export interface PondTabProps {
  config: () => PondFishingConfig;
  disabled: () => boolean;
  isEmptyField: (key: string) => boolean;
  readiness: () => ReadinessReport | null;
  readinessError: () => string | null;
  dailyReport: () => FishingDailyReport | null;
  validation: () => ValidationReport | null;
  validationLoading: () => boolean;
  onNumberChange: (
    field: "max_catches" | "max_duration_min" | "no_catch_timeout_min",
    value: number | null,
  ) => void;
  onTargetQualityChange: (quality: TargetFishQuality) => void;
  onPatrolModeChange: (mode: PondPatrolMode) => void;
  onRouteModeChange: (mode: PondRouteMode) => void;
  onAimModeChange: (mode: PondAimMode) => void;
  onAutoEatChange: (enabled: boolean) => void;
  onKnockSoundGateChange: (enabled: boolean) => void;
}

const TARGET_QUALITY_OPTIONS: ReadonlyArray<{
  value: TargetFishQuality;
  label: string;
  testID: string;
}> = [
  { value: "all", label: "全部", testID: "pond-quality-all" },
  { value: "gold_only", label: "仅金鱼", testID: "pond-quality-gold_only" },
  { value: "normal_only", label: "仅普通", testID: "pond-quality-normal_only" },
];

const PATROL_MODE_OPTIONS: ReadonlyArray<{
  value: PondPatrolMode;
  label: string;
  testID: string;
}> = [
  { value: "auto", label: "自动", testID: "pond-patrol-auto" },
  { value: "white_line", label: "白线", testID: "pond-patrol-white_line" },
  { value: "water_edge", label: "岸线", testID: "pond-patrol-water_edge" },
  { value: "inner_bank", label: "内岸环岛", testID: "pond-patrol-inner_bank" },
];

const ROUTE_MODE_OPTIONS: ReadonlyArray<{
  value: PondRouteMode;
  label: string;
  testID: string;
}> = [
  { value: "loop", label: "闭环循环", testID: "pond-route-loop" },
  { value: "turnaround", label: "端点折返", testID: "pond-route-turnaround" },
];

const AIM_MODE_OPTIONS: ReadonlyArray<{
  value: PondAimMode;
  label: string;
  testID: string;
}> = [
  {
    value: "predictive_flick",
    label: "预判快瞄",
    testID: "pond-aim-predictive_flick",
  },
  { value: "direct_flick", label: "直推快瞄", testID: "pond-aim-direct_flick" },
];

export function PondTab(props: PondTabProps) {
  const readinessSummary = () => {
    const r = props.readiness();
    if (!r) return "池塘模型与 ORT 状态检测中…";
    const total = r.pond_models.files.length;
    const readyCount = r.pond_models.files.filter(
      (f) => f.exists && f.non_empty,
    ).length;
    const modelLabel = r.pond_models.ready
      ? `池塘模型已就绪 (${readyCount}/${total})`
      : `池塘模型缺失 (${readyCount}/${total})`;
    return `${modelLabel} · ${formatOrtSummary(r.ort_dylib)}`;
  };

  return (
    <View testID="panel-pond" class="gap-4">
      <View class="flex-row gap-3">
        <NumberField
          label="最大钓获数"
          testID="pond-max-catches"
          value={() =>
            props.isEmptyField("pond.max_catches")
              ? null
              : props.config().max_catches
          }
          min={0}
          max={U32_MAX}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("pond.max_catches")}
          onChange={(v) => props.onNumberChange("max_catches", v)}
        />
        <NumberField
          label="最长运行(分)"
          testID="pond-max-duration"
          value={() =>
            props.isEmptyField("pond.max_duration_min")
              ? null
              : props.config().max_duration_min
          }
          min={0}
          max={U32_MAX}
          step={5}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("pond.max_duration_min")}
          onChange={(v) => props.onNumberChange("max_duration_min", v)}
        />
        <NumberField
          label="无鱼超时(分)"
          testID="pond-no-catch-timeout"
          value={() =>
            props.isEmptyField("pond.no_catch_timeout_min")
              ? null
              : props.config().no_catch_timeout_min
          }
          min={0}
          max={U32_MAX}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("pond.no_catch_timeout_min")}
          onChange={(v) => props.onNumberChange("no_catch_timeout_min", v)}
        />
      </View>

      <View class="flex-row gap-4">
        <View class="flex-1">
          <SegmentedRadioField
            label="目标鱼影品质"
            options={TARGET_QUALITY_OPTIONS}
            value={() => props.config().target_quality}
            disabled={props.disabled}
            onChange={props.onTargetQualityChange}
          />
        </View>
        <View class="flex-1">
          <SegmentedRadioField
            label="巡逻模式"
            options={PATROL_MODE_OPTIONS}
            value={() => props.config().patrol_mode}
            disabled={props.disabled}
            onChange={props.onPatrolModeChange}
          />
        </View>
      </View>

      <View class="flex-row gap-4">
        <View class="flex-1">
          <SegmentedRadioField
            label="路线拓扑"
            options={ROUTE_MODE_OPTIONS}
            value={() => props.config().route_mode}
            disabled={props.disabled}
            onChange={props.onRouteModeChange}
          />
        </View>
        <View class="flex-1">
          <SegmentedRadioField
            label="瞄准策略"
            options={AIM_MODE_OPTIONS}
            value={() => props.config().aim_mode}
            disabled={props.disabled}
            onChange={props.onAimModeChange}
          />
        </View>
      </View>

      <View class="flex-row gap-4">
        <View class="flex-1">
          <SwitchField
            label="自动吃便携食物"
            testID="pond-auto-eat"
            checked={() => props.config().auto_eat}
            disabled={props.disabled}
            onChange={props.onAutoEatChange}
          />
        </View>
        <View class="flex-1">
          <SwitchField
            label="咬钩音效加速撤竿 (WASAPI)"
            testID="pond-knock-sound-gate"
            checked={() => props.config().knock_sound_gate}
            disabled={props.disabled}
            onChange={props.onKnockSoundGateChange}
          />
        </View>
      </View>

      <FishingDailyReportCard
        report={props.dailyReport}
        testIdPrefix="pond"
      />

      <View class="pt-3 border-t border-border gap-2">
        {props.readinessError() !== null ? (
          <Text
            testID="readiness-error"
            class="text-[12px] font-medium text-destructive"
          >
            资源检测失败：{props.readinessError()}
          </Text>
        ) : (
          <Text
            testID="pond-readiness-summary"
            class="text-[12px] text-muted-foreground tabular-nums"
          >
            {readinessSummary()}
          </Text>
        )}
        <ValidationIssuesList
          validation={props.validation}
          loading={props.validationLoading}
        />
      </View>
    </View>
  );
}
