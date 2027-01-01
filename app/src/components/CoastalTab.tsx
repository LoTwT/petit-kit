import { Text, View } from "nsh";
import type {
  CoastalFishingConfig,
  FishingDailyReport,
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

export interface CoastalTabProps {
  config: () => CoastalFishingConfig;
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
  onPierBypassChange: (enabled: boolean) => void;
  onAutoEatChange: (enabled: boolean) => void;
}

const TARGET_QUALITY_OPTIONS: ReadonlyArray<{
  value: TargetFishQuality;
  label: string;
  testID: string;
}> = [
  { value: "all", label: "全部", testID: "coastal-quality-all" },
  { value: "gold_only", label: "仅金鱼", testID: "coastal-quality-gold_only" },
  {
    value: "normal_only",
    label: "仅普通",
    testID: "coastal-quality-normal_only",
  },
];

export function CoastalTab(props: CoastalTabProps) {
  const readinessSummary = () => {
    const r = props.readiness();
    if (!r) return "海钓模型与 ORT 状态检测中…";
    const total = r.coastal_models.files.length;
    const readyCount = r.coastal_models.files.filter(
      (f) => f.exists && f.non_empty,
    ).length;
    const modelLabel = r.coastal_models.ready
      ? `海钓模型已就绪 (${readyCount}/${total})`
      : `海钓模型缺失 (${readyCount}/${total})`;
    return `${modelLabel} · ${formatOrtSummary(r.ort_dylib)}`;
  };

  return (
    <View testID="panel-coastal" class="gap-4">
      <View class="flex-row gap-3">
        <NumberField
          label="最大钓获数"
          testID="coastal-max-catches"
          value={() =>
            props.isEmptyField("coastal.max_catches")
              ? null
              : props.config().max_catches
          }
          min={0}
          max={U32_MAX}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("coastal.max_catches")}
          onChange={(v) => props.onNumberChange("max_catches", v)}
        />
        <NumberField
          label="最长运行(分)"
          testID="coastal-max-duration"
          value={() =>
            props.isEmptyField("coastal.max_duration_min")
              ? null
              : props.config().max_duration_min
          }
          min={0}
          max={U32_MAX}
          step={5}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("coastal.max_duration_min")}
          onChange={(v) => props.onNumberChange("max_duration_min", v)}
        />
        <NumberField
          label="无鱼超时(分)"
          testID="coastal-no-catch-timeout"
          value={() =>
            props.isEmptyField("coastal.no_catch_timeout_min")
              ? null
              : props.config().no_catch_timeout_min
          }
          min={0}
          max={U32_MAX}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("coastal.no_catch_timeout_min")}
          onChange={(v) => props.onNumberChange("no_catch_timeout_min", v)}
        />
      </View>

      <SegmentedRadioField
        label="目标鱼影品质"
        options={TARGET_QUALITY_OPTIONS}
        value={() => props.config().target_quality}
        disabled={props.disabled}
        onChange={props.onTargetQualityChange}
      />

      <View class="flex-row gap-6">
        <SwitchField
          label="木栈桥距离场绕行"
          testID="coastal-pier-bypass"
          checked={() => props.config().pier_bypass_enabled}
          disabled={props.disabled}
          onChange={props.onPierBypassChange}
        />
        <SwitchField
          label="自动吃便携食物"
          testID="coastal-auto-eat"
          checked={() => props.config().auto_eat}
          disabled={props.disabled}
          onChange={props.onAutoEatChange}
        />
      </View>

      <FishingDailyReportCard
        report={props.dailyReport}
        testIdPrefix="coastal"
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
            testID="coastal-readiness-summary"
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
