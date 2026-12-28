import { Text, View } from "nsh";
import type {
  CookMaxQuality,
  CookingConfig,
  ReadinessReport,
  ValidationReport,
} from "../types";
import {
  NumberField,
  SegmentedRadioField,
  SwitchField,
  U32_MAX,
  ValidationIssuesList,
} from "./FormPrimitives";

export interface CookingTabProps {
  config: () => CookingConfig;
  disabled: () => boolean;
  isEmptyField: (key: string) => boolean;
  readiness: () => ReadinessReport | null;
  readinessError: () => string | null;
  validation: () => ValidationReport | null;
  validationLoading: () => boolean;
  onNumberChange: (field: "max_rounds", value: number | null) => void;
  onQualityChange: (quality: CookMaxQuality) => void;
  onAutoMaxBatchChange: (enabled: boolean) => void;
}

const QUALITY_OPTIONS: ReadonlyArray<{
  value: CookMaxQuality;
  label: string;
  testID: string;
}> = [
  { value: "white", label: "白", testID: "cooking-quality-white" },
  { value: "blue", label: "蓝", testID: "cooking-quality-blue" },
  { value: "purple", label: "紫", testID: "cooking-quality-purple" },
  { value: "gold", label: "金", testID: "cooking-quality-gold" },
];

export function CookingTab(props: CookingTabProps) {
  const readinessSummary = () => {
    const r = props.readiness();
    if (!r) return "资源就绪状态检测中…";
    const tplCount = r.templates.embedded_core_count;
    const embeddedLabel = r.templates.embedded_ready
      ? `内置 ${tplCount} 模板已就绪`
      : `内置 ${tplCount} 模板未就绪`;
    const bagStatus = r.templates.bag_full_error
      ? "cook_bag_full.png 加载失败"
      : r.templates.bag_full_present
        ? "cook_bag_full.png 已就绪"
        : "cook_bag_full.png 未提供";
    return `${embeddedLabel} · ${bagStatus}`;
  };

  return (
    <View testID="panel-cooking" class="gap-4">
      <View class="flex-row gap-4">
        <NumberField
          label="最大轮数"
          hint="0 = 一直做到材料不足"
          testID="cooking-max-rounds"
          value={() =>
            props.isEmptyField("cooking.max_rounds")
              ? null
              : props.config().max_rounds
          }
          min={0}
          max={U32_MAX}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("cooking.max_rounds")}
          onChange={(v) => props.onNumberChange("max_rounds", v)}
        />
      </View>

      <SegmentedRadioField
        label="最高允许食材品质"
        options={QUALITY_OPTIONS}
        value={() => props.config().max_quality}
        disabled={props.disabled}
        onChange={props.onQualityChange}
      />

      <SwitchField
        label="每轮自动拉满数量"
        testID="cooking-auto-max-batch"
        checked={() => props.config().auto_max_batch}
        disabled={props.disabled}
        onChange={props.onAutoMaxBatchChange}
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
            testID="cooking-readiness-summary"
            class="text-[12px] text-muted-foreground tabular-nums"
          >
            {readinessSummary()}
          </Text>
        )}
        {props.readinessError() === null &&
          props.readiness()?.templates.bag_full_error && (
            <Text
              testID="cooking-bag-full-error"
              class="text-[12px] font-medium text-destructive"
            >
              cook_bag_full.png 损坏或无法解码：
              {props.readiness()!.templates.bag_full_error}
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
