import { Text, View } from "nsh";
import { NumberInput, Radio, RadioGroup, Switch } from "nsh/base";
import type { OrtDylibReadiness, ValidationReport } from "../types";

export const U32_MAX = 4294967295;

export interface SegmentedOption<T extends string | number> {
  value: T;
  label: string;
  testID: string;
}

export interface SegmentedRadioProps<T extends string | number> {
  label: string;
  options: ReadonlyArray<SegmentedOption<T>>;
  value: () => T;
  disabled: () => boolean;
  onChange: (next: T) => void;
}

export function SegmentedRadioField<T extends string | number>(
  props: SegmentedRadioProps<T>,
) {
  return (
    <View class="gap-2">
      <Text class="text-[13px] font-medium text-foreground">{props.label}</Text>
      <RadioGroup
        axis="horizontal"
        accessibilityLabel={props.label}
        class="flex-row flex-wrap gap-2"
      >
        {props.options.map((opt) => (
          <Radio
            testID={opt.testID}
            checked={props.value() === opt.value}
            disabled={props.disabled()}
            onChange={(e) => {
              if (e.checked) props.onChange(opt.value);
            }}
            class={
              props.value() === opt.value
                ? "px-3 py-2 rounded-[4px] bg-secondary border border-foreground/30 disabled:opacity-50"
                : "px-3 py-2 rounded-[4px] bg-background border border-border hover:bg-muted disabled:opacity-50"
            }
          >
            <Text
              class={
                props.value() === opt.value
                  ? "text-[13px] font-semibold text-foreground"
                  : "text-[13px] text-muted-foreground"
              }
            >
              {opt.label}
            </Text>
          </Radio>
        ))}
      </RadioGroup>
    </View>
  );
}

export interface NumberFieldProps {
  label: string;
  hint?: string;
  unit?: string;
  testID: string;
  value: () => number | null;
  min?: number;
  max?: number;
  step?: number;
  disabled: () => boolean;
  invalid?: () => boolean;
  onChange: (value: number | null) => void;
}

export function NumberField(props: NumberFieldProps) {
  return (
    <View class="flex-1 gap-1">
      <View class="flex-row items-baseline justify-between gap-2">
        <Text class="text-[13px] font-medium text-foreground">
          {props.label}
        </Text>
        {props.hint && (
          <Text class="text-[12px] text-muted-foreground">{props.hint}</Text>
        )}
      </View>
      <NumberInput
        testID={props.testID}
        value={props.value()}
        min={props.min ?? 0}
        max={props.max ?? null}
        step={props.step ?? 1}
        disabled={props.disabled()}
        onChange={(e) => props.onChange(e.value)}
        class="flex-row items-center rounded-[4px] border border-input bg-background disabled:opacity-50"
        inputClass="flex-1 px-2 py-2 text-[13px] text-foreground text-center tabular-nums"
        decrementButtonClass="px-3 py-2 border-r border-border hover:bg-muted active:bg-secondary disabled:opacity-40"
        incrementButtonClass="px-3 py-2 border-l border-border hover:bg-muted active:bg-secondary disabled:opacity-40"
        decrementButton={
          <Text class="text-[13px] font-medium text-foreground">-</Text>
        }
        incrementButton={
          <Text class="text-[13px] font-medium text-foreground">+</Text>
        }
        suffix={
          props.unit ? (
            <Text class="pr-2 text-[12px] text-muted-foreground">
              {props.unit}
            </Text>
          ) : undefined
        }
      />
      {props.invalid && props.invalid() && (
        <Text class="text-[12px] text-destructive">请输入有效数值</Text>
      )}
    </View>
  );
}

export interface SwitchFieldProps {
  label: string;
  testID: string;
  checked: () => boolean;
  disabled: () => boolean;
  onChange: (checked: boolean) => void;
}

export function SwitchField(props: SwitchFieldProps) {
  return (
    <View class="flex-row items-center justify-between py-1 gap-4">
      <Text class="text-[13px] font-medium text-foreground">{props.label}</Text>
      <Switch
        testID={props.testID}
        checked={props.checked()}
        disabled={props.disabled()}
        onChange={(e) => props.onChange(e.checked)}
        class="flex-row items-center disabled:opacity-50"
        trackClass="w-10 h-6 rounded-full bg-input checked:bg-primary p-1"
        thumbClass="w-4 h-4 rounded-full bg-background checked:translate-x-4"
      />
    </View>
  );
}

export function formatOrtSummary(ort: OrtDylibReadiness | null | undefined): string {
  if (!ort) return "ORT 检测中";
  switch (ort.status) {
    case "bundled_ready":
      return "ORT 内置就绪";
    case "bundled_missing":
      return "ORT 内置缺失";
    case "custom_ready":
      return "ORT 自定义就绪";
    case "custom_missing":
      return "ORT 自定义缺失";
    case "system_default":
      return "ORT 系统默认";
  }
}

export interface ValidationListProps {
  validation: () => ValidationReport | null;
  loading: () => boolean;
}

export function ValidationIssuesList(props: ValidationListProps) {
  return (
    <View class="gap-1">
      {props.loading() && (
        <Text class="text-[12px] text-muted-foreground">正在校验启动条件…</Text>
      )}
      {!props.loading() &&
        props.validation() !== null &&
        props.validation()!.blockers.length > 0 && (
          <View testID="validation-blockers" class="gap-1">
            {props.validation()!.blockers.map((issue) => (
              <Text class="text-[12px] font-medium text-destructive">
                阻断 [{issue.code}]：{issue.message}
              </Text>
            ))}
          </View>
        )}
      {!props.loading() &&
        props.validation() !== null &&
        props.validation()!.warnings.length > 0 && (
          <View testID="validation-warnings" class="gap-1">
            {props.validation()!.warnings.map((issue) => (
              <Text class="text-[12px] text-amber-700 dark:text-amber-300">
                提示 [{issue.code}]：{issue.message}
              </Text>
            ))}
          </View>
        )}
    </View>
  );
}
