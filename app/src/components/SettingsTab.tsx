import { cleanup, Clipboard, signal, Text, View } from "nsh";
import { Button, Input } from "nsh/base";
import { ESTOP_VK_PRESETS } from "../bridge";
import type {
  AppConfig,
  ReadinessReport,
  ResolvedAssets,
} from "../types";
import { NumberField, SegmentedRadioField } from "./FormPrimitives";
import { type ClipboardWriteFn, mapClipboardWriteFeedback } from "./LogPanel";

export interface DiagnosticsErrorState {
  message: string;
  copyablePath: string | null;
}

export interface SettingsTabProps {
  config: () => AppConfig;
  configPath: () => string;
  resolvedAssets: () => ResolvedAssets | null;
  readiness: () => ReadinessReport | null;
  readinessError: () => string | null;
  disabled: () => boolean;
  isDirty: () => boolean;
  diagnosticsDirDirty: () => boolean;
  logsDirDirty: () => boolean;
  canSave: () => boolean;
  isEmptyField: (key: string) => boolean;
  diagnosticsError: () => DiagnosticsErrorState | null;
  logsError: () => DiagnosticsErrorState | null;
  saveFeedback: () => string | null;
  refreshingReadiness: () => boolean;
  writeClipboardText?: ClipboardWriteFn;
  onEstopVkChange: (vk: number) => void;
  onFreezeThresholdChange: (value: number | null) => void;
  onDiagnosticMaxFilesChange: (value: number | null) => void;
  onDiagnosticsDirChange: (value: string) => void;
  onLogMaxFilesChange: (value: number | null) => void;
  onLogsDirChange: (value: string) => void;
  onOpenDiagnosticsDir: () => void;
  onOpenLogsDir: () => void;
  onSaveConfig: () => void;
  onRefreshReadiness: () => void;
  onResetConfig: () => void;
}

const ESTOP_OPTIONS = ESTOP_VK_PRESETS.map((item) => ({
  value: item.vk,
  label: item.label,
  testID: `settings-estop-${item.shortLabel.toLowerCase()}`,
}));

interface PathRowProps {
  label: string;
  value: () => string;
  note?: () => string | null;
  testID?: string;
}

function PathRow(props: PathRowProps) {
  return (
    <View class="flex-row items-baseline justify-between gap-3 py-1">
      <Text class="text-[12px] font-medium text-muted-foreground">
        {props.label}
      </Text>
      <View class="flex-1 items-end gap-1">
        <Text
          testID={props.testID}
          class="text-[12px] text-foreground text-right"
        >
          {props.value()}
        </Text>
        {props.note && props.note() && (
          <Text class="text-[12px] text-muted-foreground text-right">
            {props.note!()}
          </Text>
        )}
      </View>
    </View>
  );
}

export function SettingsTab(props: SettingsTabProps) {
  const pathCopyFeedback = signal<string | null>(null);
  let copyTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  cleanup(() => {
    disposed = true;
    if (copyTimer !== null) {
      clearTimeout(copyTimer);
      copyTimer = null;
    }
  });

  const handleCopyPath = async (absPath: string) => {
    const writer: ClipboardWriteFn =
      props.writeClipboardText ?? ((s) => Clipboard.writeText(s));
    try {
      const outcome = await writer(absPath);
      if (disposed) return;
      pathCopyFeedback.set(mapClipboardWriteFeedback(outcome));
    } catch {
      if (disposed) return;
      pathCopyFeedback.set("复制失败");
    }
    if (copyTimer !== null) {
      clearTimeout(copyTimer);
    }
    copyTimer = setTimeout(() => {
      copyTimer = null;
      if (!disposed) pathCopyFeedback.set(null);
    }, 1500);
  };

  const ortPathDisplay = () => {
    const r = props.readiness();
    if (r) {
      switch (r.ort_dylib.status) {
        case "bundled_ready":
          return `${r.ort_dylib.path ?? ""}（内置已就绪）`;
        case "bundled_missing":
          return `${r.ort_dylib.path ?? ""}（内置文件缺失）`;
        case "custom_ready":
          return `${r.ort_dylib.path ?? ""}（自定义已就绪）`;
        case "custom_missing":
          return `${r.ort_dylib.path ?? ""}（自定义文件缺失）`;
        case "system_default":
          return "系统默认";
      }
    }
    const assets = props.resolvedAssets();
    if (!assets || !assets.ort_dylib) return "系统默认";
    return assets.ort_dylib;
  };

  return (
    <View testID="panel-settings" class="gap-4">
      <SegmentedRadioField
        label="急停热键 (estop_vk)"
        options={ESTOP_OPTIONS}
        value={() => props.config().estop_vk}
        disabled={props.disabled}
        onChange={props.onEstopVkChange}
      />

      <View class="flex-row gap-3">
        <NumberField
          label="冻帧急停阈值"
          unit="ms"
          testID="settings-freeze-threshold"
          value={() =>
            props.isEmptyField("settings.freeze_threshold_ms")
              ? null
              : props.config().freeze_threshold_ms
          }
          min={500}
          max={10000}
          step={100}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("settings.freeze_threshold_ms")}
          onChange={props.onFreezeThresholdChange}
        />
        <NumberField
          label="诊断图保留上限"
          unit="张"
          testID="settings-diag-max-files"
          value={() =>
            props.isEmptyField("settings.diagnostic_max_files")
              ? null
              : props.config().diagnostic_max_files
          }
          min={1}
          max={500}
          step={10}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("settings.diagnostic_max_files")}
          onChange={props.onDiagnosticMaxFilesChange}
        />
        <NumberField
          label="日志保留上限"
          unit="个"
          testID="settings-log-max-files"
          value={() =>
            props.isEmptyField("settings.log_max_files")
              ? null
              : props.config().log_max_files
          }
          min={1}
          max={90}
          step={1}
          disabled={props.disabled}
          invalid={() => props.isEmptyField("settings.log_max_files")}
          onChange={props.onLogMaxFilesChange}
        />
      </View>

      <View class="gap-1">
        <Text class="text-[13px] font-medium text-foreground">诊断图目录</Text>
        <View class="flex-row items-center gap-2">
          <Input
            testID="settings-diagnostics-dir"
            value={props.config().diagnostics_dir}
            readonly={props.disabled()}
            placeholder="diagnostics"
            onChange={(e) => props.onDiagnosticsDirChange(e.value)}
            class="flex-1 px-3 py-2 rounded-[4px] border border-input bg-background text-[13px] text-foreground"
          />
          <Button
            testID="open-diagnostics-btn"
            disabled={props.disabled() || props.diagnosticsDirDirty()}
            onPress={props.onOpenDiagnosticsDir}
            class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
          >
            <Text class="text-[13px] font-medium text-secondary-foreground">
              打开目录
            </Text>
          </Button>
        </View>
        {props.diagnosticsDirDirty() && (
          <Text
            testID="diagnostics-dir-dirty-hint"
            class="text-[12px] text-amber-700 dark:text-amber-300"
          >
            诊断目录尚未保存，请先保存配置后再打开
          </Text>
        )}
        {props.diagnosticsError() !== null && (
          <View class="flex-row items-center justify-between gap-2 pt-1">
            <Text
              testID="diagnostics-dir-error"
              class="flex-1 text-[12px] text-destructive"
            >
              {props.diagnosticsError()!.message}
            </Text>
            {props.diagnosticsError()!.copyablePath !== null && (
              <Button
                testID="copy-diagnostics-path-btn"
                onPress={() => {
                  const p = props.diagnosticsError()?.copyablePath;
                  if (p) void handleCopyPath(p);
                }}
                class="px-2 py-1 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80"
              >
                <Text class="text-[12px] font-medium text-secondary-foreground">
                  {pathCopyFeedback() ?? "复制路径"}
                </Text>
              </Button>
            )}
          </View>
        )}
      </View>

      <View class="gap-1">
        <Text class="text-[13px] font-medium text-foreground">运行日志目录</Text>
        <View class="flex-row items-center gap-2">
          <Input
            testID="settings-logs-dir"
            value={props.config().logs_dir}
            readonly={props.disabled()}
            placeholder="logs"
            onChange={(e) => props.onLogsDirChange(e.value)}
            class="flex-1 px-3 py-2 rounded-[4px] border border-input bg-background text-[13px] text-foreground"
          />
          <Button
            testID="open-logs-btn"
            disabled={props.disabled() || props.logsDirDirty()}
            onPress={props.onOpenLogsDir}
            class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
          >
            <Text class="text-[13px] font-medium text-secondary-foreground">
              打开目录
            </Text>
          </Button>
        </View>
        {props.logsDirDirty() && (
          <Text
            testID="logs-dir-dirty-hint"
            class="text-[12px] text-amber-700 dark:text-amber-300"
          >
            日志目录尚未保存，请先保存配置后再打开
          </Text>
        )}
        {props.logsError() !== null && (
          <View class="flex-row items-center justify-between gap-2 pt-1">
            <Text
              testID="logs-dir-error"
              class="flex-1 text-[12px] text-destructive"
            >
              {props.logsError()!.message}
            </Text>
            {props.logsError()!.copyablePath !== null && (
              <Button
                testID="copy-logs-path-btn"
                onPress={() => {
                  const p = props.logsError()?.copyablePath;
                  if (p) void handleCopyPath(p);
                }}
                class="px-2 py-1 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80"
              >
                <Text class="text-[12px] font-medium text-secondary-foreground">
                  {pathCopyFeedback() ?? "复制路径"}
                </Text>
              </Button>
            )}
          </View>
        )}
      </View>

      <View class="flex-row items-center justify-between pt-2 border-t border-border gap-3">
        <View class="flex-row items-center gap-2">
          <Button
            testID="save-config-btn"
            disabled={props.disabled() || !props.canSave()}
            onPress={props.onSaveConfig}
            class="px-3 py-2 rounded-[4px] bg-secondary border border-foreground/25 hover:bg-secondary/80 disabled:opacity-50"
          >
            <Text class="text-[13px] font-semibold text-foreground">
              保存配置
            </Text>
          </Button>
          <Button
            testID="refresh-readiness-btn"
            disabled={props.refreshingReadiness()}
            onPress={props.onRefreshReadiness}
            class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
          >
            <Text class="text-[13px] font-medium text-secondary-foreground">
              {props.refreshingReadiness() ? "检测中…" : "重新检测资源"}
            </Text>
          </Button>
          <Button
            testID="reset-config-btn"
            disabled={props.disabled()}
            onPress={props.onResetConfig}
            class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
          >
            <Text class="text-[13px] font-medium text-secondary-foreground">
              恢复默认
            </Text>
          </Button>
        </View>

        <View class="flex-row items-center gap-2">
          {props.isDirty() && (
            <Text
              testID="dirty-indicator"
              class="text-[12px] font-medium text-amber-700 dark:text-amber-300"
            >
              有未保存更改
            </Text>
          )}
          {!props.isDirty() && props.saveFeedback() !== null && (
            <Text
              testID="save-feedback"
              class="text-[12px] text-muted-foreground"
            >
              {props.saveFeedback()}
            </Text>
          )}
        </View>
      </View>

      <View class="pt-3 border-t border-border gap-1">
        <Text class="text-[13px] font-semibold text-foreground">
          只读资源路径
        </Text>
        {props.readinessError() !== null && (
          <Text
            testID="readiness-error"
            class="text-[12px] font-medium text-destructive"
          >
            资源检测失败：{props.readinessError()}
          </Text>
        )}
        <PathRow
          label="petit-kit.json"
          testID="path-config"
          value={props.configPath}
        />
        <PathRow
          label="logs_dir"
          testID="path-logs"
          value={() =>
            props.readiness()?.logs_dir.path ??
            props.resolvedAssets()?.logs_dir ??
            "未解析"
          }
        />
        <PathRow
          label="fishing_calibration.json"
          testID="path-calibration"
          value={() =>
            props.readiness()?.calibration.path ??
            props.resolvedAssets()?.calibration_path ??
            "未解析"
          }
        />
        <PathRow
          label="fishing_ledger.json"
          testID="path-ledger"
          value={() =>
            props.readiness()?.ledger.path ??
            props.resolvedAssets()?.ledger_path ??
            "未解析"
          }
        />
        <PathRow
          label="templates_dir"
          testID="path-templates"
          value={() =>
            props.readiness()?.templates.dir ??
            props.resolvedAssets()?.templates_dir ??
            "未解析"
          }
        />
        <PathRow
          label="models_dir"
          testID="path-models"
          value={() =>
            props.readiness()?.pond_models.dir ??
            props.resolvedAssets()?.models_dir ??
            "未解析"
          }
        />
        <PathRow
          label="ort_dylib"
          testID="path-ort-dylib"
          value={ortPathDisplay}
          note={() => "修改 ORT 路径需重启应用"}
        />
      </View>
    </View>
  );
}
