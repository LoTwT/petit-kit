import { cleanup, Clipboard, Scroll, signal, Text, View } from "nsh";
import { Button } from "nsh/base";
import { formatLogTimestamp, matchesLogFilter } from "../bridge";
import type { LogEntry, LogLevelFilter } from "../types";

export type ClipboardWriteFn = (
  text: string,
) => Promise<"written" | "failed" | "requested">;

export interface LogPanelProps {
  entries: () => LogEntry[];
  droppedCount: () => number;
  filter: () => LogLevelFilter;
  openLogsDisabled?: () => boolean;
  writeClipboardText?: ClipboardWriteFn;
  onFilterChange: (next: LogLevelFilter) => void;
  onOpenLogsDir?: () => void;
  onClearView: () => void;
}

const FILTERS: ReadonlyArray<{
  value: LogLevelFilter;
  label: string;
  testID: string;
}> = [
  { value: "ALL", label: "全部", testID: "log-filter-all" },
  { value: "WARN", label: "WARN+", testID: "log-filter-warn" },
  { value: "ERROR", label: "ERROR", testID: "log-filter-error" },
];

function levelClass(level: string): string {
  const upper = level.toUpperCase();
  if (upper === "ERROR") {
    return "text-[12px] font-semibold text-destructive tabular-nums";
  }
  if (upper === "WARN" || upper === "WARNING") {
    return "text-[12px] font-semibold text-amber-700 dark:text-amber-300 tabular-nums";
  }
  return "text-[12px] font-medium text-muted-foreground tabular-nums";
}

export function mapClipboardWriteFeedback(
  result: "written" | "failed" | "requested",
): string {
  if (result === "written") return "已复制";
  if (result === "requested") return "已提交复制";
  return "复制失败";
}

export function LogPanel(props: LogPanelProps) {
  const copyFeedback = signal<string | null>(null);
  let copyTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  cleanup(() => {
    disposed = true;
    if (copyTimer !== null) {
      clearTimeout(copyTimer);
      copyTimer = null;
    }
  });

  const visibleEntries = () =>
    props.entries().filter((entry) => matchesLogFilter(entry, props.filter()));

  const scheduleFeedbackClear = () => {
    if (copyTimer !== null) {
      clearTimeout(copyTimer);
    }
    copyTimer = setTimeout(() => {
      copyTimer = null;
      if (!disposed) {
        copyFeedback.set(null);
      }
    }, 1500);
  };

  const handleCopy = async () => {
    const rows = visibleEntries();
    const text = rows
      .map(
        (entry) =>
          `[${formatLogTimestamp(entry.timestamp_ms)}] [${entry.level}] ${entry.message}`,
      )
      .join("\n");
    const writer: ClipboardWriteFn =
      props.writeClipboardText ?? ((s) => Clipboard.writeText(s));
    try {
      const outcome = await writer(text);
      if (disposed) return;
      copyFeedback.set(mapClipboardWriteFeedback(outcome));
    } catch {
      if (disposed) return;
      copyFeedback.set("复制失败");
    }
    scheduleFeedbackClear();
  };

  return (
    <View
      testID="log-panel"
      class="h-[172px] border-t border-border bg-muted/30"
    >
      <View class="flex-row items-center justify-between px-4 py-2 border-b border-border/70 gap-2">
        <View class="flex-row items-center gap-2">
          <Text class="text-[13px] font-semibold text-foreground">
            运行日志
          </Text>
          <Text
            testID="log-count"
            class="text-[12px] text-muted-foreground tabular-nums"
          >
            {visibleEntries().length}
          </Text>
        </View>

        <View class="flex-row items-center gap-2">
          <View class="flex-row items-center gap-1">
            {FILTERS.map((item) => (
              <Button
                testID={item.testID}
                selected={props.filter() === item.value}
                onPress={() => props.onFilterChange(item.value)}
                class={
                  props.filter() === item.value
                    ? "px-2 py-1 rounded-[4px] bg-secondary border border-border"
                    : "px-2 py-1 rounded-[4px] hover:bg-secondary/60"
                }
              >
                <Text
                  class={
                    props.filter() === item.value
                      ? "text-[12px] font-semibold text-foreground"
                      : "text-[12px] text-muted-foreground"
                  }
                >
                  {item.label}
                </Text>
              </Button>
            ))}
          </View>

          <Button
            testID="log-copy-btn"
            disabled={visibleEntries().length === 0}
            onPress={() => {
              void handleCopy();
            }}
            class="px-2 py-1 rounded-[4px] bg-secondary/70 hover:bg-secondary disabled:opacity-40"
          >
            <Text class="text-[12px] font-medium text-secondary-foreground">
              {copyFeedback() ?? "复制"}
            </Text>
          </Button>

          {props.onOpenLogsDir && (
            <Button
              testID="log-open-dir-btn"
              disabled={props.openLogsDisabled ? props.openLogsDisabled() : false}
              onPress={props.onOpenLogsDir}
              class="px-2 py-1 rounded-[4px] bg-secondary/70 hover:bg-secondary disabled:opacity-40"
            >
              <Text class="text-[12px] font-medium text-secondary-foreground">
                目录
              </Text>
            </Button>
          )}

          <Button
            testID="log-clear-btn"
            disabled={props.entries().length === 0 && props.droppedCount() === 0}
            onPress={props.onClearView}
            class="px-2 py-1 rounded-[4px] bg-secondary/70 hover:bg-secondary disabled:opacity-40"
          >
            <Text class="text-[12px] font-medium text-secondary-foreground">
              清空视图
            </Text>
          </Button>
        </View>
      </View>

      <Scroll testID="log-scroll" class="flex-1 px-4 py-2">
        {props.droppedCount() > 0 && (
          <View testID="log-overflow-notice" class="pb-1">
            <Text class="text-[12px] font-medium text-amber-700 dark:text-amber-300 tabular-nums">
              已跳过 {props.droppedCount()} 条超出环形缓冲区的历史日志
            </Text>
          </View>
        )}

        {visibleEntries().length === 0 ? (
          <View class="py-4">
            <Text
              testID="log-empty-text"
              class="text-[12px] text-muted-foreground"
            >
              暂无日志
            </Text>
          </View>
        ) : (
          <View class="gap-1">
            {visibleEntries().map((entry) => (
              <View class="flex-row items-baseline gap-2">
                <Text class="text-[12px] text-muted-foreground tabular-nums">
                  {formatLogTimestamp(entry.timestamp_ms)}
                </Text>
                <Text class={levelClass(entry.level)}>
                  {entry.level.toUpperCase()}
                </Text>
                <Text class="flex-1 text-[12px] text-foreground">
                  {entry.message}
                </Text>
              </View>
            ))}
          </View>
        )}
      </Scroll>
    </View>
  );
}
