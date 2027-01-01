import { Text, View } from "nsh";
import type { FishingDailyReport } from "../types";
import { formatDurationShort } from "./LiveTelemetryStrip";

export interface FishingDailyReportCardProps {
  report: () => FishingDailyReport | null;
  testIdPrefix: string;
}

function formatHourLabel(hour: number): string {
  return `${String(hour).padStart(2, "0")}:00`;
}

export function FishingDailyReportCard(props: FishingDailyReportCardProps) {
  return (
    <View
      testID={`${props.testIdPrefix}-daily-report`}
      class="pt-3 border-t border-border gap-2.5"
    >
      {() => {
        const rep = props.report();
        if (!rep) {
          return (
            <Text class="text-[12px] text-muted-foreground">
              今日钓鱼日报加载中…
            </Text>
          );
        }

        const recentSlots = rep.hourly_slots.slice(-6);
        const curEstText =
          rep.current_hour_estimated_per_hour !== null
            ? `${rep.current_hour_estimated_per_hour.toFixed(1)}/h`
            : "--";
        const prevRateText =
          rep.previous_hour_per_hour !== null
            ? `${rep.previous_hour_per_hour.toFixed(1)}/h`
            : "--";

        return (
          <>
            <View class="flex-row items-center justify-between">
              <Text
                testID={`${props.testIdPrefix}-daily-title`}
                class="text-[12px] font-semibold text-foreground tabular-nums"
              >
                {`今日钓鱼日报 (${rep.game_day} · 06:00 日切)`}
              </Text>
              <Text
                testID={`${props.testIdPrefix}-daily-sessions`}
                class="text-[11px] text-muted-foreground tabular-nums"
              >
                {`${rep.sessions} 场 · 有效 ${formatDurationShort(rep.active_secs)}`}
              </Text>
            </View>

            <View class="flex-row gap-2">
              <View class="flex-1 px-2.5 py-2 rounded border border-border bg-muted/30 gap-0.5">
                <Text class="text-[10px] text-muted-foreground">今日钓获</Text>
                <Text
                  testID={`${props.testIdPrefix}-daily-catches`}
                  class="text-[13px] font-semibold text-foreground tabular-nums"
                >
                  {String(rep.stats.catches)}
                </Text>
                <Text class="text-[10px] text-muted-foreground tabular-nums">
                  {`池塘 ${rep.pond_catches} / 海钓 ${rep.coastal_catches}`}
                </Text>
              </View>

              <View class="flex-1 px-2.5 py-2 rounded border border-border bg-muted/30 gap-0.5">
                <Text class="text-[10px] text-muted-foreground">金影钓获</Text>
                <Text
                  testID={`${props.testIdPrefix}-daily-gold`}
                  class="text-[13px] font-semibold text-foreground tabular-nums"
                >
                  {String(rep.stats.gold_shadow_catches)}
                </Text>
                <Text class="text-[10px] text-muted-foreground tabular-nums">
                  {`新图鉴 ${rep.stats.new_catches} · 抛竿 ${rep.stats.casts}`}
                </Text>
              </View>

              <View class="flex-1 px-2.5 py-2 rounded border border-border bg-muted/30 gap-0.5">
                <Text class="text-[10px] text-muted-foreground">
                  效率 / 命中率
                </Text>
                <Text
                  testID={`${props.testIdPrefix}-daily-rate`}
                  class="text-[13px] font-semibold text-foreground tabular-nums"
                >
                  {`${rep.catches_per_hour.toFixed(1)}/h`}
                </Text>
                <Text class="text-[10px] text-muted-foreground tabular-nums">
                  {`命中 ${rep.catch_rate_pct.toFixed(0)}% · 跑鱼 ${rep.stats.escaped}`}
                </Text>
              </View>

              <View class="flex-1 px-2.5 py-2 rounded border border-border bg-muted/30 gap-0.5">
                <Text class="text-[10px] text-muted-foreground">
                  进食 / 红线
                </Text>
                <Text
                  testID={`${props.testIdPrefix}-daily-safety`}
                  class="text-[13px] font-semibold text-foreground tabular-nums"
                >
                  {`${rep.stats.auto_eats} / ${rep.stats.red_line_releases}`}
                </Text>
                <Text class="text-[10px] text-muted-foreground tabular-nums">
                  {`取消 ${rep.stats.cancelled} · 超时 ${rep.stats.timed_out}`}
                </Text>
              </View>
            </View>

            <View class="flex-row items-center justify-between gap-2">
              <Text
                testID={`${props.testIdPrefix}-daily-hour-compare`}
                class="text-[11px] text-muted-foreground tabular-nums"
              >
                {`上小时 ${formatHourLabel(rep.previous_hour)}: ${rep.previous_hour_catches} 条 (${prevRateText}) · 本小时 ${formatHourLabel(rep.current_hour)}: ${rep.current_hour_catches} 条 (预估 ${curEstText})`}
              </Text>
            </View>

            {recentSlots.length === 0 ? (
              <Text
                testID={`${props.testIdPrefix}-daily-hourly-empty`}
                class="text-[11px] text-muted-foreground"
              >
                今日暂无分时段钓鱼记录
              </Text>
            ) : (
              <View
                testID={`${props.testIdPrefix}-daily-hourly-list`}
                class="flex-row flex-wrap gap-1.5"
              >
                {recentSlots.map((slot) => (
                  <View
                    testID={`${props.testIdPrefix}-daily-slot-${slot.hour}`}
                    class={
                      slot.is_current_hour
                        ? "px-2 py-1 rounded border border-foreground/30 bg-muted/60"
                        : "px-2 py-1 rounded border border-border bg-muted/20"
                    }
                  >
                    <Text class="text-[11px] text-foreground tabular-nums">
                      {`${slot.label}  ${slot.catches}条${slot.catches_per_hour !== null ? ` (${slot.catches_per_hour.toFixed(0)}/h)` : ""}`}
                    </Text>
                  </View>
                ))}
              </View>
            )}
          </>
        );
      }}
    </View>
  );
}
