import { Text, View } from "nsh";
import { Button } from "nsh/base";

export interface DismissibleAlert {
  id: string;
  tone: "error" | "warning";
  title: string;
  detail: string | null;
}

export interface AlertBannerProps {
  wedged: () => boolean;
  configLoadError: () => string | null;
  configUnavailableError: () => string | null;
  pollError: () => string | null;
  alert: () => DismissibleAlert | null;
  resetDisabled: () => boolean;
  onResetCorruptConfig: () => void;
  onRetryLoadConfig: () => void;
  onDismissAlert: () => void;
}

export function AlertBanner(props: AlertBannerProps) {
  const hasAny = () =>
    props.wedged() ||
    props.configLoadError() !== null ||
    props.configUnavailableError() !== null ||
    props.pollError() !== null ||
    props.alert() !== null;

  return (
    <View>
      {hasAny() && (
        <View class="border-b border-border">
          {props.wedged() && (
            <View
              testID="wedged-banner"
              class="px-4 py-3 bg-destructive/15 gap-1"
            >
              <Text class="text-[13px] font-semibold text-destructive">
                后台线程未在限定时间内退出，物理输入已解除保护，请重启应用。
              </Text>
            </View>
          )}

          {props.configLoadError() !== null && (
            <View
              testID="config-load-error-banner"
              class="flex-row items-center justify-between px-4 py-3 bg-destructive/10 gap-3"
            >
              <View class="flex-1 gap-1">
                <Text class="text-[13px] font-semibold text-destructive">
                  配置文件加载失败（已阻止启动以防止覆盖）
                </Text>
                <Text class="text-[12px] text-foreground">
                  {props.configLoadError()}
                </Text>
              </View>
              <Button
                testID="reset-corrupt-config-btn"
                disabled={props.resetDisabled()}
                onPress={props.onResetCorruptConfig}
                class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
              >
                <Text class="text-[12px] font-medium text-secondary-foreground">
                  重置为默认配置
                </Text>
              </Button>
            </View>
          )}

          {props.configLoadError() === null &&
            props.configUnavailableError() !== null && (
              <View
                testID="config-unavailable-banner"
                class="flex-row items-center justify-between px-4 py-3 bg-destructive/10 gap-3"
              >
                <View class="flex-1 gap-1">
                  <Text class="text-[13px] font-semibold text-destructive">
                    配置未就绪（已锁定启动与保存）
                  </Text>
                  <Text class="text-[12px] text-foreground">
                    {props.configUnavailableError()}
                  </Text>
                </View>
                <Button
                  testID="retry-load-config-btn"
                  disabled={props.resetDisabled()}
                  onPress={props.onRetryLoadConfig}
                  class="px-3 py-2 rounded-[4px] bg-secondary border border-border hover:bg-secondary/80 disabled:opacity-50"
                >
                  <Text class="text-[12px] font-medium text-secondary-foreground">
                    重试加载
                  </Text>
                </Button>
              </View>
            )}

          {props.pollError() !== null && (
            <View
              testID="poll-error-banner"
              class="px-4 py-2 bg-amber-500/12 gap-1"
            >
              <Text class="text-[12px] font-semibold text-amber-800 dark:text-amber-200">
                状态同步通信异常（恢复后自动清除）：{props.pollError()}
              </Text>
            </View>
          )}

          {props.alert() !== null && (
            <View
              testID="alert-banner"
              class={
                props.alert()?.tone === "warning"
                  ? "flex-row items-start justify-between px-4 py-3 bg-amber-500/12 gap-3"
                  : "flex-row items-start justify-between px-4 py-3 bg-destructive/10 gap-3"
              }
            >
              <View class="flex-1 gap-1">
                <Text
                  testID="alert-banner-title"
                  class={
                    props.alert()?.tone === "warning"
                      ? "text-[13px] font-semibold text-amber-800 dark:text-amber-200"
                      : "text-[13px] font-semibold text-destructive"
                  }
                >
                  {props.alert()?.title}
                </Text>
                {props.alert()?.detail && (
                  <Text
                    testID="alert-banner-detail"
                    class="text-[12px] text-foreground"
                  >
                    {props.alert()?.detail}
                  </Text>
                )}
              </View>
              <Button
                testID="dismiss-alert-btn"
                onPress={props.onDismissAlert}
                class="px-2 py-1 rounded-[4px] bg-secondary/80 hover:bg-secondary"
              >
                <Text class="text-[12px] font-medium text-secondary-foreground">
                  关闭
                </Text>
              </Button>
            </View>
          )}
        </View>
      )}
    </View>
  );
}
