import { cleanup, mount, signal, Text, View } from "nsh";

function App() {
  const ticks = signal(0);
  const taps = signal(0);
  const highContrast = signal(false);

  const timer = setInterval(() => {
    ticks.update((n) => n + 1);
  }, 250);
  cleanup(() => clearInterval(timer));

  return (
    <View class="flex-1 bg-background p-6 gap-4">
      <View class="gap-1">
        <Text class="text-2xl font-semibold text-foreground">
          petit-kit · Stage 0 NSH Probe
        </Text>
        <Text class="text-sm text-muted-foreground">
          DesktopTwin Child Session: rendering, DPI scaling &amp; background survival
        </Text>
      </View>

      <View
        class={
          highContrast()
            ? "rounded-(--radius) bg-primary p-4 gap-2"
            : "rounded-(--radius) bg-card border border-border p-4 gap-2"
        }
      >
        <Text
          class={
            highContrast()
              ? "text-base font-medium text-primary-foreground"
              : "text-base font-medium text-card-foreground"
          }
        >
          Heartbeat (250ms): {ticks()}
        </Text>
        <Text
          class={
            highContrast()
              ? "text-sm text-primary-foreground"
              : "text-sm text-muted-foreground"
          }
        >
          Interactive taps: {taps()}
        </Text>
      </View>

      <View class="flex-row gap-3">
        <View
          onPress={() => taps.update((n) => n + 1)}
          role="button"
          class="rounded-(--radius) bg-primary px-4 py-2 active:bg-primary/90"
        >
          <Text class="text-sm font-medium text-primary-foreground">
            Tap Check
          </Text>
        </View>

        <View
          onPress={() => highContrast.update((v) => !v)}
          role="button"
          class="rounded-(--radius) bg-secondary px-4 py-2 active:bg-secondary/90"
        >
          <Text class="text-sm font-medium text-secondary-foreground">
            Toggle Contrast
          </Text>
        </View>

        <View
          onPress={() => {
            ticks.set(0);
            taps.set(0);
          }}
          role="button"
          class="rounded-(--radius) bg-secondary px-4 py-2 active:bg-secondary/90"
        >
          <Text class="text-sm font-medium text-secondary-foreground">
            Reset
          </Text>
        </View>
      </View>

      <View class="rounded-(--radius) bg-muted p-4 gap-1">
        <Text class="text-sm font-semibold text-foreground">
          DesktopTwin Checklist
        </Text>
        <Text class="text-xs text-muted-foreground">
          1. Compare `nsh run app` (Win32) vs `nsh run app --target gpui`
        </Text>
        <Text class="text-xs text-muted-foreground">
          2. Verify text &amp; borders at 100% / 125% / 150% DPI scaling
        </Text>
        <Text class="text-xs text-muted-foreground">
          3. Occlude behind game / minimize / leave Child Session &amp; return — heartbeat must keep ticking with no black screen
        </Text>
      </View>
    </View>
  );
}

mount(App);
