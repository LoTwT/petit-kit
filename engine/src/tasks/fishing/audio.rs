//! Pure-Rust hook-knock audio detector and optional Windows WASAPI loopback gate (`P2`).
//!
//! Aligned with MaaPetit's `fishing_audio.py`:
//! - Before biting, a fish bumps the hook and plays a short 2.5–6.0 kHz double-bounce knock.
//! - When a cast lands outside bite range, the fish never knocks; with `knock_sound_gate = true`
//!   and audible game audio, pond fishing can retract after `8.0 s` of post-splash silence
//!   instead of waiting for the full `20 s` bite timeout.
//! - Reeling and bite strike remain strictly vision-driven (`wait_for_bite_with_hint`).
//! - Everything is best-effort and fail-open to pure vision: unsupported OS (macOS/Linux),
//!   missing audio endpoint, muted audio, replay/mock mode, or capture errors simply report
//!   `available() == false` without failing startup or blocking `stopSync <= 100 ms`.

use crate::platform::Clock;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::collections::VecDeque;
use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Post-splash silence window (seconds) with zero knocks before declaring cast out of bite range.
pub const DEFAULT_KNOCK_SILENCE_SECS: f64 = 8.0;
/// Cast flight + splash ignore window after LMB release (seconds).
pub const DEFAULT_KNOCK_IGNORE_AFTER_RELEASE_SECS: f64 = 0.9;

const BAND_LOW_HZ: f64 = 2_500.0;
const BAND_HIGH_HZ: f64 = 6_000.0;
const HIGH_FRACTION_MIN: f64 = 0.30;
const Z_MIN: f64 = 8.0;
const BOUNCE_MIN: f64 = 0.40;
const MIN_DURATION_MS: usize = 8;
const REFRACTORY_SECS: f64 = 0.06;
const BASELINE_FRAMES: usize = 200; // 1 s at 5 ms hop
const HOP_SECS: f64 = 0.005;
const WINDOW_SECS: f64 = 0.010;
const LOOKAHEAD_SECS: f64 = 0.08;
const RING_SECS: f64 = 0.30;
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
const SIGNAL_RMS_MIN: f32 = 1e-5;
const SIGNAL_FRESHNESS_SECS: f64 = 3.0;

/// Read-only interface consumed by `wait_for_bite_with_hint_and_audio`.
pub trait KnockGate: Send + Sync {
    /// True only when audio capture is active AND audible game audio has been observed within
    /// the live freshness window relative to `now`.
    fn available(&self, now: Instant) -> bool;

    /// Silence duration threshold (seconds) after post-release splash window.
    fn silence_timeout_secs(&self) -> f64;

    /// Number of accepted hook-knock events recorded for the current cast (after splash window).
    fn knocks(&self) -> usize;

    /// Seconds of silence elapsed since post-release splash window (or since last knock).
    fn silent_secs(&self, now: Instant) -> f64;
}

/// Pure-Rust streaming hook-knock DSP detector (chunk-size invariant via `80 ms` lookahead).
///
/// Uses `rustfft` (already a workspace dependency) — strictly zero C/OpenCV bindings and
/// 100% unit-testable cross-platform (macOS, Linux, Windows).
pub struct KnockDetector {
    sample_rate: u32,
    hop: usize,
    win: usize,
    lookahead: usize,
    window: Vec<f32>,
    fft_win: Arc<dyn Fft<f32>>,
    band_bins: Vec<usize>,
    history: VecDeque<f64>,
    pending: Vec<f32>,
    pending_head: usize,
    pending_start: u64,
    total_samples: u64,
    ring: Vec<f32>,
    ring_pos: usize,
    ring_filled: usize,
    last_event_sample: i64,
    planner: FftPlanner<f32>,
}

impl KnockDetector {
    /// Create a new streaming detector for mono `f32` PCM at `sample_rate` Hz (e.g. `48_000`).
    pub fn new(sample_rate: u32) -> Option<Self> {
        if sample_rate < 16_000 || sample_rate > 192_000 {
            return None;
        }
        let sr = f64::from(sample_rate);
        let hop = (sr * HOP_SECS).round().max(1.0) as usize;
        let win = ((sr * WINDOW_SECS).round() as usize).max(hop * 2);
        let lookahead = (sr * LOOKAHEAD_SECS).round().max(1.0) as usize;
        let ring_len = ((sr * RING_SECS).round() as usize).max(win * 2);

        let mut window = Vec::with_capacity(win);
        let denom = (win.saturating_sub(1)).max(1) as f32;
        for i in 0..win {
            let v = 0.5 * (1.0 - (2.0 * PI * (i as f32) / denom).cos());
            window.push(v);
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft_win = planner.plan_fft_forward(win);

        // Positive-frequency bins `0..=win/2` covering `[BAND_LOW_HZ, BAND_HIGH_HZ)`.
        let nyq_bins = win / 2;
        let mut band_bins = Vec::new();
        for k in 0..=nyq_bins {
            let freq = (k as f64) * sr / (win as f64);
            if (BAND_LOW_HZ..BAND_HIGH_HZ).contains(&freq) {
                band_bins.push(k);
            }
        }
        if band_bins.is_empty() {
            return None;
        }

        Some(Self {
            sample_rate,
            hop,
            win,
            lookahead,
            window,
            fft_win,
            band_bins,
            history: VecDeque::with_capacity(BASELINE_FRAMES + 1),
            pending: Vec::new(),
            pending_head: 0,
            pending_start: 0,
            total_samples: 0,
            ring: vec![0.0_f32; ring_len],
            ring_pos: 0,
            ring_filled: 0,
            last_event_sample: -1_000_000_000,
            planner,
        })
    }

    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub const fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Feed a slice of mono `f32` PCM samples and return absolute sample indices of newly
    /// accepted hook-knock events. Non-finite or extreme samples are sanitized (`clamp ±16.0`)
    /// so adversarial/corrupt audio packets can never poison the rolling MAD baseline.
    pub fn feed(&mut self, samples: &[f32]) -> Vec<u64> {
        if samples.is_empty() {
            return Vec::new();
        }
        // Slice oversized inputs so every evaluated frame still sits inside the 300 ms ring.
        let max_chunk = (self.win * 4).max((self.sample_rate as usize) / 10);
        if samples.len() > max_chunk {
            let mut out = Vec::new();
            for chunk in samples.chunks(max_chunk) {
                out.extend(self.feed(chunk));
            }
            return out;
        }

        let sanitized: Vec<f32> = samples
            .iter()
            .map(|&s| if s.is_finite() { s.clamp(-16.0, 16.0) } else { 0.0 })
            .collect();
        self.push_ring(&sanitized);
        self.total_samples = self.total_samples.saturating_add(sanitized.len() as u64);

        if self.pending_head > 0 && self.pending_head >= self.pending.len() / 2 {
            self.pending.drain(..self.pending_head);
            self.pending_head = 0;
        }
        self.pending.extend_from_slice(&sanitized);

        let mut events = Vec::new();
        while self.pending.len().saturating_sub(self.pending_head) >= self.win {
            let centre = self.pending_start.saturating_add((self.win / 2) as u64);
            if centre.saturating_add(self.lookahead as u64) > self.total_samples {
                break;
            }
            let frame_start = self.pending_head;
            let frame_end = frame_start + self.win;
            let (energy, high_frac) = self.analyze_frame(&self.pending[frame_start..frame_end]);

            self.pending_head += self.hop;
            self.pending_start = self.pending_start.saturating_add(self.hop as u64);

            if energy.is_finite() && high_frac.is_finite() {
                if self.is_knock(energy, high_frac, centre) {
                    events.push(centre);
                }
                self.history.push_back(energy);
                while self.history.len() > BASELINE_FRAMES {
                    self.history.pop_front();
                }
            }
        }
        events
    }

    fn push_ring(&mut self, chunk: &[f32]) {
        let cap = self.ring.len();
        let take = if chunk.len() > cap {
            &chunk[chunk.len() - cap..]
        } else {
            chunk
        };
        let n = take.len();
        if n == cap {
            self.ring.copy_from_slice(take);
            self.ring_pos = 0;
            self.ring_filled = cap;
            return;
        }
        let first = n.min(cap - self.ring_pos);
        self.ring[self.ring_pos..self.ring_pos + first].copy_from_slice(&take[..first]);
        let rest = n - first;
        if rest > 0 {
            self.ring[..rest].copy_from_slice(&take[first..]);
        }
        self.ring_pos = (self.ring_pos + n) % cap;
        self.ring_filled = cap.min(self.ring_filled + n);
    }

    fn ring_snapshot(&self) -> Vec<f32> {
        let cap = self.ring.len();
        if self.ring_filled < cap {
            self.ring[..self.ring_filled].to_vec()
        } else {
            let mut out = Vec::with_capacity(cap);
            out.extend_from_slice(&self.ring[self.ring_pos..]);
            out.extend_from_slice(&self.ring[..self.ring_pos]);
            out
        }
    }

    fn analyze_frame(&self, frame: &[f32]) -> (f64, f64) {
        let mut buf: Vec<Complex<f32>> = frame
            .iter()
            .zip(self.window.iter())
            .map(|(&s, &w)| Complex::new(s * w, 0.0))
            .collect();
        self.fft_win.process(&mut buf);

        let nyq_bins = self.win / 2;
        let mut total_power = 0.0_f64;
        for c in &buf[..=nyq_bins] {
            let re = f64::from(c.re);
            let im = f64::from(c.im);
            total_power += re * re + im * im;
        }
        let mut band_power = 0.0_f64;
        for &k in &self.band_bins {
            let c = buf[k];
            let re = f64::from(c.re);
            let im = f64::from(c.im);
            band_power += re * re + im * im;
        }
        let frac = band_power / (total_power + 1e-30);
        (band_power.sqrt(), frac)
    }

    fn is_knock(&mut self, energy: f64, high_frac: f64, centre: u64) -> bool {
        if self.history.len() < 12 || high_frac < HIGH_FRACTION_MIN {
            return false;
        }
        let mut sorted: Vec<f64> = self.history.iter().copied().collect();
        let median = median_in_place(&mut sorted);
        for v in &mut sorted {
            *v = (*v - median).abs();
        }
        let mad = median_in_place(&mut sorted) + 1e-12;
        let z = (energy - median) / (1.4826 * mad);
        if !z.is_finite() || z < Z_MIN {
            return false;
        }
        let centre_i = centre as i64;
        if ((centre_i - self.last_event_sample) as f64) / f64::from(self.sample_rate)
            < REFRACTORY_SECS
        {
            return false;
        }
        if !self.shape_ok(centre) {
            return false;
        }
        self.last_event_sample = centre_i;
        true
    }

    fn shape_ok(&mut self, centre: u64) -> bool {
        let ring = self.ring_snapshot();
        if ring.len() < self.win {
            return false;
        }
        let tail_start = self.total_samples.saturating_sub(ring.len() as u64);
        if centre < tail_start {
            return false;
        }
        let rel = (centre - tail_start) as usize;
        let sr = f64::from(self.sample_rate);
        let pre = (sr * 0.03) as usize;
        let post = (sr * 0.08) as usize;
        let lo = rel.saturating_sub(pre);
        let hi = (rel + post).min(ring.len());
        let seg_len = hi.saturating_sub(lo);
        if seg_len < (sr * 0.02) as usize {
            return false;
        }

        // Band-pass filter `[2500, 6000) Hz` via FFT -> mask -> IFFT.
        let mut buf: Vec<Complex<f32>> = ring[lo..hi]
            .iter()
            .map(|&s| Complex::new(s, 0.0))
            .collect();
        let fwd = self.planner.plan_fft_forward(seg_len);
        let inv = self.planner.plan_fft_inverse(seg_len);
        fwd.process(&mut buf);
        for (k, c) in buf.iter_mut().enumerate() {
            let eff_k = if k <= seg_len / 2 { k } else { seg_len - k };
            let freq = (eff_k as f64) * sr / (seg_len as f64);
            if !(BAND_LOW_HZ..BAND_HIGH_HZ).contains(&freq) {
                *c = Complex::new(0.0, 0.0);
            }
        }
        inv.process(&mut buf);
        let inv_scale = 1.0 / (seg_len as f64);

        let ms_hop = (sr * 0.001).round().max(1.0) as usize;
        let env_count = seg_len / ms_hop;
        if env_count < MIN_DURATION_MS {
            return false;
        }
        let mut env = Vec::with_capacity(env_count);
        for idx in 0..env_count {
            let start = idx * ms_hop;
            let mut sum_sq = 0.0_f64;
            for c in &buf[start..start + ms_hop] {
                let s = f64::from(c.re) * inv_scale;
                sum_sq += s * s;
            }
            env.push((sum_sq / (ms_hop as f64)).sqrt());
        }

        let (peak_idx, peak) = env
            .iter()
            .enumerate()
            .fold((0usize, 0.0_f64), |best, (i, &v)| {
                if v > best.1 {
                    (i, v)
                } else {
                    best
                }
            });
        if peak <= 0.0 {
            return false;
        }
        let dur_ms = env[peak_idx..]
            .iter()
            .filter(|&&v| v > 0.2 * peak)
            .count();
        if dur_ms < MIN_DURATION_MS {
            return false;
        }
        let second_lo = peak_idx + 3;
        let second_hi = env.len().min(peak_idx + 26);
        if second_hi <= second_lo {
            return false;
        }
        let second_peak = env[second_lo..second_hi]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        second_peak / peak >= BOUNCE_MIN
    }
}

fn median_in_place(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

/// Shared runtime state updated by the background WASAPI loopback reader (or synthetic test feeder).
#[derive(Debug)]
struct SharedAudioState {
    capture_active: bool,
    last_signal_at: Option<Instant>,
    cast_started_at: Option<Instant>,
    cast_knocks: Vec<Instant>,
    source_label: &'static str,
}

/// Per-session hook-knock audio gate with automatic graceful fallback to pure vision.
///
/// Dropping [`KnockAudioMonitor`] signals the background capture thread via an atomic flag and
/// returns immediately without blocking `stopSync`'s `100 ms` emergency stop deadline.
pub struct KnockAudioMonitor {
    state: Arc<Mutex<SharedAudioState>>,
    stop_flag: Arc<AtomicBool>,
    silence_timeout_secs: f64,
    ignore_after_release_secs: f64,
}

impl KnockAudioMonitor {
    /// Start a best-effort background capture monitor for `target_hwnd` (Windows WASAPI process
    /// loopback -> default render loopback fallback), stamping audio events on `clock` so the
    /// monitor always shares the exact clock domain with `TaskContext`.
    ///
    /// On non-Windows, when `target_hwnd` is not a real live Win32 window (e.g. replay/mock
    /// runs), or when audio capture cannot initialize, returns an inactive monitor whose
    /// `available()` is always `false`.
    pub fn start_best_effort(
        target_hwnd: Option<isize>,
        clock: Arc<dyn Clock>,
        silence_timeout_secs: f64,
    ) -> Self {
        let state = Arc::new(Mutex::new(SharedAudioState {
            capture_active: false,
            last_signal_at: None,
            cast_started_at: None,
            cast_knocks: Vec::new(),
            source_label: "none",
        }));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ignore_after_release_secs = DEFAULT_KNOCK_IGNORE_AFTER_RELEASE_SECS;
        let monitor = Self {
            state: Arc::clone(&state),
            stop_flag: Arc::clone(&stop_flag),
            silence_timeout_secs: silence_timeout_secs.clamp(3.0, 20.0),
            ignore_after_release_secs,
        };

        #[cfg(target_os = "windows")]
        {
            win_wasapi::spawn_loopback_thread(
                target_hwnd,
                clock,
                state,
                stop_flag,
                ignore_after_release_secs,
            );
        }
        #[cfg(not(target_os = "windows"))]
        {
            let _ = (target_hwnd, clock);
            tracing::debug!("knock_sound_gate requested on non-Windows host; using pure-vision wait");
        }

        monitor
    }

    /// Construct a deterministic in-memory monitor for cross-platform unit tests (zero OS audio).
    pub fn for_testing(silence_timeout_secs: f64, ignore_after_release_secs: f64) -> Self {
        Self {
            state: Arc::new(Mutex::new(SharedAudioState {
                capture_active: true,
                last_signal_at: None,
                cast_started_at: None,
                cast_knocks: Vec::new(),
                source_label: "mock",
            })),
            stop_flag: Arc::new(AtomicBool::new(false)),
            silence_timeout_secs,
            ignore_after_release_secs,
        }
    }

    /// Mark the moment a cast left-mouse button is released so subsequent knocks are counted.
    pub fn begin_cast(&self, now: Instant) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.cast_started_at = Some(now);
        st.cast_knocks.clear();
    }

    /// Record audible audio activity (RMS >= `SIGNAL_RMS_MIN`) at timestamp `now`.
    pub fn note_signal(&self, now: Instant) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_signal_at = Some(now);
    }

    /// Record a detected hook-knock event at timestamp `now`.
    pub fn note_knock(&self, now: Instant) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_signal_at = Some(now);
        if let Some(started) = st.cast_started_at {
            let ignore = Duration::from_secs_f64(self.ignore_after_release_secs);
            if now >= started + ignore {
                st.cast_knocks.push(now);
            }
        }
    }

    /// Non-blocking shutdown signal (safe inside `stopSync` / `Drop`).
    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::Release);
    }

    pub fn source_label(&self) -> &'static str {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .source_label
    }
}

impl KnockGate for KnockAudioMonitor {
    fn available(&self, now: Instant) -> bool {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !st.capture_active {
            return false;
        }
        let Some(last_sig) = st.last_signal_at else {
            return false;
        };
        // Require live audible game audio (`RMS >= 1e-5`) within `SIGNAL_FRESHNESS_SECS` (3.0 s)
        // of `now` so muting the game or unplugging headphones before or mid-cast immediately
        // falls back to pure-vision waiting instead of false-retracting a live cast.
        now.saturating_duration_since(last_sig).as_secs_f64() <= SIGNAL_FRESHNESS_SECS
    }

    fn silence_timeout_secs(&self) -> f64 {
        self.silence_timeout_secs
    }

    fn knocks(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .cast_knocks
            .len()
    }

    fn silent_secs(&self, now: Instant) -> f64 {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(started) = st.cast_started_at else {
            return 0.0;
        };
        let gate_start = started + Duration::from_secs_f64(self.ignore_after_release_secs);
        let anchor = st
            .cast_knocks
            .last()
            .copied()
            .map(|t| t.max(gate_start))
            .unwrap_or(gate_start);
        now.saturating_duration_since(anchor).as_secs_f64()
    }
}

impl Drop for KnockAudioMonitor {
    fn drop(&mut self) {
        self.request_stop();
    }
}

/// Check whether `(is_float, bits_per_sample)` is supported by [`mix_pcm_to_mono_f32`].
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) const fn is_supported_pcm_format(is_float: bool, bits_per_sample: u16) -> bool {
    (is_float && bits_per_sample == 32)
        || (!is_float && matches!(bits_per_sample, 16 | 24 | 32))
}

/// Convert interleaved PCM buffer (`f32` 32-bit, or signed integer `16`/`24`/`32`-bit) into
/// sanitized mono `f32` samples and compute RMS.
#[cfg_attr(not(target_os = "windows"), allow(dead_code))]
pub(crate) fn mix_pcm_to_mono_f32(
    raw: &[u8],
    channels: usize,
    bits_per_sample: u16,
    is_float: bool,
    out: &mut Vec<f32>,
) -> f32 {
    out.clear();
    if channels == 0 || raw.is_empty() || !is_supported_pcm_format(is_float, bits_per_sample) {
        return 0.0;
    }
    let bytes_per_sample = usize::from(bits_per_sample / 8);
    let frame_bytes = bytes_per_sample.saturating_mul(channels);
    if frame_bytes == 0 {
        return 0.0;
    }
    let frames = raw.len() / frame_bytes;
    out.reserve(frames);
    let inv_ch = 1.0 / (channels as f32);
    let mut sum_sq = 0.0_f64;

    for f in 0..frames {
        let base = f * frame_bytes;
        let mut acc = 0.0_f32;
        if is_float && bits_per_sample == 32 {
            for c in 0..channels {
                let off = base + c * 4;
                let s = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if s.is_finite() {
                    acc += s.clamp(-16.0, 16.0);
                }
            }
        } else if !is_float && bits_per_sample == 16 {
            for c in 0..channels {
                let off = base + c * 2;
                let s = i16::from_le_bytes([raw[off], raw[off + 1]]) as f32 / 32_768.0;
                acc += s;
            }
        } else if !is_float && bits_per_sample == 24 {
            for c in 0..channels {
                let off = base + c * 3;
                // Sign-extend 24-bit little-endian integer into i32 via top byte.
                let raw_i32 =
                    i32::from_le_bytes([0, raw[off], raw[off + 1], raw[off + 2]]) >> 8;
                let s = (raw_i32 as f32) / 8_388_608.0;
                acc += s;
            }
        } else if !is_float && bits_per_sample == 32 {
            for c in 0..channels {
                let off = base + c * 4;
                let raw_i32 =
                    i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                let s = (raw_i32 as f64 / 2_147_483_648.0) as f32;
                acc += s;
            }
        }
        let mono = (acc * inv_ch).clamp(-16.0, 16.0);
        out.push(mono);
        sum_sq += f64::from(mono) * f64::from(mono);
    }
    if frames == 0 {
        0.0
    } else {
        (sum_sq / (frames as f64)).sqrt() as f32
    }
}

#[cfg(target_os = "windows")]
mod win_wasapi {
    use super::*;
    use std::ffi::c_void;
    use std::mem::ManuallyDrop;
    use std::ptr;
    use windows::core::{implement, Interface, PCWSTR};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HWND};
    use windows::Win32::Media::Audio::{
        ActivateAudioInterfaceAsync, eConsole, eRender, IActivateAudioInterfaceAsyncOperation,
        IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
        IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator,
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
        AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
        AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
        PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE, VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
    };
    use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, IAgileObject,
        IAgileObject_Impl, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};
    use windows::Win32::System::Variant::VT_BLOB;
    use windows::Win32::UI::WindowsAndMessaging::{GetWindowThreadProcessId, IsWindow};

    const WAVE_FORMAT_PCM: u16 = 1;
    const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
    const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
    const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: windows::core::GUID =
        windows::core::GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);
    const KSDATAFORMAT_SUBTYPE_PCM: windows::core::GUID =
        windows::core::GUID::from_u128(0x00000001_0000_0010_8000_00aa00389b71);

    struct CoUninitGuard(bool);
    impl Drop for CoUninitGuard {
        fn drop(&mut self) {
            if self.0 {
                unsafe { CoUninitialize() };
            }
        }
    }

    /// Ref-counted Win32 Event handle wrapper so `CloseHandle` only runs after BOTH the caller
    /// and any late COM `ActivateCompleted` callback have dropped their references.
    struct OwnedEvent(isize);
    impl OwnedEvent {
        fn raw(&self) -> HANDLE {
            HANDLE(self.0 as *mut c_void)
        }
    }
    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe {
                    let _ = CloseHandle(self.raw());
                }
            }
        }
    }

    #[implement(IActivateAudioInterfaceCompletionHandler, IAgileObject)]
    struct ActivationHandler {
        event: Arc<OwnedEvent>,
    }

    impl IAgileObject_Impl for ActivationHandler_Impl {}

    impl IActivateAudioInterfaceCompletionHandler_Impl for ActivationHandler_Impl {
        fn ActivateCompleted(
            &self,
            _activateoperation: windows::core::Ref<'_, IActivateAudioInterfaceAsyncOperation>,
        ) -> windows::core::Result<()> {
            unsafe {
                let _ = SetEvent(self.event.raw());
            }
            Ok(())
        }
    }

    pub(super) fn spawn_loopback_thread(
        target_hwnd: Option<isize>,
        clock: Arc<dyn Clock>,
        state: Arc<Mutex<SharedAudioState>>,
        stop_flag: Arc<AtomicBool>,
        ignore_after_release_secs: f64,
    ) {
        // Guard offline replay / MockInputController tests on Windows: only spawn real OS WASAPI
        // loopback when `target_hwnd` refers to a genuine live Win32 window.
        let Some(raw_hwnd) = target_hwnd else {
            return;
        };
        if raw_hwnd == 0
            || !unsafe { IsWindow(Some(HWND(raw_hwnd as *mut c_void))) }.as_bool()
        {
            tracing::debug!(
                hwnd = raw_hwnd,
                "knock_sound_gate target_hwnd is not a live Win32 window; skipping OS WASAPI capture"
            );
            return;
        }

        let _ = std::thread::Builder::new()
            .name("petit-knock-audio".to_string())
            .spawn(move || {
                if let Err(err) = run_wasapi_loop(
                    Some(raw_hwnd),
                    &clock,
                    &state,
                    &stop_flag,
                    ignore_after_release_secs,
                ) {
                    tracing::info!(
                        error = %err,
                        "knock_sound_gate WASAPI loopback unavailable; falling back to pure vision"
                    );
                }
                let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                st.capture_active = false;
            });
    }

    fn resolve_target_pid(target_hwnd: Option<isize>) -> Option<u32> {
        let raw = target_hwnd?;
        if raw == 0 {
            return None;
        }
        let mut pid: u32 = 0;
        unsafe {
            let _ = GetWindowThreadProcessId(HWND(raw as *mut c_void), Some(&mut pid));
        }
        (pid > 0).then_some(pid)
    }

    unsafe fn try_activate_process_loopback(
        pid: u32,
        stop_flag: &AtomicBool,
    ) -> Result<IAudioClient, String> {
        let raw_event = unsafe { CreateEventW(None, true, false, PCWSTR::null()) }
            .map_err(|e| format!("CreateEventW failed: {e}"))?;
        let event = Arc::new(OwnedEvent(raw_event.0 as isize));

        let mut params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                },
            },
        };
        // `ManuallyDrop` prevents `PROPVARIANT::drop` from calling `CoTaskMemFree` on our
        // stack-allocated `params` blob (which `ActivateAudioInterfaceAsync` copies synchronously).
        let mut prop = ManuallyDrop::new(PROPVARIANT::default());
        unsafe {
            let inner = &mut prop.Anonymous.Anonymous;
            inner.vt = VT_BLOB;
            inner.Anonymous.blob.cbSize =
                std::mem::size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32;
            inner.Anonymous.blob.pBlobData = (&mut params as *mut AUDIOCLIENT_ACTIVATION_PARAMS)
                .cast::<u8>();
        }

        let handler: IActivateAudioInterfaceCompletionHandler = ActivationHandler {
            event: Arc::clone(&event),
        }
        .into();

        let op = unsafe {
            ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                &IAudioClient::IID,
                Some(&*prop),
                &handler,
            )
        }
        .map_err(|e| format!("ActivateAudioInterfaceAsync failed: {e}"))?;

        // Wait up to 300 ms in 20 ms slices so stop_flag interrupts promptly.
        let mut signalled = false;
        for _ in 0..15 {
            if stop_flag.load(Ordering::Acquire) {
                return Err("stopped during WASAPI activation".into());
            }
            let wait = unsafe { WaitForSingleObject(event.raw(), 20) };
            if wait.0 == 0 {
                signalled = true;
                break;
            }
        }
        if !signalled {
            return Err("process loopback activation timed out".into());
        }

        let mut hr = windows::core::HRESULT(0);
        let mut iface = None;
        unsafe { op.GetActivateResult(&mut hr, &mut iface) }
            .map_err(|e| format!("GetActivateResult failed: {e}"))?;
        hr.ok()
            .map_err(|e| format!("process loopback activation HRESULT failed: {e}"))?;
        let unk = iface.ok_or_else(|| "process loopback returned null interface".to_string())?;
        unk.cast::<IAudioClient>()
            .map_err(|e| format!("cast IAudioClient failed: {e}"))
    }

    unsafe fn open_default_render_loopback() -> Result<IAudioClient, String> {
        let enumerator: IMMDeviceEnumerator =
            unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL) }
                .map_err(|e| format!("CoCreateInstance(MMDeviceEnumerator) failed: {e}"))?;
        let device = unsafe { enumerator.GetDefaultAudioEndpoint(eRender, eConsole) }
            .map_err(|e| format!("GetDefaultAudioEndpoint failed: {e}"))?;
        unsafe { device.Activate::<IAudioClient>(CLSCTX_ALL, None) }
            .map_err(|e| format!("IMMDevice::Activate(IAudioClient) failed: {e}"))
    }

    fn run_wasapi_loop(
        target_hwnd: Option<isize>,
        clock: &Arc<dyn Clock>,
        state: &Arc<Mutex<SharedAudioState>>,
        stop_flag: &Arc<AtomicBool>,
        ignore_after_release_secs: f64,
    ) -> Result<(), String> {
        let co_ok = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
        let _co_guard = CoUninitGuard(co_ok);

        let pid = resolve_target_pid(target_hwnd);
        let (client, source_label, is_process_loopback) = if let Some(pid) = pid {
            match unsafe { try_activate_process_loopback(pid, stop_flag) } {
                Ok(c) => (c, "wasapi_process_loopback", true),
                Err(err) => {
                    if stop_flag.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    tracing::debug!(
                        pid,
                        error = %err,
                        "WASAPI process loopback unavailable; falling back to default render loopback"
                    );
                    (
                        unsafe { open_default_render_loopback() }?,
                        "wasapi_default_loopback",
                        false,
                    )
                }
            }
        } else {
            if stop_flag.load(Ordering::Acquire) {
                return Ok(());
            }
            (
                unsafe { open_default_render_loopback() }?,
                "wasapi_default_loopback",
                false,
            )
        };

        // Process loopback uses caller-supplied format (`48 kHz` stereo float32); default render
        // loopback uses the endpoint's `GetMixFormat`.
        let (sample_rate, channels, bits_per_sample, is_float, mix_ptr_to_free) =
            if is_process_loopback {
                let wfx = WAVEFORMATEX {
                    wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
                    nChannels: 2,
                    nSamplesPerSec: 48_000,
                    nAvgBytesPerSec: 48_000 * 8,
                    nBlockAlign: 8,
                    wBitsPerSample: 32,
                    cbSize: 0,
                };
                unsafe {
                    client.Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_LOOPBACK,
                        200_000, // 20 ms buffer (100 ns units)
                        0,
                        &wfx,
                        None,
                    )
                }
                .map_err(|e| format!("IAudioClient::Initialize(process_loopback) failed: {e}"))?;
                (48_000u32, 2usize, 32u16, true, ptr::null_mut::<WAVEFORMATEX>())
            } else {
                let fmt_ptr = unsafe { client.GetMixFormat() }
                    .map_err(|e| format!("IAudioClient::GetMixFormat failed: {e}"))?;
                if fmt_ptr.is_null() {
                    return Err("GetMixFormat returned null".into());
                }
                let fmt = unsafe { &*fmt_ptr };
                let sr = fmt.nSamplesPerSec;
                let ch = usize::from(fmt.nChannels);
                let bps = fmt.wBitsPerSample;
                let fmt_tag = fmt.wFormatTag;
                let cb_size = usize::from(fmt.cbSize);
                let is_flt = if fmt_tag == WAVE_FORMAT_IEEE_FLOAT {
                    true
                } else if fmt_tag == WAVE_FORMAT_PCM {
                    false
                } else if fmt_tag == WAVE_FORMAT_EXTENSIBLE {
                    let min_ext_cb = std::mem::size_of::<WAVEFORMATEXTENSIBLE>()
                        .saturating_sub(std::mem::size_of::<WAVEFORMATEX>());
                    if cb_size < min_ext_cb {
                        unsafe { CoTaskMemFree(Some(fmt_ptr.cast())) };
                        return Err(format!(
                            "WAVEFORMATEXTENSIBLE cbSize ({cb_size}) < {min_ext_cb}"
                        ));
                    }
                    let ext = unsafe { &*(fmt_ptr as *const WAVEFORMATEXTENSIBLE) };
                    let sub = ext.SubFormat;
                    if sub == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                        true
                    } else if sub == KSDATAFORMAT_SUBTYPE_PCM {
                        false
                    } else {
                        unsafe { CoTaskMemFree(Some(fmt_ptr.cast())) };
                        return Err("unsupported WAVEFORMATEXTENSIBLE SubFormat".into());
                    }
                } else {
                    unsafe { CoTaskMemFree(Some(fmt_ptr.cast())) };
                    return Err(format!("unsupported WAVEFORMATEX tag {fmt_tag}"));
                };
                if ch == 0 || !is_supported_pcm_format(is_flt, bps) {
                    unsafe { CoTaskMemFree(Some(fmt_ptr.cast())) };
                    return Err(format!(
                        "unsupported WASAPI mix format (channels={ch}, is_float={is_flt}, bps={bps})"
                    ));
                }
                let init_res = unsafe {
                    client.Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_LOOPBACK,
                        200_000,
                        0,
                        fmt_ptr,
                        None,
                    )
                };
                if let Err(e) = init_res {
                    unsafe { CoTaskMemFree(Some(fmt_ptr.cast())) };
                    return Err(format!("IAudioClient::Initialize(loopback) failed: {e}"));
                }
                (sr, ch, bps, is_flt, fmt_ptr)
            };

        if !mix_ptr_to_free.is_null() {
            unsafe { CoTaskMemFree(Some(mix_ptr_to_free.cast())) };
        }

        let Some(mut detector) = KnockDetector::new(sample_rate) else {
            return Err(format!("unsupported WASAPI sample rate {sample_rate}"));
        };
        let capture: IAudioCaptureClient = unsafe { client.GetService() }
            .map_err(|e| format!("IAudioClient::GetService(IAudioCaptureClient) failed: {e}"))?;
        unsafe { client.Start() }.map_err(|e| format!("IAudioClient::Start failed: {e}"))?;

        {
            let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
            st.capture_active = true;
            st.source_label = source_label;
        }
        tracing::info!(
            source = source_label,
            sample_rate,
            channels,
            bits_per_sample,
            is_float,
            "knock_sound_gate WASAPI capture started"
        );

        let mut mono_buf: Vec<f32> = Vec::with_capacity(4096);
        let bytes_per_frame = usize::from(bits_per_sample / 8) * channels;
        let ignore_dur = Duration::from_secs_f64(ignore_after_release_secs);
        while !stop_flag.load(Ordering::Acquire) {
            let mut packet_len = match unsafe { capture.GetNextPacketSize() } {
                Ok(n) => n,
                Err(_) => break,
            };
            if packet_len == 0 {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            while packet_len > 0 && !stop_flag.load(Ordering::Acquire) {
                let mut data_ptr = ptr::null_mut::<u8>();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if unsafe {
                    capture.GetBuffer(
                        &mut data_ptr,
                        &mut num_frames,
                        &mut flags,
                        None,
                        None,
                    )
                }
                .is_err()
                {
                    break;
                }
                let now = clock.now();
                let n_frames = num_frames as usize;
                let silent = (flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)) != 0;
                if n_frames > 0 {
                    let rms = if silent || data_ptr.is_null() {
                        mono_buf.clear();
                        mono_buf.resize(n_frames, 0.0);
                        0.0
                    } else {
                        let byte_len = n_frames.saturating_mul(bytes_per_frame);
                        let slice = unsafe { std::slice::from_raw_parts(data_ptr, byte_len) };
                        mix_pcm_to_mono_f32(slice, channels, bits_per_sample, is_float, &mut mono_buf)
                    };
                    let events = detector.feed(&mono_buf);
                    if rms >= SIGNAL_RMS_MIN || !events.is_empty() {
                        let total_after = detector.total_samples();
                        let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
                        st.last_signal_at = Some(now);
                        if !events.is_empty() {
                            if let Some(started) = st.cast_started_at {
                                for ev_sample in events {
                                    // Back-project exact knock center time across the 80 ms DSP
                                    // lookahead window so landing splashes in [0.82, 0.90) s are
                                    // never pushed past the 0.90 s ignore window.
                                    let lag_samples = total_after.saturating_sub(ev_sample);
                                    let lag = Duration::from_secs_f64(
                                        (lag_samples as f64) / f64::from(sample_rate),
                                    );
                                    let ev_time = now.checked_sub(lag).unwrap_or(now);
                                    if ev_time >= started + ignore_dur {
                                        st.cast_knocks.push(ev_time);
                                    }
                                }
                            }
                        }
                    }
                }
                let _ = unsafe { capture.ReleaseBuffer(num_frames) };
                packet_len = match unsafe { capture.GetNextPacketSize() } {
                    Ok(n) => n,
                    Err(_) => 0,
                };
            }
        }

        let _ = unsafe { client.Stop() };
        Ok(())
    }
}
