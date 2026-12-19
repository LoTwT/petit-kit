//! End-to-end integration tests for `petit-cli`.

use petit_engine::platform::{Frame, ReplayFrameEntry, ReplayManifest};
use petit_engine::runtime::save_uid_masked_png;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_temp_dir(tag: &str) -> TempDirGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "petit_cli_e2e_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp replay dir");
    TempDirGuard(dir)
}

fn build_replay_fixture(dir: &PathBuf, count: usize) {
    let mut entries = Vec::with_capacity(count);
    let (w, h) = (1920u32, 1080u32);
    for idx in 1..=count {
        let fill = (idx * 40) as u8;
        let frame = Frame {
            seq: idx as u64,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((idx as i64) * 2_000_000),
            geometry_epoch: 1,
            width: w,
            height: h,
            bgr: vec![fill; (w * h * 3) as usize],
        };
        let file = format!("frame_{idx:06}.png");
        save_uid_masked_png(&dir.join(&file), &frame).expect("save UID-masked replay fixture PNG");
        entries.push(ReplayFrameEntry {
            file,
            seq: frame.seq,
            timestamp_ms: ((idx - 1) as u64) * 200,
            geometry_epoch: 1,
            system_relative_time_100ns: frame.system_relative_time_100ns,
        });
    }
    let manifest = ReplayManifest {
        version: 1,
        frames: entries,
    };
    let json = serde_json::to_string_pretty(&manifest).expect("serialize manifest");
    fs::write(dir.join("manifest.json"), json).expect("write manifest.json");
}

#[test]
fn petit_cli_replay_runs_end_to_end_for_cooking_and_pond() {
    let tmp = make_temp_dir("replay");
    build_replay_fixture(&tmp.0, 3);
    let bin = env!("CARGO_BIN_EXE_petit-cli");

    for task in ["cooking", "pond"] {
        let output = Command::new(bin)
            .args(["replay", "--dir"])
            .arg(&tmp.0)
            .args(["--task", task])
            .output()
            .expect("spawn petit-cli replay");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "petit-cli replay --task {task} failed with {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status.code()
        );
        assert!(
            stdout.contains("replayed_frames: 3"),
            "expected replayed_frames: 3 in stdout:\n{stdout}"
        );
        assert!(
            stdout.contains("\"kind\":\"stopped\"") && stdout.contains("\"kind\":\"completed\""),
            "expected completed EngineStatus JSON in stdout:\n{stdout}"
        );
        assert!(
            stdout.contains("recent_logs (")
                && stdout.contains("replayed frame #3")
                && stdout.contains("engine stopped"),
            "expected structured recent_logs output in stdout:\n{stdout}"
        );
    }
}

#[cfg(not(windows))]
#[test]
fn petit_cli_record_reports_clear_error_on_non_windows() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");
    let output = Command::new(bin)
        .args(["record", "--fps", "5", "--duration", "1"])
        .output()
        .expect("spawn petit-cli record");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Windows 10/11"),
        "expected clear OS error on stderr, got:\n{stderr}"
    );
}

#[test]
fn petit_cli_record_rejects_extreme_fps_without_panicking() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");
    let output = Command::new(bin)
        .args(["record", "--fps", "1e-30", "--duration", "5"])
        .output()
        .expect("spawn petit-cli record --fps 1e-30");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid --fps") && !stderr.contains("panicked"),
        "expected clean CLI validation error without panic, got:\n{stderr}"
    );
}

#[test]
fn petit_cli_replay_rejects_empty_and_non_monotonic_manifests() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");

    // 1. Empty manifest
    let empty_dir = make_temp_dir("empty");
    fs::write(
        empty_dir.0.join("manifest.json"),
        r#"{"version":1,"frames":[]}"#,
    )
    .expect("write empty manifest");
    let out_empty = Command::new(bin)
        .args(["replay", "--dir"])
        .arg(&empty_dir.0)
        .args(["--task", "cooking"])
        .output()
        .expect("spawn petit-cli replay empty");
    assert!(!out_empty.status.success());
    let stderr_empty = String::from_utf8_lossy(&out_empty.stderr);
    assert!(
        stderr_empty.contains("0 frames"),
        "expected empty manifest error, got:\n{stderr_empty}"
    );

    // 2. Duplicate seq [1, 1, 2]
    let dup_dir = make_temp_dir("dup_seq");
    build_replay_fixture(&dup_dir.0, 3);
    let manifest_path = dup_dir.0.join("manifest.json");
    let mut manifest: ReplayManifest =
        serde_json::from_str(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    manifest.frames[1].seq = 1; // [1, 1, 3]
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let out_dup = Command::new(bin)
        .args(["replay", "--dir"])
        .arg(&dup_dir.0)
        .args(["--task", "cooking"])
        .output()
        .expect("spawn petit-cli replay dup seq");
    assert!(!out_dup.status.success());
    let stderr_dup = String::from_utf8_lossy(&out_dup.stderr);
    assert!(
        stderr_dup.contains("non-strictly-increasing"),
        "expected non-monotonic seq error, got:\n{stderr_dup}"
    );
}
