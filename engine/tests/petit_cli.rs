//! End-to-end integration tests for `petit-cli`.

use petit_engine::game::{REF_HEIGHT, REF_WIDTH};
use petit_engine::platform::{Frame, ReplayFrameEntry, ReplayManifest};
use petit_engine::runtime::save_uid_masked_png;
use petit_engine::tasks::cooking::vision::SLOT_PATCH_RADIUS;
use petit_engine::vision::cv::{load_template_bgr_bytes, BgrImage};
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

    for task in ["cooking", "pond", "coastal"] {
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

#[test]
fn petit_cli_replay_cooking_emits_jsonl_annotations_and_loads_zero_onnx() {
    let tmp = make_temp_dir("cooking_jsonl");
    let start_btn = load_template_bgr_bytes(include_bytes!(
        "../../assets/templates/cooking/cook_start_btn.png"
    ))
    .expect("decode embedded cook_start_btn.png");

    // Frame 1: synthetic cooking menu (active start button + 2 safe normal/blue slots)
    let mut img1 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [110, 120, 130]).unwrap();
    for y in 0..start_btn.height() {
        for x in 0..start_btn.width() {
            img1.set_pixel(1052 + x, 647 + y, start_btn.pixel(x, y).unwrap());
        }
    }
    for (cy, swatch) in [(322i32, [198u8, 203, 203]), (415i32, [187, 181, 132])] {
        for dy in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
            for dx in -SLOT_PATCH_RADIUS..=SLOT_PATCH_RADIUS {
                let dist = f64::from(dx).hypot(f64::from(dy));
                let px = (1206 + dx) as u32;
                let py = (cy + dy) as u32;
                if (31.5..=35.5).contains(&dist) {
                    img1.set_pixel(px, py, [225, 240, 245]);
                } else if dist < 31.5 {
                    img1.set_pixel(px, py, swatch);
                }
            }
        }
    }

    // Frame 2: neutral cutscene frame (no button, no slots)
    let img2 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [60, 70, 80]).unwrap();

    let mut entries = Vec::new();
    for (idx, (seq, ts_ms, img)) in [(10u64, 0u64, &img1), (11u64, 250u64, &img2)]
        .into_iter()
        .enumerate()
    {
        let frame = Frame {
            seq,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((seq as i64) * 1_000_000),
            geometry_epoch: 1,
            width: REF_WIDTH,
            height: REF_HEIGHT,
            bgr: img.data().to_vec(),
        };
        let file = format!("frame_{:06}.png", idx + 1);
        save_uid_masked_png(&tmp.0.join(&file), &frame).unwrap();
        entries.push(ReplayFrameEntry {
            file,
            seq,
            timestamp_ms: ts_ms,
            geometry_epoch: 1,
            system_relative_time_100ns: frame.system_relative_time_100ns,
        });
    }
    let manifest = ReplayManifest {
        version: 1,
        frames: entries,
    };
    fs::write(
        tmp.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_petit-cli");
    // Point --ort-dylib / --models-dir / --templates-dir at nonexistent paths to prove:
    // (1) core templates are embedded (no cwd dependency),
    // (2) missing optional cook_bag_full.png does not block startup,
    // (3) zero ONNX runtime/model loading occurs.
    let output = Command::new(bin)
        .args([
            "--templates-dir",
            "/nonexistent/petit/templates",
            "--models-dir",
            "/nonexistent/petit/models",
            "--ort-dylib",
            "/nonexistent/petit/onnxruntime.dll",
            "replay",
            "--dir",
        ])
        .arg(&tmp.0)
        .args(["--task", "cooking"])
        .output()
        .expect("spawn petit-cli replay --task cooking");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "petit-cli replay --task cooking failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stdout.contains("replayed_frames: 2"),
        "expected replayed_frames: 2 in stdout:\n{stdout}"
    );

    let jsonl_lines: Vec<serde_json::Value> = stdout
        .lines()
        .filter(|line| line.starts_with('{'))
        .map(|line| {
            serde_json::from_str::<serde_json::Value>(line)
                .unwrap_or_else(|e| panic!("invalid JSONL line '{line}': {e}"))
        })
        .collect();
    assert_eq!(
        jsonl_lines.len(),
        2,
        "expected exactly 2 JSONL annotation lines in stdout:\n{stdout}"
    );

    for (line, expected_seq, expected_ts) in [
        (&jsonl_lines[0], 10u64, 0u64),
        (&jsonl_lines[1], 11u64, 250u64),
    ] {
        let obj = line.as_object().expect("JSON object");
        for key in [
            "frame_seq",
            "captured_at_ms",
            "cook_button",
            "quantity_plus",
            "quantity_slider_knob",
            "slots",
            "hq_warning",
            "skip",
            "reward",
            "backpack_full",
            "bag_full_template_loaded",
        ] {
            assert!(obj.contains_key(key), "missing required JSONL key '{key}': {line}");
        }
        assert_eq!(obj["frame_seq"].as_u64(), Some(expected_seq));
        assert_eq!(obj["captured_at_ms"].as_u64(), Some(expected_ts));
        assert_eq!(obj["bag_full_template_loaded"].as_bool(), Some(false));
    }

    // Frame 1 must detect active start button + 2 allowed slots; Frame 2 must have no button & blocked slots.
    assert_eq!(jsonl_lines[0]["cook_button"]["kind"].as_str(), Some("start"));
    assert_eq!(jsonl_lines[0]["cook_button"]["enabled"].as_bool(), Some(true));
    assert_eq!(jsonl_lines[0]["slots"]["allowed"].as_bool(), Some(true));
    assert_eq!(jsonl_lines[0]["slots"]["slots"].as_array().map(|a| a.len()), Some(2));
    assert!(jsonl_lines[1]["cook_button"].is_null());
    assert_eq!(jsonl_lines[1]["slots"]["allowed"].as_bool(), Some(false));
    assert_eq!(jsonl_lines[1]["slots"]["blocked_reason"].as_str(), Some("no_slots"));
}

#[test]
fn petit_cli_run_pond_rejects_cooking_only_flags() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");
    for task in ["pond", "coastal"] {
        for extra_args in [
            vec!["run", task, "--max-rounds", "1"],
            vec!["run", task, "--max-quality", "purple"],
            vec!["run", task, "--no-auto-max-batch"],
        ] {
            let output = Command::new(bin)
                .args(&extra_args)
                .output()
                .expect("spawn petit-cli run fishing task");
            assert!(
                !output.status.success(),
                "expected non-zero exit for {:?}",
                extra_args
            );
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("cooking"),
                "expected error mentioning cooking-only flags, got:\n{stderr}"
            );
        }
    }
}

#[test]
fn petit_cli_replay_load_models_rejects_cooking_and_missing_fishing_models() {
    let tmp = make_temp_dir("replay_load_models");
    build_replay_fixture(&tmp.0, 2);
    let bin = env!("CARGO_BIN_EXE_petit-cli");

    // 1. `--task cooking --load-models` MUST be rejected immediately.
    let out_cook = Command::new(bin)
        .args(["replay", "--dir"])
        .arg(&tmp.0)
        .args(["--task", "cooking", "--load-models"])
        .output()
        .expect("spawn petit-cli replay cooking --load-models");
    assert!(
        !out_cook.status.success(),
        "expected non-zero exit for replay --task cooking --load-models"
    );
    let stderr_cook = String::from_utf8_lossy(&out_cook.stderr);
    assert!(
        stderr_cook.contains("cooking") && stderr_cook.contains("ONNX"),
        "expected clear zero-ONNX rejection for cooking --load-models, got:\n{stderr_cook}"
    );

    // 2. `--task pond --load-models` and `--task coastal --load-models` with missing models dir
    //    MUST fail fast with a clear missing-model error.
    for (task, expected_model) in [
        ("pond", "inland_seg.onnx"),
        ("coastal", "coastal_seg.onnx"),
    ] {
        let out_fish = Command::new(bin)
            .args([
                "--models-dir",
                "/nonexistent/petit/models",
                "replay",
                "--dir",
            ])
            .arg(&tmp.0)
            .args(["--task", task, "--load-models"])
            .output()
            .expect("spawn petit-cli replay fishing --load-models");
        assert!(
            !out_fish.status.success(),
            "expected non-zero exit for replay --task {task} --load-models with missing models"
        );
        let stderr_fish = String::from_utf8_lossy(&out_fish.stderr);
        assert!(
            stderr_fish.contains(expected_model),
            "expected error mentioning {expected_model} for {task}, got:\n{stderr_fish}"
        );
    }
}

#[test]
fn petit_cli_replay_pond_and_coastal_emit_jsonl_annotations_offline() {
    use petit_engine::tasks::fishing::vision::{FOOD_SLOT_ROI, TOOL_TAB_ROI};
    use petit_engine::vision::cv::load_template_gray_bytes;

    let tmp = make_temp_dir("fishing_jsonl");
    let tab_tpl = load_template_bgr_bytes(include_bytes!(
        "../../assets/templates/fishing/tool_tab.png"
    ))
    .unwrap();
    let rod_tpl = load_template_gray_bytes(include_bytes!(
        "../../assets/templates/fishing/rod_action_icon.png"
    ))
    .unwrap();
    let bite_tpl = load_template_bgr_bytes(include_bytes!(
        "../../assets/templates/fishing/bite_icon.png"
    ))
    .unwrap();
    let empty_tpl = load_template_bgr_bytes(include_bytes!(
        "../../assets/templates/fishing/food_empty.png"
    ))
    .unwrap();
    let z_key_tpl = load_template_bgr_bytes(include_bytes!(
        "../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();

    // Frame 1: Idle equipped rod + Tab badge + `[Z]` keycap + empty food slot
    let mut img1 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [60, 80, 100]).unwrap();
    for y in 0..tab_tpl.height() {
        for x in 0..tab_tpl.width() {
            img1.set_pixel(
                TOOL_TAB_ROI.x + 20 + x,
                TOOL_TAB_ROI.y + 20 + y,
                tab_tpl.pixel(x, y).unwrap(),
            );
        }
    }
    for y in 0..rod_tpl.height() {
        for x in 0..rod_tpl.width() {
            if rod_tpl.pixel(x, y).unwrap_or(0) > 128 {
                img1.set_pixel(1130 + x, 620 + y, [245, 245, 245]);
            }
        }
    }
    for y in 0..z_key_tpl.height() {
        for x in 0..z_key_tpl.width() {
            img1.set_pixel(1081 + x, 595 + y, z_key_tpl.pixel(x, y).unwrap());
        }
    }
    for y in 0..empty_tpl.height() {
        for x in 0..empty_tpl.width() {
            img1.set_pixel(
                FOOD_SLOT_ROI.x + 8 + x,
                FOOD_SLOT_ROI.y + 8 + y,
                empty_tpl.pixel(x, y).unwrap(),
            );
        }
    }

    // Frame 2: Active cast rod + golden bite icon (Tab hidden)
    let mut img2 = BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 110, 40]).unwrap();
    for y in 0..rod_tpl.height() {
        for x in 0..rod_tpl.width() {
            if rod_tpl.pixel(x, y).unwrap_or(0) > 128 {
                img2.set_pixel(1200 + x, 620 + y, [245, 245, 245]);
            }
        }
    }
    for y in 0..bite_tpl.height() {
        for x in 0..bite_tpl.width() {
            img2.set_pixel(520 + x, 260 + y, bite_tpl.pixel(x, y).unwrap());
        }
    }

    let mut entries = Vec::new();
    for (idx, (seq, ts_ms, img)) in [(20u64, 0u64, &img1), (21u64, 200u64, &img2)]
        .into_iter()
        .enumerate()
    {
        let frame = Frame {
            seq,
            captured_at: Instant::now(),
            captured_at_reliable: true,
            system_relative_time_100ns: Some((seq as i64) * 1_000_000),
            geometry_epoch: 1,
            width: REF_WIDTH,
            height: REF_HEIGHT,
            bgr: img.data().to_vec(),
        };
        let file = format!("frame_{:06}.png", idx + 1);
        save_uid_masked_png(&tmp.0.join(&file), &frame).unwrap();
        entries.push(ReplayFrameEntry {
            file,
            seq,
            timestamp_ms: ts_ms,
            geometry_epoch: 1,
            system_relative_time_100ns: frame.system_relative_time_100ns,
        });
    }
    let manifest = ReplayManifest {
        version: 1,
        frames: entries,
    };
    fs::write(
        tmp.0.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_petit-cli");
    for task in ["pond", "coastal"] {
        let output = Command::new(bin)
            .args([
                "--templates-dir",
                "/nonexistent/petit/templates",
                "--models-dir",
                "/nonexistent/petit/models",
                "--ort-dylib",
                "/nonexistent/petit/onnxruntime.dll",
                "replay",
                "--dir",
            ])
            .arg(&tmp.0)
            .args(["--task", task])
            .output()
            .expect("spawn petit-cli replay fishing");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "petit-cli replay --task {task} failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stdout.contains("replayed_frames: 2"),
            "expected replayed_frames: 2 in stdout:\n{stdout}"
        );

        let jsonl_lines: Vec<serde_json::Value> = stdout
            .lines()
            .filter(|line| line.starts_with('{'))
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line)
                    .unwrap_or_else(|e| panic!("invalid JSONL line '{line}': {e}"))
            })
            .collect();
        assert_eq!(
            jsonl_lines.len(),
            2,
            "expected 2 JSONL annotation lines for {task}, got:\n{stdout}"
        );

        for (line, expected_seq, expected_ts) in [
            (&jsonl_lines[0], 20u64, 0u64),
            (&jsonl_lines[1], 21u64, 200u64),
        ] {
            let obj = line.as_object().expect("JSON object");
            for key in [
                "frame_seq",
                "captured_at_ms",
                "task",
                "tool_visible",
                "rod_equipped",
                "rod_active",
                "sprinting",
                "wheel_rod_slot",
                "wheel_rod_highlighted",
                "bite",
                "reticle_template",
                "red_line",
                "dialogue",
                "overworld_interact_f",
                "zero_hunger",
                "no_stamina_icon",
                "center_toast_pill",
                "food_hud_visible",
                "food_slot_empty",
                "food_ui_blocked",
                "models",
            ] {
                assert!(
                    obj.contains_key(key),
                    "missing required JSONL key '{key}' for {task}: {line}"
                );
            }
            assert_eq!(obj["frame_seq"].as_u64(), Some(expected_seq));
            assert_eq!(obj["captured_at_ms"].as_u64(), Some(expected_ts));
            assert_eq!(obj["task"].as_str(), Some(task));
            assert!(obj["models"].is_null(), "default offline replay must have models=null");
        }

        // Frame 1: idle equipped rod + Tab + `[Z]` keycap + empty food slot
        assert_eq!(jsonl_lines[0]["tool_visible"].as_bool(), Some(true));
        assert_eq!(jsonl_lines[0]["rod_equipped"].as_bool(), Some(true));
        assert_eq!(jsonl_lines[0]["rod_active"].as_bool(), Some(false));
        assert_eq!(jsonl_lines[0]["food_hud_visible"].as_bool(), Some(true));
        assert_eq!(jsonl_lines[0]["food_slot_empty"].as_bool(), Some(true));
        assert_eq!(jsonl_lines[0]["food_ui_blocked"].as_bool(), Some(false));
        assert!(jsonl_lines[0]["bite"].is_null());

        // Frame 2: active rod + bite hit (no `[Z]` keycap -> food_hud_visible=false, food_slot_empty=false)
        assert_eq!(jsonl_lines[1]["tool_visible"].as_bool(), Some(false));
        assert_eq!(jsonl_lines[1]["rod_active"].as_bool(), Some(true));
        assert_eq!(jsonl_lines[1]["food_hud_visible"].as_bool(), Some(false));
        assert_eq!(jsonl_lines[1]["food_slot_empty"].as_bool(), Some(false));
        assert!(jsonl_lines[1]["bite"].is_object());
    }
}

#[test]
fn petit_cli_run_pond_validates_flags_and_fails_closed_on_unbounded_config() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");

    // 1. Unbounded pond run (`--max-catches 0 --max-duration-min 0 --no-catch-timeout-min 0`)
    //    MUST fail closed at prestart validation before OS/window/model side effects.
    let out_unbounded = Command::new(bin)
        .args([
            "--models-dir",
            "/nonexistent/petit/models",
            "run",
            "pond",
            "--max-catches",
            "0",
            "--max-duration-min",
            "0",
            "--no-catch-timeout-min",
            "0",
            "--patrol-mode",
            "water-edge",
            "--route-mode",
            "turnaround",
            "--target-quality",
            "gold-only",
        ])
        .output()
        .expect("spawn petit-cli run pond unbounded");
    assert!(
        !out_unbounded.status.success(),
        "unbounded pond config must fail closed"
    );
    let stderr_unbounded = String::from_utf8_lossy(&out_unbounded.stderr);
    assert!(
        stderr_unbounded.contains("unbounded"),
        "expected unbounded prestart rejection before OS/model errors, got:\n{stderr_unbounded}"
    );

    // 2. Pond-only flags (`--patrol-mode`, `--route-mode`, `--aim-mode`) MUST be rejected on `cooking` and `coastal`.
    for (task, extra) in [
        ("cooking", vec!["--patrol-mode", "auto"]),
        ("cooking", vec!["--max-catches", "5"]),
        ("cooking", vec!["--aim-mode", "direct"]),
        ("coastal", vec!["--patrol-mode", "water-edge"]),
        ("coastal", vec!["--route-mode", "turnaround"]),
        ("coastal", vec!["--aim-mode", "predictive"]),
    ] {
        let mut args = vec!["run", task];
        args.extend(extra.iter().copied());
        let out = Command::new(bin)
            .args(&args)
            .output()
            .expect("spawn petit-cli run flag validation");
        assert!(
            !out.status.success(),
            "expected non-zero exit for {:?}",
            args
        );
    }

    // 3. Valid pond flags (including `--aim-mode predictive|direct`) parse cleanly and must NEVER
    //    leak `fishing_calibration.json` into cwd.
    for aim_mode in ["predictive", "direct"] {
        let tmp = make_temp_dir(&format!("pond_prestart_no_leak_{aim_mode}"));
        let out_valid = Command::new(bin)
            .current_dir(&tmp.0)
            .args([
                "--config",
                "petit-kit.json",
                "--models-dir",
                "/nonexistent/petit/models",
                "run",
                "pond",
                "--max-catches",
                "3",
                "--patrol-mode",
                "auto",
                "--route-mode",
                "loop",
                "--target-quality",
                "all",
                "--aim-mode",
                aim_mode,
            ])
            .output()
            .expect("spawn petit-cli run pond with valid flags");
        // Expected to fail on missing models (Windows) or unsupported OS (macOS), never flag parsing.
        assert!(!out_valid.status.success());
        let stderr_valid = String::from_utf8_lossy(&out_valid.stderr);
        assert!(
            !stderr_valid.contains("invalid run arguments"),
            "valid pond flags (--aim-mode {aim_mode}) must parse cleanly, got:\n{stderr_valid}"
        );
        assert!(
            !tmp.0.join("fishing_calibration.json").exists(),
            "failed prestart must never create fishing_calibration.json"
        );
    }
}

#[test]
fn r3_petit_cli_refuses_config_colliding_with_calibration_and_preserves_file() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");
    let tmp = make_temp_dir("r3_config_collision");
    let original_json = r#"{
  "estop_vk": 121,
  "freeze_threshold_ms": 1500,
  "pond": {
    "max_catches": 7,
    "patrol_mode": "auto",
    "route_mode": "loop"
  }
}"#;

    for filename in ["fishing_calibration.json", "Fishing_Calibration.JSON"] {
        let cfg_path = tmp.0.join(filename);
        fs::write(&cfg_path, original_json).expect("write test config");

        let out = Command::new(bin)
            .args(["--config"])
            .arg(&cfg_path)
            .args(["run", "pond", "--max-catches", "1"])
            .output()
            .expect("spawn petit-cli run pond with conflicting config name");

        assert!(
            !out.status.success(),
            "expected failure when --config is {filename}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("conflicts with fishing calibration path"),
            "expected explicit calibration collision error for {filename}, got:\n{stderr}"
        );
        let after = fs::read_to_string(&cfg_path).expect("re-read original config");
        assert_eq!(
            after, original_json,
            "original config file {filename} must remain byte-for-byte intact"
        );
    }
}

#[test]
fn petit_cli_run_coastal_validates_flags_fails_closed_on_unbounded_and_calibration_collision() {
    let bin = env!("CARGO_BIN_EXE_petit-cli");

    // 1. Unbounded coastal run (`0 / 0 / 0`) MUST fail closed at prestart validation.
    let out_unbounded = Command::new(bin)
        .args([
            "--models-dir",
            "/nonexistent/petit/models",
            "run",
            "coastal",
            "--max-catches",
            "0",
            "--max-duration-min",
            "0",
            "--no-catch-timeout-min",
            "0",
            "--target-quality",
            "gold-only",
        ])
        .output()
        .expect("spawn petit-cli run coastal unbounded");
    assert!(
        !out_unbounded.status.success(),
        "unbounded coastal config must fail closed"
    );
    let stderr_unbounded = String::from_utf8_lossy(&out_unbounded.stderr);
    assert!(
        stderr_unbounded.contains("unbounded"),
        "expected unbounded prestart rejection for coastal, got:\n{stderr_unbounded}"
    );

    // 2. Pond-only and cooking-only flags MUST be rejected fail-closed on `run coastal`.
    for extra in [
        vec!["--patrol-mode", "auto"],
        vec!["--route-mode", "turnaround"],
        vec!["--aim-mode", "predictive"],
        vec!["--max-rounds", "3"],
        vec!["--max-quality", "purple"],
        vec!["--no-auto-max-batch"],
    ] {
        let mut args = vec!["run", "coastal"];
        args.extend(extra.iter().copied());
        let out = Command::new(bin)
            .args(&args)
            .output()
            .expect("spawn petit-cli run coastal cross-task flag check");
        assert!(
            !out.status.success(),
            "expected non-zero exit for {:?}",
            args
        );
    }

    // 3. Valid coastal flags parse cleanly and must NEVER create stray `fishing_calibration.json`.
    let tmp_clean = make_temp_dir("coastal_prestart_no_leak");
    let out_valid = Command::new(bin)
        .current_dir(&tmp_clean.0)
        .args([
            "--config",
            "petit-kit.json",
            "--models-dir",
            "/nonexistent/petit/models",
            "run",
            "coastal",
            "--max-catches",
            "2",
            "--max-duration-min",
            "10",
            "--no-catch-timeout-min",
            "5",
            "--target-quality",
            "normal-only",
        ])
        .output()
        .expect("spawn petit-cli run coastal with valid flags");
    assert!(!out_valid.status.success());
    let stderr_valid = String::from_utf8_lossy(&out_valid.stderr);
    assert!(
        !stderr_valid.contains("invalid run arguments"),
        "valid coastal flags must parse cleanly, got:\n{stderr_valid}"
    );
    assert!(
        !tmp_clean.0.join("fishing_calibration.json").exists(),
        "failed coastal prestart must never create fishing_calibration.json"
    );

    // 4. `--config fishing_calibration.json` collision protection for `run coastal`.
    let tmp_col = make_temp_dir("coastal_config_collision");
    let original_json = r#"{
  "estop_vk": 121,
  "freeze_threshold_ms": 1500,
  "coastal": {
    "max_catches": 4,
    "target_quality": "all"
  }
}"#;
    for filename in ["fishing_calibration.json", "Fishing_Calibration.JSON"] {
        let cfg_path = tmp_col.0.join(filename);
        fs::write(&cfg_path, original_json).expect("write coastal test config");
        let out = Command::new(bin)
            .args(["--config"])
            .arg(&cfg_path)
            .args(["run", "coastal", "--max-catches", "1"])
            .output()
            .expect("spawn petit-cli run coastal with colliding config path");
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("conflicts with fishing calibration path"),
            "expected calibration collision error for coastal {filename}, got:\n{stderr}"
        );
        let after = fs::read_to_string(&cfg_path).expect("re-read coastal config");
        assert_eq!(after, original_json);
    }
}
