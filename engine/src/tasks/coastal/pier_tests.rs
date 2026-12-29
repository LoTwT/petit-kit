//! Comprehensive deterministic offline tests for Stage 2 PR-8b unified `contour_2d` wooden-pier
//! distance-field bypass (`UnifiedPierBypassPolicy`).
//!
//! Strictly zero `.onnx` files, zero real sleeps (`MockClock`), zero 3-DOF SIFT, and explicit
//! hard-invariant verification:
//! 1. 2-frame anti-flicker enter/exit debounce + 1-frame segmentation dropout hold + fail-safe bounds.
//! 2. `pier_bottom_y` gating & hysteresis (far-top ignored, beside-player held, passed-behind exited).
//! 3. Left & Right `OceanSide` unified `contour_2d` inland bypass A/B comparison against
//!    `NoOpPierBypassPolicy`, shore return after passing, and inland dead-end fallback.
//! 4. Full end-to-end closed loop via `run_coastal_fishing_with_backend` (pier bypass -> suppress
//!    bridge-side fish -> pass pier -> open-ocean catch -> `max_catches`) asserting 0 `LShift`,
//!    0 right-mouse, 0 `MoveAbs`, and `ReadOnly` zero disk writes.
//! 5. Turnaround policy reset, bypass-period safety guardrails (`max_duration_min`, transient
//!    `PreEmitHook` stamina `SafetyStop` with UID-masked diagnostic, mid-walk emergency stop),
//!    and `CoastalFishingConfig` legacy JSON compatibility.

use super::patrol::{
    COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS, COASTAL_MAX_CONSECUTIVE_PIVOTS, COASTAL_PLAN_H,
    COASTAL_PLAN_W,
};
use super::tests::{
    assert_walk_only_no_right_sprint_and_zero_move_abs, draw_bite, draw_catch_dialogue_teardrop,
    draw_no_stamina_toast, draw_red_tension_line, draw_reticle_template, draw_tool_tab,
    draw_white_rod_icon, fill_mask_rect, make_cliff_end_ocean_seg, make_coastal_seg, make_ctx,
    make_ctx_with_clock, make_fish, make_mock_input, make_straight_ocean_seg, make_temp_dir,
    recorded_left_mouse_down_count, textured_coastal_scene, MockCoastalBackend,
    ReactiveFrameSource,
};
use super::*;
use crate::game::{LogicalKey, RefPoint, REF_HEIGHT, REF_WIDTH};
use crate::platform::{
    Clock, FrameSource, InputAction, InputController, MockClock, MockInputController, RecordedInput,
};
use crate::runtime::{RuntimeError, StopReason, StopSignal};
use crate::tasks::fishing::ai::{
    analyze_pier_obstacle, CoastalSegResult, ReticleClass, ReticleClassification,
};
use crate::tasks::fishing::calibration::{CalibrationStore, CalibrationStoreMode};
use crate::tasks::fishing::guard::FishingStopTrigger;
use crate::tasks::fishing::vision::{ROD_ACTION_ACTIVE_ROI, ROD_ACTION_ROI};
use crate::vision::cv::{load_template_bgr_bytes, BgrImage};
use crate::vision::probe_metrics::verify_uid_mask_zeroed;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ===========================================================================
// Helpers for Synthetic Coastal Pier Scenarios (1280x720)
// ===========================================================================

fn make_ocean_with_pier_rect(
    side: OceanSide,
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
) -> CoastalSegResult {
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let mut pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    match side {
        OceanSide::Left => fill_mask_rect(&mut ocean, 0, 0, 540, REF_HEIGHT),
        OceanSide::Right => fill_mask_rect(&mut ocean, 740, 0, REF_WIDTH, REF_HEIGHT),
    }
    fill_mask_rect(&mut pier, x0, y0, x1, y1);
    make_coastal_seg(ocean, pier)
}

fn make_blocking_pier_seg(side: OceanSide) -> CoastalSegResult {
    match side {
        // Pier protrudes inland from left ocean across central walking lane (`x in 460..760, y in 160..340`).
        OceanSide::Left => make_ocean_with_pier_rect(side, 460, 160, 760, 340),
        // Mirror protruding inland from right ocean across central walking lane (`x in 520..820, y in 160..340`).
        OceanSide::Right => make_ocean_with_pier_rect(side, 520, 160, 820, 340),
    }
}

fn make_behind_pier_seg(side: OceanSide) -> CoastalSegResult {
    // Pier has fully passed behind player feet (`y in 480..650`, `pier_top_y >= 460`, `side_front_px == 0`).
    match side {
        OceanSide::Left => make_ocean_with_pier_rect(side, 460, 480, 760, 650),
        OceanSide::Right => make_ocean_with_pier_rect(side, 520, 480, 820, 650),
    }
}

fn point_inside_mask_720(mask: &[u8], xy: (f64, f64)) -> bool {
    let ix = xy.0.round() as isize;
    let iy = xy.1.round() as isize;
    if ix < 0 || iy < 0 || ix >= REF_WIDTH as isize || iy >= REF_HEIGHT as isize {
        return false;
    }
    mask[(iy as usize) * (REF_WIDTH as usize) + (ix as usize)] > 0
}

// ===========================================================================
// 1. 2-Frame Anti-Flicker Debounce (Enter / Dropout Hold / Exit) & Fail-Safe Bounds
// ===========================================================================

#[test]
fn unified_pier_policy_enforces_2_frame_enter_and_exit_debounce_with_dropout_hold() {
    let mut policy = UnifiedPierBypassPolicy::default();
    let pier_seg = make_blocking_pier_seg(OceanSide::Left);
    let clear_seg = make_straight_ocean_seg(OceanSide::Left);

    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let plane_len = (sw * sh) as usize;

    // 1a. Single-frame pier spike MUST NOT activate bypass or modify blocked_small.
    let mut blocked = vec![0u8; plane_len];
    let aug1 = policy.augment_blocked_mask(&pier_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(!aug1.obstacle_active, "single pier frame must not activate bypass");
    assert_eq!(aug1.enter_debounce_frames, 1);
    assert_eq!(aug1.merged_pier_cells, 0);
    assert!(blocked.iter().all(|&v| v == 0), "single spike must leave blocked mask untouched");

    // Clear frame immediately resets enter debounce streak back to 0.
    let mut blocked = vec![0u8; plane_len];
    let aug_reset = policy.augment_blocked_mask(&clear_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(!aug_reset.obstacle_active);
    assert_eq!(aug_reset.enter_debounce_frames, 0);
    assert_eq!(policy.enter_streak(), 0);

    // 1b. Two consecutive blocking pier frames activate bypass and merge dilated pier cells.
    let mut blocked = vec![0u8; plane_len];
    let aug_e1 = policy.augment_blocked_mask(&pier_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(!aug_e1.obstacle_active);
    assert_eq!(aug_e1.enter_debounce_frames, 1);

    let mut blocked = vec![0u8; plane_len];
    let aug_e2 = policy.augment_blocked_mask(&pier_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(aug_e2.obstacle_active, "2nd consecutive pier frame must activate bypass");
    assert!(aug_e2.merged_pier_cells > 0);
    assert!(aug_e2.allow_without_ocean);
    assert!(aug_e2.pier_bottom_y.is_some_and(|y| y >= 330.0));
    assert!(blocked.iter().any(|&v| v > 0), "active bypass must merge pier into blocked_small");
    let merged_active_cells = aug_e2.merged_pier_cells;

    // 1c. Single-frame segmentation dropout while active MUST stay active AND hold cached pier mask.
    let mut blocked_dropout = vec![0u8; plane_len];
    let aug_drop =
        policy.augment_blocked_mask(&clear_seg, OceanSide::Left, &mut blocked_dropout, sw, sh);
    assert!(
        aug_drop.obstacle_active,
        "1-frame dropout must NOT exit bypass prematurely"
    );
    assert_eq!(aug_drop.clear_debounce_frames, 1);
    assert_eq!(
        aug_drop.merged_pier_cells, merged_active_cells,
        "1-frame dropout must hold cached quarter-res pier mask to prevent contour snap-back"
    );
    assert!(blocked_dropout.iter().any(|&v| v > 0));

    // Returning pier frame clears clear_debounce_frames back to 0.
    let mut blocked_recover = vec![0u8; plane_len];
    let aug_rec =
        policy.augment_blocked_mask(&pier_seg, OceanSide::Left, &mut blocked_recover, sw, sh);
    assert!(aug_rec.obstacle_active);
    assert_eq!(aug_rec.clear_debounce_frames, 0);

    // 1d. Two consecutive clear frames cleanly exit bypass without merging stale pier pixels.
    let mut blocked_c1 = vec![0u8; plane_len];
    let aug_c1 = policy.augment_blocked_mask(&clear_seg, OceanSide::Left, &mut blocked_c1, sw, sh);
    assert!(aug_c1.obstacle_active);
    assert_eq!(aug_c1.clear_debounce_frames, 1);

    let mut blocked_c2 = vec![0u8; plane_len];
    let aug_c2 = policy.augment_blocked_mask(&clear_seg, OceanSide::Left, &mut blocked_c2, sw, sh);
    assert!(
        !aug_c2.obstacle_active,
        "2nd consecutive clear frame must exit bypass cleanly"
    );
    assert_eq!(aug_c2.merged_pier_cells, 0);
    assert_eq!(aug_c2.clear_debounce_frames, 0);
    assert!(
        blocked_c2.iter().all(|&v| v == 0),
        "exited bypass must leave blocked_small untouched"
    );
}

#[test]
fn unified_pier_policy_handles_malformed_and_empty_masks_without_panic() {
    let mut policy = UnifiedPierBypassPolicy::default();

    // Zero-dimension segmentation and empty pier_mask.
    let zero_seg = CoastalSegResult {
        width: 0,
        height: 0,
        ocean_mask: Vec::new(),
        pier_mask: Vec::new(),
        ocean_px: 0,
        pier_px: 0,
    };
    let mut blocked = vec![0u8; (COASTAL_PLAN_W * COASTAL_PLAN_H) as usize];
    let aug_z = policy.augment_blocked_mask(
        &zero_seg,
        OceanSide::Left,
        &mut blocked,
        COASTAL_PLAN_W,
        COASTAL_PLAN_H,
    );
    assert!(!aug_z.obstacle_active);
    assert_eq!(aug_z.merged_pier_cells, 0);

    // Mismatched pier_mask length (truncated) and mismatched blocked_small buffer length.
    let truncated_seg = CoastalSegResult {
        width: REF_WIDTH,
        height: REF_HEIGHT,
        ocean_mask: vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize],
        pier_mask: vec![255u8; 100],
        ocean_px: 0,
        pier_px: 100,
    };
    let aug_t = policy.augment_blocked_mask(
        &truncated_seg,
        OceanSide::Right,
        &mut blocked,
        COASTAL_PLAN_W,
        COASTAL_PLAN_H,
    );
    assert!(!aug_t.obstacle_active);

    let mut short_blocked = vec![0u8; 10];
    let aug_sb = policy.augment_blocked_mask(
        &make_blocking_pier_seg(OceanSide::Left),
        OceanSide::Left,
        &mut short_blocked,
        COASTAL_PLAN_W,
        COASTAL_PLAN_H,
    );
    assert!(!aug_sb.obstacle_active);
    assert!(short_blocked.iter().all(|&v| v == 0));
}

// ===========================================================================
// 2. `pier_bottom_y` Gating & Hysteresis (Distant / Beside / Passed Behind)
// ===========================================================================

#[test]
fn unified_pier_policy_gates_distant_and_behind_piers_with_bottom_y_hysteresis() {
    let mut policy = UnifiedPierBypassPolicy::default();
    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let mut blocked = vec![0u8; (sw * sh) as usize];

    // 2a. Distant pier near top horizon (`y in 75..190`, `pier_bottom_y ≈ 187.7 < 200.0`).
    // Verify `analyze_pier_obstacle` itself triggers_bypass, proving `pier_bottom_y` gate rejects it.
    let far_top_seg = make_ocean_with_pier_rect(OceanSide::Left, 360, 75, 900, 190);
    let far_obs = analyze_pier_obstacle(
        &far_top_seg.pier_mask,
        far_top_seg.width,
        far_top_seg.height,
        DEFAULT_PIER_AHEAD_MIN_PX,
    );
    assert!(
        far_obs.triggers_bypass(),
        "test fixture must trigger raw analyze_pier_obstacle so pier_bottom_y gating is exercised"
    );
    for _ in 0..3 {
        blocked.fill(0);
        let aug = policy.augment_blocked_mask(&far_top_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(
            !aug.obstacle_active,
            "far-top pier (pier_bottom_y={:?} < 200) must NOT activate bypass",
            aug.pier_bottom_y
        );
        assert!(aug.pier_bottom_y.is_some_and(|y| y < DEFAULT_PIER_ENTER_MIN_BOTTOM_Y));
    }

    // 2b. Pier already completely behind player feet (`y in 480..650`) MUST NOT activate bypass.
    let behind_seg = make_behind_pier_seg(OceanSide::Left);
    for _ in 0..3 {
        blocked.fill(0);
        let aug = policy.augment_blocked_mask(&behind_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(!aug.obstacle_active, "pier behind player must not activate bypass");
    }

    // 2c. Pier enters blocking band (`y in 120..220`, `pier_bottom_y ≈ 218 >= 200`) -> activates on frame 2.
    let enter_seg = make_ocean_with_pier_rect(OceanSide::Left, 400, 120, 840, 220);
    blocked.fill(0);
    assert!(!policy
        .augment_blocked_mask(&enter_seg, OceanSide::Left, &mut blocked, sw, sh)
        .obstacle_active);
    blocked.fill(0);
    let aug_entered =
        policy.augment_blocked_mask(&enter_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(aug_entered.obstacle_active);

    // 2d. Hysteresis: while active, pier jitters slightly upward to `pier_bottom_y ≈ 188`
    // (`170 <= 188 < 200`): MUST stay active with clear_debounce_frames == 0!
    for _ in 0..3 {
        blocked.fill(0);
        let aug_hyst =
            policy.augment_blocked_mask(&far_top_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(
            aug_hyst.obstacle_active,
            "hysteresis band [170, 200) must keep active bypass engaged without chatter"
        );
        assert_eq!(aug_hyst.clear_debounce_frames, 0);
    }

    // 2e. Pier moves beside player on seaward flank (`x in 150..410, y in 270..450`):
    // not blocking center, `side_front_px` large, `pier_bottom_y >= 260`, `pier_top_y < 460`.
    // Must stay active and report `pier_beside_player == true`.
    let beside_seg = make_ocean_with_pier_rect(OceanSide::Left, 150, 270, 410, 450);
    blocked.fill(0);
    let aug_beside =
        policy.augment_blocked_mask(&beside_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(aug_beside.obstacle_active);
    assert!(aug_beside.pier_beside_player);
    assert_eq!(aug_beside.clear_debounce_frames, 0);

    // 2f. Pier moves completely behind player (`y in 480..650`):
    // 1st frame stays active (clear_debounce_frames == 1), 2nd frame exits cleanly!
    blocked.fill(0);
    let aug_pass1 = policy.augment_blocked_mask(&behind_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(aug_pass1.obstacle_active);
    assert_eq!(aug_pass1.clear_debounce_frames, 1);

    blocked.fill(0);
    let aug_pass2 = policy.augment_blocked_mask(&behind_seg, OceanSide::Left, &mut blocked, sw, sh);
    assert!(
        !aug_pass2.obstacle_active,
        "pier passed behind player for 2 frames must exit bypass cleanly"
    );
    assert_eq!(aug_pass2.merged_pier_cells, 0);
}

// ===========================================================================
// 3. Left & Right `OceanSide` Unified `contour_2d` Inland Bypass A/B + Dead-End Fallback
// ===========================================================================

#[test]
fn contour_2d_unified_pier_policy_curves_inland_for_both_sides_and_returns_to_shore() {
    for side in [OceanSide::Left, OceanSide::Right] {
        let pier_seg = make_blocking_pier_seg(side);
        let straight_seg = make_straight_ocean_seg(side);
        let behind_seg = make_behind_pier_seg(side);

        let mut no_op = NoOpPierBypassPolicy;
        let base_plan = plan_coastal_contour_2d(
            &pier_seg,
            side,
            &mut no_op,
            CoastalContourOptions::default(),
        );
        let expected_inland_sign = f64::from(side.inland_sign());
        assert!(base_plan.found);
        assert!(!base_plan.obstacle_augment.obstacle_active);
        assert!(
            base_plan.bearing_deg * expected_inland_sign <= 5.0,
            "{side:?} NoOp policy ignores pier and does not steer inland (bearing={})",
            base_plan.bearing_deg
        );
        assert!(
            point_inside_mask_720(&pier_seg.pier_mask, base_plan.target_xy),
            "{side:?} NoOp target {:?} should collide with protruding wooden pier",
            base_plan.target_xy
        );

        let mut unified = UnifiedPierBypassPolicy::default();
        // Frame 1: debounce pending (does not alter contour yet).
        let plan_f1 = plan_coastal_contour_2d(
            &pier_seg,
            side,
            &mut unified,
            CoastalContourOptions::default(),
        );
        assert!(!plan_f1.obstacle_augment.obstacle_active);
        assert_eq!(plan_f1.obstacle_augment.enter_debounce_frames, 1);

        // Frame 2: bypass activates -> contour curves strictly inland around pier without `at_coast_end`.
        let plan_f2 = plan_coastal_contour_2d(
            &pier_seg,
            side,
            &mut unified,
            CoastalContourOptions::default(),
        );
        assert!(plan_f2.found, "{side:?} unified bypass must keep an attached inland contour");
        assert!(
            !plan_f2.at_coast_end,
            "{side:?} open inland bypass around pier must NOT falsely report at_coast_end"
        );
        assert!(plan_f2.obstacle_augment.obstacle_active);
        assert!(plan_f2.obstacle_augment.merged_pier_cells > 0);
        assert!(
            !point_inside_mask_720(&pier_seg.pier_mask, plan_f2.target_xy),
            "{side:?} unified bypass target {:?} must stay outside wooden_pier mask",
            plan_f2.target_xy
        );

        assert!(
            plan_f2.bearing_deg * expected_inland_sign >= 18.0
                && (plan_f2.bearing_deg - base_plan.bearing_deg) * expected_inland_sign >= 30.0,
            "{side:?} unified bypass must steer strictly inland vs NoOp (base={}, unified={}, expected sign={})",
            base_plan.bearing_deg,
            plan_f2.bearing_deg,
            expected_inland_sign
        );

        // After pier moves behind player for 2 frames, policy exits and contour returns identically
        // to the original straight ocean shoreline.
        let _ = plan_coastal_contour_2d(
            &behind_seg,
            side,
            &mut unified,
            CoastalContourOptions::default(),
        );
        let plan_returned = plan_coastal_contour_2d(
            &straight_seg,
            side,
            &mut unified,
            CoastalContourOptions::default(),
        );
        let expected_straight = plan_coastal_contour_2d(
            &straight_seg,
            side,
            &mut no_op,
            CoastalContourOptions::default(),
        );
        assert!(!plan_returned.obstacle_augment.obstacle_active);
        assert!(plan_returned.has_attached_route());
        assert!(
            (plan_returned.bearing_deg - expected_straight.bearing_deg).abs() < 1e-6,
            "{side:?} after clearing pier, contour must match pure ocean shoreline (returned={}, expected={})",
            plan_returned.bearing_deg,
            expected_straight.bearing_deg
        );
    }
}

#[test]
fn contour_2d_unified_pier_policy_preserves_dead_end_fallback_when_inland_is_sealed() {
    // Ocean on left (`x in 0..540`), pier seals the ENTIRE remaining width to the right cliff edge
    // (`x in 460..1280, y in 120..360`), leaving ZERO open inland detour corridor.
    let sealed_seg = make_ocean_with_pier_rect(OceanSide::Left, 460, 120, REF_WIDTH, 360);
    let mut policy = UnifiedPierBypassPolicy::default();
    let _ = plan_coastal_contour_2d(
        &sealed_seg,
        OceanSide::Left,
        &mut policy,
        CoastalContourOptions::default(),
    );
    let plan = plan_coastal_contour_2d(
        &sealed_seg,
        OceanSide::Left,
        &mut policy,
        CoastalContourOptions::default(),
    );
    assert!(plan.obstacle_augment.obstacle_active);
    assert!(
        !plan.has_attached_route() || plan.at_coast_end || plan.bearing_deg.abs() > 70.0,
        "when inland is completely sealed by pier+cliff, contour must not claim a straight open forward lane (plan={plan:?})"
    );

    // Also verify when ocean floods ahead + inland too (cove cliff + pier), `at_coast_end` triggers turnaround.
    let mut cove_cliff = make_cliff_end_ocean_seg(OceanSide::Left);
    fill_mask_rect(&mut cove_cliff.pier_mask, 420, 140, 860, 350);
    cove_cliff.pier_px = cove_cliff.pier_mask.iter().filter(|&&v| v > 0).count();
    let mut patrol = CoastalPatrolController::new(CoastalPatrolConfig {
        coast_end_confirm_ticks: 2,
        ..CoastalPatrolConfig::default()
    });
    patrol.set_ocean_side(OceanSide::Left);
    let mut policy2 = UnifiedPierBypassPolicy::default();
    let p1 = patrol
        .plan_frame(&cove_cliff, &mut policy2)
        .expect("plan 1");
    let _cmd1 = patrol.decide_command(&p1);
    let p2 = patrol
        .plan_frame(&cove_cliff, &mut policy2)
        .expect("plan 2");
    assert!(p2.obstacle_augment.obstacle_active);
    assert!(
        p2.at_coast_end || !p2.found,
        "sealed cove cliff + pier must preserve at_coast_end/turnaround fallback"
    );
    let cmd2 = patrol.decide_command(&p2);
    assert!(
        matches!(cmd2, CoastalPatrolCommand::Turnaround { .. }),
        "sealed cliff + pier must escalate to Turnaround, got {cmd2:?}"
    );
}

// ===========================================================================
// 4. End-to-End Closed Loop: Pier Bypass -> Suppress Bridge-Side Fish -> Clear -> Catch
// ===========================================================================

#[test]
fn e2e_coastal_pier_bypass_suppresses_bridge_fish_then_catches_open_ocean_fish_walk_only_zero_writes()
{
    let tmp = make_temp_dir("e2e_pier_bypass");
    let cal_path = tmp.0.join("readonly_pier_cal.json");
    assert!(!cal_path.exists());

    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Stage {
        PatrolAndBypass,
        AimMiss,
        AimSolid,
        WaitBite,
        ReelPull1,
        ReelRed1,
        ReelRed2,
        ReelClear,
        CatchDialogue,
        IdleDone,
    }

    let stage = Arc::new(Mutex::new(Stage::PatrolAndBypass));
    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let reticle_pos = Arc::new(Mutex::new(RefPoint::new(500, 360)));
    let target_xy = RefPoint::new(450, 340);

    let st_f = Arc::clone(&stage);
    let inp_f = Arc::clone(&input);
    let sh_f = Arc::clone(&world_shift);
    let ret_f = Arc::clone(&reticle_pos);
    let last_rec_idx = Arc::new(AtomicUsize::new(0));
    let red_released_seen = Arc::new(AtomicBool::new(false));
    let red_seen_f = Arc::clone(&red_released_seen);
    let seg_calls = Arc::new(AtomicUsize::new(0));
    let fish_detect_calls_during_pier = Arc::new(AtomicUsize::new(0));
    let inland_steer_seen_during_pier = Arc::new(AtomicBool::new(false));

    let seg_calls_f = Arc::clone(&seg_calls);
    let inland_seen_f = Arc::clone(&inland_steer_seen_during_pier);

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev_len = last_rec_idx.swap(rec.len(), Ordering::SeqCst);
            let mut cur = st_f.lock().unwrap();
            let cur_seg_idx = seg_calls_f.load(Ordering::SeqCst);
            for item in &rec[prev_len..] {
                match item {
                    RecordedInput::SetHeldDiff {
                        keys_down,
                        left_change,
                        ..
                    } => {
                        // Record real textured world scroll on every walk pulse so motion is progressed.
                        if keys_down.contains(&LogicalKey::MoveForward) {
                            sh_f.lock().unwrap().1 += 32;
                        }
                        if keys_down.contains(&LogicalKey::MoveRight) {
                            sh_f.lock().unwrap().0 -= 32;
                            if (2..=5).contains(&cur_seg_idx) {
                                inland_seen_f.store(true, Ordering::SeqCst);
                            }
                        }
                        if keys_down.contains(&LogicalKey::MoveLeft) {
                            sh_f.lock().unwrap().0 += 32;
                        }
                        if *left_change == Some(true)
                            && matches!(*cur, Stage::PatrolAndBypass | Stage::IdleDone)
                        {
                            *ret_f.lock().unwrap() = RefPoint::new(500, 360);
                            *cur = Stage::AimMiss;
                        }
                        if *left_change == Some(false) && *cur == Stage::AimSolid {
                            *cur = Stage::WaitBite;
                        }
                        if *left_change == Some(true) && *cur == Stage::WaitBite {
                            red_seen_f.store(false, Ordering::SeqCst);
                            *cur = Stage::ReelPull1;
                        }
                        if *left_change == Some(false)
                            && matches!(*cur, Stage::ReelRed2 | Stage::ReelClear)
                        {
                            red_seen_f.store(true, Ordering::SeqCst);
                            *cur = Stage::ReelClear;
                        }
                    }
                    RecordedInput::Action(InputAction::MoveRel3d { dx, dy }) => {
                        if *cur == Stage::PatrolAndBypass && *dx > 0 && (2..=5).contains(&cur_seg_idx)
                        {
                            inland_seen_f.store(true, Ordering::SeqCst);
                        }
                        if *cur == Stage::AimMiss && (*dx != 0 || *dy != 0) {
                            *ret_f.lock().unwrap() = target_xy;
                            *cur = Stage::AimSolid;
                        }
                    }
                    RecordedInput::Action(InputAction::KeyDown(LogicalKey::Interact)) => {
                        if *cur == Stage::CatchDialogue {
                            *cur = Stage::IdleDone;
                        }
                    }
                    _ => {}
                }
            }

            let render_stage = *cur;
            match *cur {
                Stage::ReelPull1 => *cur = Stage::ReelRed1,
                Stage::ReelRed1 => *cur = Stage::ReelRed2,
                Stage::ReelClear if red_seen_f.load(Ordering::SeqCst) => {
                    *cur = Stage::CatchDialogue;
                }
                _ => {}
            }
            drop(cur);

            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = match render_stage {
                Stage::PatrolAndBypass | Stage::IdleDone => textured_coastal_scene(sx, sy),
                _ => BgrImage::filled(REF_WIDTH, REF_HEIGHT, [140, 100, 35]).unwrap(),
            };
            match render_stage {
                Stage::PatrolAndBypass | Stage::IdleDone => {
                    draw_tool_tab(&mut img);
                    draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                }
                Stage::AimMiss | Stage::AimSolid => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_reticle_template(&mut img, *ret_f.lock().unwrap());
                }
                Stage::WaitBite => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_bite(&mut img);
                }
                Stage::ReelPull1 | Stage::ReelClear => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                }
                Stage::ReelRed1 | Stage::ReelRed2 => {
                    draw_white_rod_icon(&mut img, ROD_ACTION_ACTIVE_ROI);
                    draw_red_tension_line(&mut img);
                }
                Stage::CatchDialogue => {
                    draw_catch_dialogue_teardrop(&mut img);
                }
            }
            img
        },
    );

    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let pier_ahead_seg = make_blocking_pier_seg(OceanSide::Left);
    let pier_beside_seg = make_ocean_with_pier_rect(OceanSide::Left, 180, 275, 480, 450);
    let pier_behind_seg = make_behind_pier_seg(OceanSide::Left);
    let open_shore_seg = {
        let mut oc = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        fill_mask_rect(&mut oc, 0, 0, 560, REF_HEIGHT);
        make_coastal_seg(oc, vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize])
    };

    let seg_calls_b = Arc::clone(&seg_calls);
    let fish_during_pier_b = Arc::clone(&fish_detect_calls_during_pier);
    let st_b = Arc::clone(&stage);

    // Deterministic world progression across patrol ticks:
    // - seg call 1: pier ahead (debounce 1/2, no fish yet so patrol advances into pier)
    // - seg call 2: pier ahead (debounce 2/2 -> UnifiedPierBypassPolicy ACTIVATES!)
    // - seg call 3..=4: pier beside player (bypass stays active; bridge-side fish offered -> MUST BE SUPPRESSED!)
    // - seg call 5: pier moved behind player (clear debounce 1/2 -> bypass STILL active; fish STILL suppressed!)
    // - seg call 6: pier moved behind player (clear debounce 2/2 -> bypass EXITS cleanly!)
    // - seg call 7+: open ocean shoreline + castable fish -> Approach/Aim/WaitBite/Reel/Catch!
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let n = seg_calls_b.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                1 | 2 => pier_ahead_seg.clone(),
                3 | 4 => pier_beside_seg.clone(),
                5 | 6 => pier_behind_seg.clone(),
                _ => open_shore_seg.clone(),
            }
        }),
        fish_fn: Box::new(move |_, _| {
            let n = seg_calls.load(Ordering::SeqCst);
            if n == 1 {
                // Before bypass enters, no fish on frame 1 so patrol encounters pier on frame 2.
                return Vec::new();
            }
            if (2..=5).contains(&n) {
                // During active pier bypass (frames 2..=5), runner MUST suppress fish scanning/casting!
                fish_during_pier_b.fetch_add(1, Ordering::SeqCst);
                return vec![make_fish(440.0, 350.0, 0.92, false)];
            }
            // After exiting pier bypass (frame >= 6), open-ocean fish is ready to catch!
            vec![make_fish(450.0, 340.0, 0.90, false)]
        }),
        reticle_fn: Box::new(move |_, _, _| match *st_b.lock().unwrap() {
            Stage::AimSolid => ReticleClassification {
                label: ReticleClass::Solid,
                confidence: 0.96,
                probs: [0.01, 0.01, 0.96, 0.02],
            },
            Stage::AimMiss => ReticleClassification {
                label: ReticleClass::Miss,
                confidence: 0.91,
                probs: [0.02, 0.91, 0.05, 0.02],
            },
            _ => ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            },
        }),
    };

    let cfg = CoastalFishingConfig {
        max_catches: 1,
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    assert!(cfg.pier_bypass_enabled, "pier_bypass_enabled must default to true");

    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 2;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.cast.initial_appear_wait_ms = 20;
    rt_cfg.cast.step_settle_ms = 20;
    rt_cfg.cast.initial_hint = Some(RefPoint::new(500, 360));
    rt_cfg.wait_bite.poll_interval_ms = 10;
    rt_cfg.reel.poll_interval_ms = 10;
    rt_cfg.reel.red_cooldown_ms = 45;
    rt_cfg.reel.dialogue.advance_settle_ms = 20;
    rt_cfg.reel.dialogue.clear_confirm_ms = 20;

    // Calls `run_coastal_fishing_with_backend` directly to prove default `UnifiedPierBypassPolicy` wiring!
    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::new(CalibrationStoreMode::ReadOnly(Some(cal_path.clone()))),
        &rt_cfg,
    )
    .expect("end-to-end coastal pier bypass + catch loop must succeed");

    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxCatches(1))
    );
    assert_eq!(summary.core.stats.catches, 1);
    assert_eq!(summary.core.stats.casts, 1);
    assert!(
        summary.pier_bypass_ticks >= 3,
        "expected >= 3 active pier bypass ticks (frames 2..=5), got {}",
        summary.pier_bypass_ticks
    );
    assert_eq!(
        summary.pier_bypasses, 1,
        "expected exactly 1 completed wooden-pier bypass before fishing"
    );
    assert_eq!(
        fish_detect_calls_during_pier.load(Ordering::SeqCst),
        0,
        "runner must NOT scan or attempt to cast at bridge-side fish while pier_bypass_active == true"
    );
    assert!(
        inland_steer_seen_during_pier.load(Ordering::SeqCst),
        "active pier bypass must steer inland (rightward walk/yaw for OceanSide::Left)"
    );
    assert!(
        summary.core.stats.red_line_releases >= 1,
        "Q5 red-line release must fire during reel"
    );
    assert!(summary.phases_visited.contains(&CoastalPhase::Patrol));
    assert!(summary.phases_visited.contains(&CoastalPhase::Aim));
    assert!(summary.phases_visited.contains(&CoastalPhase::WaitBite));
    assert!(summary.phases_visited.contains(&CoastalPhase::Reel));

    let recorded = input.recorded();
    assert_walk_only_no_right_sprint_and_zero_move_abs(&recorded);
    assert!(input.held_inputs().is_empty(), "zero held inputs at exit");
    assert!(
        !cal_path.exists(),
        "ReadOnly calibration store must perform ZERO disk writes"
    );
}

// ===========================================================================
// 5. Turnaround Policy Reset, Bypass-Period Guardrails & Config Backwards Compat
// ===========================================================================

#[test]
fn turnaround_lock_resets_unified_pier_policy_transient_state() {
    struct SpyPierPolicy {
        inner: UnifiedPierBypassPolicy,
        reset_calls: Arc<AtomicUsize>,
        active_after_last_reset: Arc<AtomicBool>,
        saw_clean_opposite_side: Arc<AtomicBool>,
    }

    impl CoastalContourObstaclePolicy for SpyPierPolicy {
        fn augment_blocked_mask(
            &mut self,
            seg: &CoastalSegResult,
            ocean_side: OceanSide,
            blocked_small: &mut [u8],
            small_w: u32,
            small_h: u32,
        ) -> CoastalObstacleAugment {
            if ocean_side == OceanSide::Right
                && !self.inner.is_active()
                && self.inner.enter_streak() == 0
                && self.inner.clear_streak() == 0
                && self.inner.cached_pier_mask_small().is_none()
            {
                self.saw_clean_opposite_side.store(true, Ordering::SeqCst);
            }
            self.inner
                .augment_blocked_mask(seg, ocean_side, blocked_small, small_w, small_h)
        }

        fn reset(&mut self) {
            self.inner.reset();
            self.reset_calls.fetch_add(1, Ordering::SeqCst);
            self.active_after_last_reset
                .store(self.inner.is_active(), Ordering::SeqCst);
        }
    }

    let tmp = make_temp_dir("pier_turnaround_reset");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        |_seq| {
            let mut img = textured_coastal_scene(0, 0);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Cove cliff with pier on Left -> triggers active pier bypass AND `at_coast_end` -> Turnaround
    // -> once cumulative yaw >= turnaround_min_dx, reverse straight shore on Right locks!
    let mut sealed_cliff_pier = make_cliff_end_ocean_seg(OceanSide::Left);
    fill_mask_rect(&mut sealed_cliff_pier.pier_mask, 420, 140, 860, 350);
    sealed_cliff_pier.pier_px = sealed_cliff_pier
        .pier_mask
        .iter()
        .filter(|&&v| v > 0)
        .count();
    let reverse_right_seg = make_straight_ocean_seg(OceanSide::Right);

    let inp_b = Arc::clone(&input);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let yaw_sum: i32 = inp_b
                .recorded()
                .iter()
                .filter_map(|r| match r {
                    RecordedInput::Action(InputAction::MoveRel3d { dx, dy: 0 }) => Some(dx.abs()),
                    _ => None,
                })
                .sum();
            if yaw_sum >= 900 {
                reverse_right_seg.clone()
            } else {
                sealed_cliff_pier.clone()
            }
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let reset_calls = Arc::new(AtomicUsize::new(0));
    let active_after_reset = Arc::new(AtomicBool::new(true));
    let saw_clean_opposite_side = Arc::new(AtomicBool::new(false));
    let mut spy = SpyPierPolicy {
        inner: UnifiedPierBypassPolicy::default(),
        reset_calls: Arc::clone(&reset_calls),
        active_after_last_reset: Arc::clone(&active_after_reset),
        saw_clean_opposite_side: Arc::clone(&saw_clean_opposite_side),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.patrol.coast_end_confirm_ticks = 2;
    rt_cfg.patrol.turnaround_step_dx = 300;
    rt_cfg.patrol.turnaround_min_dx = 900;
    rt_cfg.patrol.turnaround_max_dx = 1500;
    rt_cfg.patrol.pivot_settle_ms = 20;
    rt_cfg.max_patrol_ticks = Some(4);

    let summary = run_coastal_fishing_with_policy(
        &cfg,
        &ctx,
        &mut backend,
        &mut spy,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("turnaround with active pier policy must succeed");

    assert_eq!(summary.ocean_side, Some(OceanSide::Right));
    assert_eq!(summary.turnarounds, 1);
    assert!(
        summary.pier_bypass_ticks >= 1,
        "pier bypass must have been active before turnaround"
    );
    assert_eq!(
        summary.pier_bypasses, 0,
        "turnaround-aborted pier bypass must not be miscounted as completed bypass"
    );
    assert!(
        reset_calls.load(Ordering::SeqCst) >= 2,
        "lifecycle guard + Turnaround lock must invoke obstacle_policy.reset()"
    );
    assert!(
        saw_clean_opposite_side.load(Ordering::SeqCst),
        "Turnaround lock must reset policy state BEFORE the first post-turnaround OceanSide::Right patrol frame"
    );
    assert!(
        !active_after_reset.load(Ordering::SeqCst),
        "policy must be inactive immediately after Turnaround reset"
    );
    assert!(!spy.inner.is_active());
    assert_eq!(spy.inner.enter_streak(), 0);
    assert_eq!(spy.inner.clear_streak(), 0);
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn pier_bypass_respects_max_duration_limit_cleanly() {
    let tmp = make_temp_dir("pier_max_duration");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_secs(12),
        |seq| {
            let mut img = textured_coastal_scene(0, (seq as i32) * 28);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let pier_seg = make_blocking_pier_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| pier_seg.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        max_duration_min: 1,
        no_catch_timeout_min: 0,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("max_duration_min during pier bypass must stop cleanly");

    assert_eq!(
        summary.core.stop_trigger,
        Some(FishingStopTrigger::MaxDurationMin(1))
    );
    assert!(
        summary.pier_bypass_ticks >= 1,
        "must have entered active pier bypass before hitting max_duration_min"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn pier_bypass_stamina_pre_emit_hook_triggers_safety_stop_with_uid_masked_diagnostic() {
    let tmp = make_temp_dir("pier_stamina_diag");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    // Normal patrol frames are ALWAYS clean (NO stamina toast) so `stop_guard.check_stamina`
    // passes. On the exact frame that activates pier bypass (seg call 2), right AFTER
    // `segment_coastal` runs and BEFORE `execute_walk_pulse` presses bypass walk keys, we inject
    // a brand-new transient stamina-alert frame into `frames.latest_frame()` so ONLY
    // `FishingPreEmitGuard` (PreEmitHook) intercepts the press and captures that exact frame!
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |seq| {
            let mut img = textured_coastal_scene(0, (seq as i32) * 28);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, diag) = make_ctx(
        Arc::clone(&frames) as Arc<dyn FrameSource>,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Frame 1: blocking pier ahead (debounce 1/2).
    // Frame 2: pier beside/ahead with inland dilated edge aligned right along player lane
    // (`x in 220..561, y in 120..440` -> dilated edge `585` + standoff `55` = `640`, so
    // `bearing_deg ≈ 0°`, `yaw_dx == 0`, jumping directly into `execute_walk_pulse`!).
    let pier_enter_1 = make_blocking_pier_seg(OceanSide::Left);
    let pier_aligned_2 = make_ocean_with_pier_rect(OceanSide::Left, 220, 120, 561, 440);
    let seg_count = Arc::new(AtomicUsize::new(0));
    let injected_seq = Arc::new(AtomicU64::new(0));
    let frames_for_seg = Arc::clone(&frames);
    let seq_for_seg = Arc::clone(&injected_seq);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let n = seg_count.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                pier_enter_1.clone()
            } else {
                if seq_for_seg.load(Ordering::SeqCst) == 0 {
                    let mut alert_img = textured_coastal_scene(0, (n as i32) * 28);
                    draw_tool_tab(&mut alert_img);
                    draw_white_rod_icon(&mut alert_img, ROD_ACTION_ROI);
                    // Put bright non-zero sentinel inside UID rect to verify UID masking zeroes it.
                    for y in 695..718 {
                        for x in 1125..1275 {
                            alert_img.set_pixel(x, y, [250, 200, 180]);
                        }
                    }
                    draw_no_stamina_toast(&mut alert_img);
                    let s = frames_for_seg.inject_latest(alert_img);
                    seq_for_seg.store(s, Ordering::SeqCst);
                }
                pier_aligned_2.clone()
            }
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        auto_eat: false,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.save_safety_diagnostics = true;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    match res {
        Err(RuntimeError::SafetyStop { code, .. }) => {
            assert!(
                code.starts_with("stamina_"),
                "expected stamina_* safety stop code, got {code}"
            );
        }
        other => panic!(
            "transient PreEmitHook stamina alert during active pier bypass must trigger SafetyStop, got {other:?}"
        ),
    }

    let alert_seq = injected_seq.load(Ordering::SeqCst);
    assert!(alert_seq > 0, "transient stamina frame must have been injected");
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());

    // Flush async diagnostic writer and verify saved PNG corresponds to exact `alert_seq`
    // and has 0 non-zero bytes in UID mask rect.
    drop(ctx);
    drop(diag);
    let diag_pngs: Vec<PathBuf> = fs::read_dir(&tmp.0)
        .unwrap()
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
        .collect();
    assert!(
        !diag_pngs.is_empty(),
        "stamina SafetyStop during pier bypass must save a UID-masked diagnostic PNG"
    );
    let fname = diag_pngs[0].file_name().unwrap().to_string_lossy();
    assert!(
        fname.contains(&format!("_{alert_seq}_")),
        "diagnostic PNG must capture exact PreEmitHook triggering frame seq={alert_seq}, got {fname}"
    );
    let bytes = fs::read(&diag_pngs[0]).expect("read saved diagnostic PNG");
    let decoded = load_template_bgr_bytes(&bytes).expect("decode saved diagnostic PNG");
    let (_, nonzero_bytes) =
        verify_uid_mask_zeroed(decoded.data(), decoded.width(), decoded.height());
    assert_eq!(
        nonzero_bytes, 0,
        "diagnostic PNG {:?} must have 0 non-zero bytes inside UID mask rect",
        diag_pngs[0]
    );
}

#[test]
fn pier_bypass_emergency_stop_mid_walk_releases_all_held_keys() {
    struct TriggerStopOnActiveBypassWalkClock {
        inner: Arc<MockClock>,
        stop: Arc<StopSignal>,
        input: Arc<MockInputController>,
        seg_calls: Arc<AtomicUsize>,
        triggered: AtomicBool,
    }

    impl Clock for TriggerStopOnActiveBypassWalkClock {
        fn now(&self) -> Instant {
            self.inner.now()
        }
        fn sleep(&self, dur: Duration) {
            self.inner.sleep(dur);
        }
        fn wait_interruptible(&self, stop: &StopSignal, dur: Duration) -> bool {
            // Once pier bypass is active (seg_calls >= 2) and walk keys are actively held, fire E-stop!
            if self.seg_calls.load(Ordering::SeqCst) >= 2
                && !self.input.held_inputs().keys.is_empty()
                && !self.triggered.swap(true, Ordering::SeqCst)
            {
                self.stop.trigger(StopReason::Hotkey);
                return true;
            }
            self.inner.wait_interruptible(stop, dur)
        }
    }

    let tmp = make_temp_dir("pier_estop_mid_walk");
    let base_clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();
    let seg_calls = Arc::new(AtomicUsize::new(0));

    let frames = ReactiveFrameSource::new(
        Arc::clone(&base_clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        |seq| {
            let mut img = textured_coastal_scene(0, (seq as i32) * 28);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );

    let estop_clock = Arc::new(TriggerStopOnActiveBypassWalkClock {
        inner: Arc::clone(&base_clock),
        stop: Arc::clone(&stop),
        input: Arc::clone(&input),
        seg_calls: Arc::clone(&seg_calls),
        triggered: AtomicBool::new(false),
    });
    let (ctx, _diag) = make_ctx_with_clock(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        estop_clock.clone(),
        tmp.0.clone(),
    );

    let pier_seg = make_ocean_with_pier_rect(OceanSide::Left, 440, 160, 680, 310);
    let seg_calls_b = Arc::clone(&seg_calls);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            seg_calls_b.fetch_add(1, Ordering::SeqCst);
            pier_seg.clone()
        }),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;

    let res = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    );
    assert!(
        matches!(res, Err(RuntimeError::Stopped(Some(StopReason::Hotkey)))),
        "mid-bypass E-stop must return Stopped(Hotkey), got {res:?}"
    );
    assert!(estop_clock.triggered.load(Ordering::SeqCst));
    assert!(
        input.held_inputs().is_empty(),
        "nested RAII guard must leave ZERO held keys after mid-bypass emergency stop"
    );
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn coastal_config_legacy_json_defaults_pier_bypass_enabled_and_allows_disable() {
    // 1. Legacy JSON omitting `pier_bypass_enabled` MUST default to `true`.
    let legacy_empty: CoastalFishingConfig =
        serde_json::from_str("{}").expect("empty JSON must deserialize");
    assert!(legacy_empty.pier_bypass_enabled);
    assert_eq!(legacy_empty, CoastalFishingConfig::default());

    let legacy_partial: CoastalFishingConfig =
        serde_json::from_str(r#"{"max_catches": 7, "target_quality": "gold_only"}"#)
            .expect("legacy partial JSON must deserialize");
    assert!(legacy_partial.pier_bypass_enabled);
    assert_eq!(legacy_partial.max_catches, 7);

    // 2. Explicit `false` disables unified pier bypass cleanly.
    let disabled: CoastalFishingConfig =
        serde_json::from_str(r#"{"pier_bypass_enabled": false, "max_catches": 3}"#)
            .expect("explicit pier_bypass_enabled=false must deserialize");
    assert!(!disabled.pier_bypass_enabled);
    assert_eq!(disabled.max_catches, 3);

    // 3. Unknown fields are still strictly rejected.
    assert!(
        serde_json::from_str::<CoastalFishingConfig>(r#"{"pier_bypass_mode": "3dof"}"#).is_err(),
        "unknown field must be rejected by deny_unknown_fields"
    );

    // 4. Verify `pier_bypass_enabled: false` routes `run_coastal_fishing_with_backend` to NoOp policy.
    let tmp = make_temp_dir("pier_disabled_noop");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        |seq| {
            let mut img = textured_coastal_scene(0, (seq as i32) * 28);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );
    let pier_seg = make_blocking_pier_seg(OceanSide::Left);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| pier_seg.clone()),
        fish_fn: Box::new(|_, _| Vec::new()),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&disabled);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_patrol_ticks = Some(3);

    let summary = run_coastal_fishing_with_backend(
        &disabled,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("disabled pier bypass should run with NoOp policy");
    assert_eq!(summary.pier_bypass_ticks, 0);
    assert_eq!(summary.pier_bypasses, 0);
    assert_eq!(recorded_left_mouse_down_count(&input.recorded()), 0);
}

// ===========================================================================
// 6. Round 1 Review Regression Tests (R1 - R5)
// ===========================================================================

#[test]
fn r1_persistent_sealed_pier_hairpin_and_pivots_escalate_to_turnaround_in_bounded_steps() {
    // 1a. Controller multi-frame test with exact R1 counterexample:
    //     obstacle_active = true, found = true, at_coast_end = false, reach_px = 220,
    //     ahead_water_ratio = 0.60, inland_ocean_ratio = 0.10, bearing_deg = 155 deg.
    let mut patrol = CoastalPatrolController::new(CoastalPatrolConfig::default());
    patrol.set_ocean_side(OceanSide::Left);

    let stuck_plan = CoastalContourPlan {
        ocean_side: OceanSide::Left,
        found: true,
        at_coast_end: false,
        bearing_deg: 155.0,
        preview_bearing_deg: 155.0,
        signed_lateral_px: 0.0,
        nearest_offset_xy: (0.0, 0.0),
        dist_to_lane_px: 20.0,
        player_ocean_dist_px: 55.0,
        reach_px: 220.0,
        target_xy: (700.0, 560.0),
        preview_xy: (700.0, 620.0),
        ocean_ratio: 0.25,
        ahead_water_ratio: 0.60,
        inland_ocean_ratio: 0.10,
        is_recovery_turn: false,
        obstacle_augment: CoastalObstacleAugment {
            obstacle_active: true,
            allow_without_ocean: true,
            lookahead_override_px: Some(135.0),
            standoff_bonus_px: 0.0,
            pier_beside_player: true,
            merged_pier_cells: 1800,
            pier_bottom_y: Some(340.0),
            pier_top_y: Some(160.0),
            enter_debounce_frames: 0,
            clear_debounce_frames: 0,
        },
    };

    let mut pivots = 0usize;
    let mut escalated_to_turnaround = false;
    for _ in 0..=(COASTAL_MAX_CONSECUTIVE_PIVOTS + 2) {
        match patrol.decide_command(&stuck_plan) {
            CoastalPatrolCommand::Pivot { .. } => {
                pivots += 1;
            }
            CoastalPatrolCommand::Turnaround { .. } => {
                escalated_to_turnaround = true;
                break;
            }
            other => panic!("expected Pivot then Turnaround on persistent blocked shore, got {other:?}"),
        }
    }
    assert!(
        escalated_to_turnaround,
        "persistent blocked pier pivots MUST escalate to Turnaround in bounded steps"
    );
    assert_eq!(
        pivots, COASTAL_MAX_CONSECUTIVE_PIVOTS,
        "must emit at most COASTAL_MAX_CONSECUTIVE_PIVOTS before escalating"
    );

    // 1b. Sharp-bearing pivot loop without high ahead_water_ratio is ALSO bounded, and a normal
    //     Walk resets pivot_streak so healthy cornering is unaffected.
    let mut patrol2 = CoastalPatrolController::new(CoastalPatrolConfig {
        max_consecutive_pivots: 3,
        ..CoastalPatrolConfig::default()
    });
    patrol2.set_ocean_side(OceanSide::Right);
    let sharp_plan = CoastalContourPlan {
        ocean_side: OceanSide::Right,
        ahead_water_ratio: 0.10,
        bearing_deg: -85.0,
        preview_bearing_deg: -85.0,
        ..stuck_plan.clone()
    };
    let straight_walk_plan = CoastalContourPlan {
        ocean_side: OceanSide::Right,
        ahead_water_ratio: 0.05,
        bearing_deg: 5.0,
        preview_bearing_deg: 5.0,
        ..stuck_plan.clone()
    };
    assert!(matches!(
        patrol2.decide_command(&sharp_plan),
        CoastalPatrolCommand::Pivot { .. }
    ));
    assert!(matches!(
        patrol2.decide_command(&sharp_plan),
        CoastalPatrolCommand::Pivot { .. }
    ));
    // A forward Walk resets pivot_streak back to 0.
    assert!(matches!(
        patrol2.decide_command(&straight_walk_plan),
        CoastalPatrolCommand::Walk { .. }
    ));
    for _ in 0..3 {
        assert!(matches!(
            patrol2.decide_command(&sharp_plan),
            CoastalPatrolCommand::Pivot { .. }
        ));
    }
    assert!(
        matches!(
            patrol2.decide_command(&sharp_plan),
            CoastalPatrolCommand::Turnaround { .. }
        ),
        "4th consecutive sharp-bearing Pivot must escalate to Turnaround when cap=3"
    );

    // 1c. Verify `plan_coastal_contour_2d` preserves true hairpin dead-end detection even when
    //     pier bypass is active and `inland_ocean_ratio` alone is low (pier seals inland half).
    let mut sealed_ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Ocean on left + flooding the entire forward corridor above y=360 (`ahead_water_ratio >= 0.45`),
    // while keeping inland half below y=360 mostly dry so `inland_ocean_ratio < 0.25`.
    fill_mask_rect(&mut sealed_ocean, 0, 0, 520, REF_HEIGHT);
    fill_mask_rect(&mut sealed_ocean, 0, 0, 900, 360);
    let mut sealed_pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    // Pier seals the entire remaining right/inland flank (`x in 640..1280, y in 160..420`)
    // leaving only a backward-pointing contour below player feet (`|bearing| >= 120°`).
    fill_mask_rect(&mut sealed_pier, 640, 160, REF_WIDTH, 420);
    let sealed_seg = make_coastal_seg(sealed_ocean, sealed_pier);

    let mut policy = UnifiedPierBypassPolicy::default();
    let _ = plan_coastal_contour_2d(
        &sealed_seg,
        OceanSide::Left,
        &mut policy,
        CoastalContourOptions::default(),
    );
    let plan = plan_coastal_contour_2d(
        &sealed_seg,
        OceanSide::Left,
        &mut policy,
        CoastalContourOptions::default(),
    );
    assert!(plan.obstacle_augment.obstacle_active);
    assert!(
        plan.inland_ocean_ratio < 0.25,
        "fixture must keep inland_ocean_ratio low ({}) while pier seals inland half",
        plan.inland_ocean_ratio
    );
    assert!(
        plan.at_coast_end || !plan.found,
        "pier-sealed forward hairpin must NOT mask at_coast_end (plan={plan:?})"
    );
}

#[test]
fn r2_disconnected_far_and_behind_piers_cannot_splice_entry_or_block_exit() {
    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let plane_len = (sw * sh) as usize;

    for side in [OceanSide::Left, OceanSide::Right] {
        // Exact R2 dual-region mask:
        // - Far pier A:    x in [400, 840), y in [80, 160)   (pier_bottom_y < 200)
        // - Behind pier B: x in [400, 840), y in [500, 620)  (pier_top_y > 430)
        let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        let mut dual_pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
        match side {
            OceanSide::Left => fill_mask_rect(&mut ocean, 0, 0, 540, REF_HEIGHT),
            OceanSide::Right => fill_mask_rect(&mut ocean, 740, 0, REF_WIDTH, REF_HEIGHT),
        }
        fill_mask_rect(&mut dual_pier, 400, 80, 840, 160);
        fill_mask_rect(&mut dual_pier, 400, 500, 840, 620);
        let dual_seg = make_coastal_seg(ocean, dual_pier);

        // Sanity check: naive global `analyze_pier_obstacle` WOULD have spliced A + B!
        let global_obs = analyze_pier_obstacle(
            &dual_seg.pier_mask,
            dual_seg.width,
            dual_seg.height,
            DEFAULT_PIER_AHEAD_MIN_PX,
        );
        assert!(
            global_obs.triggers_bypass(),
            "sanity check: global mask splices A + B into triggers_bypass=true"
        );

        // 2a. Entry test: feeding A + B for 4 consecutive frames MUST NOT activate bypass.
        let mut policy = UnifiedPierBypassPolicy::default();
        for frame_idx in 0..4 {
            let mut blocked = vec![0u8; plane_len];
            let aug = policy.augment_blocked_mask(&dual_seg, side, &mut blocked, sw, sh);
            assert!(
                !aug.obstacle_active,
                "{side:?} frame {frame_idx}: disconnected far+behind piers must NOT activate bypass"
            );
            assert_eq!(aug.enter_debounce_frames, 0);
            assert_eq!(aug.merged_pier_cells, 0);
            assert!(blocked.iter().all(|&v| v == 0));
        }

        // 2b. Exit test: activate on a real blocking pier, then present A + B for 2 frames ->
        //     MUST cleanly exit on frame 2 without being held active by the spliced pair!
        let real_pier = make_blocking_pier_seg(side);
        let mut blocked = vec![0u8; plane_len];
        let _ = policy.augment_blocked_mask(&real_pier, side, &mut blocked, sw, sh);
        blocked.fill(0);
        let aug_active = policy.augment_blocked_mask(&real_pier, side, &mut blocked, sw, sh);
        assert!(aug_active.obstacle_active);

        blocked.fill(0);
        let aug_exit1 = policy.augment_blocked_mask(&dual_seg, side, &mut blocked, sw, sh);
        assert!(aug_exit1.obstacle_active);
        assert_eq!(aug_exit1.clear_debounce_frames, 1);

        blocked.fill(0);
        let aug_exit2 = policy.augment_blocked_mask(&dual_seg, side, &mut blocked, sw, sh);
        assert!(
            !aug_exit2.obstacle_active,
            "{side:?} disconnected far+behind piers must NOT hold active bypass on exit frame 2"
        );
        assert_eq!(aug_exit2.merged_pier_cells, 0);
        assert!(blocked.iter().all(|&v| v == 0));
    }
}

#[test]
fn r3_sub_threshold_noise_specks_never_reintroduce_noise_or_overwrite_cached_pier() {
    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let plane_len = (sw * sh) as usize;

    // Build exact R3 noise mask: 1,100 disconnected 4x4 blocks aligned to the 4x downscale grid
    // inside the central forward lane (total = 17,600 px, every 8-CC at 320x180 has area == 1 < 12).
    let mut ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut ocean, 0, 0, 540, REF_HEIGHT);
    let mut noise_pier = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    let mut placed = 0usize;
    'outer: for gy in (30..108).step_by(2) {
        for gx in (110..210).step_by(2) {
            if placed >= 1100 {
                break 'outer;
            }
            let x0 = (gx * 4) as u32;
            let y0 = (gy * 4) as u32;
            fill_mask_rect(&mut noise_pier, x0, y0, x0 + 4, y0 + 4);
            placed += 1;
        }
    }
    assert_eq!(placed, 1100);
    let noise_seg = make_coastal_seg(ocean, noise_pier);
    assert_eq!(noise_seg.pier_px, 17_600);
    // Sanity check: global analyze_pier_obstacle sees 17,600 px in the center-ahead zone.
    assert!(
        analyze_pier_obstacle(
            &noise_seg.pier_mask,
            noise_seg.width,
            noise_seg.height,
            DEFAULT_PIER_AHEAD_MIN_PX
        )
        .triggers_bypass(),
        "sanity check: raw 1,100-block noise mask triggers naive global analyze_pier_obstacle"
    );

    // 3a. Fresh policy rejects pure noise on entry (never enters, never writes blocked_small).
    let mut fresh_policy = UnifiedPierBypassPolicy::default();
    for _ in 0..3 {
        let mut blocked = vec![0u8; plane_len];
        let aug = fresh_policy.augment_blocked_mask(&noise_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(!aug.obstacle_active);
        assert_eq!(aug.enter_debounce_frames, 0);
        assert_eq!(aug.merged_pier_cells, 0);
        assert!(blocked.iter().all(|&v| v == 0));
        assert!(fresh_policy.cached_pier_mask_small().is_none());
    }

    // 3b. Active policy with valid cached pier:
    //     - Frame 3 (1st noise frame) MUST treat noise as no valid observation (clear_streak=1),
    //       keep exact valid cache untouched, and merge ONLY the valid cache (ZERO noise cells).
    //     - Frame 4 (2nd consecutive noise frame) MUST cleanly exit and clear cache.
    let mut policy = UnifiedPierBypassPolicy::default();
    let real_pier = make_blocking_pier_seg(OceanSide::Left);
    let mut blocked = vec![0u8; plane_len];
    let _ = policy.augment_blocked_mask(&real_pier, OceanSide::Left, &mut blocked, sw, sh);
    blocked.fill(0);
    let aug_active = policy.augment_blocked_mask(&real_pier, OceanSide::Left, &mut blocked, sw, sh);
    assert!(aug_active.obstacle_active);
    let valid_cache = policy
        .cached_pier_mask_small()
        .expect("active policy must cache valid dilated pier mask")
        .to_vec();
    let valid_cells = aug_active.merged_pier_cells;
    assert_eq!(blocked, valid_cache);

    let mut blocked_noise1 = vec![0u8; plane_len];
    let aug_n1 =
        policy.augment_blocked_mask(&noise_seg, OceanSide::Left, &mut blocked_noise1, sw, sh);
    assert!(aug_n1.obstacle_active);
    assert_eq!(
        aug_n1.clear_debounce_frames, 1,
        "noise-only frame must advance clear debounce instead of counting as valid obstruction"
    );
    assert_eq!(aug_n1.merged_pier_cells, valid_cells);
    assert_eq!(
        blocked_noise1, valid_cache,
        "synthesized blocked mask must match cached valid pier exactly with ZERO noise cells"
    );
    assert_eq!(
        policy.cached_pier_mask_small(),
        Some(valid_cache.as_slice()),
        "valid pier cache must NOT be overwritten by sub-threshold noise"
    );

    let mut blocked_noise2 = vec![0u8; plane_len];
    let aug_n2 =
        policy.augment_blocked_mask(&noise_seg, OceanSide::Left, &mut blocked_noise2, sw, sh);
    assert!(
        !aug_n2.obstacle_active,
        "sustained noise-only frames must cleanly exit bypass on frame 2"
    );
    assert_eq!(aug_n2.merged_pier_cells, 0);
    assert!(blocked_noise2.iter().all(|&v| v == 0));
    assert!(policy.cached_pier_mask_small().is_none());
}

#[test]
fn r4_approach_fresh_segmentation_activates_pier_bypass_aborts_cast_and_preserves_bypass() {
    let tmp = make_temp_dir("r4_approach_pier_abort");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let inp_f = Arc::clone(&input);
    let sh_f = Arc::clone(&world_shift);
    let last_rec_idx = Arc::new(AtomicUsize::new(0));

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev_len = last_rec_idx.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev_len..] {
                if let RecordedInput::SetHeldDiff { keys_down, .. } = item {
                    if keys_down.contains(&LogicalKey::MoveLeft) {
                        sh_f.lock().unwrap().0 += 36;
                    }
                    if keys_down.contains(&LogicalKey::MoveRight) {
                        sh_f.lock().unwrap().0 -= 36;
                    }
                    if keys_down.contains(&LogicalKey::MoveForward) {
                        sh_f.lock().unwrap().1 += 32;
                    }
                }
            }
            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = textured_coastal_scene(sx, sy);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Ocean starts at x=480 (160 px left of player -> forces Approach toward fish at (440, 380)),
    // while protruding blocking pier occupies x in [460, 760), y in [160, 340) (fish is OUTSIDE pier!).
    let mut pier_approach_ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut pier_approach_ocean, 0, 0, 480, REF_HEIGHT);
    let mut pier_approach_mask = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut pier_approach_mask, 460, 160, 760, 340);
    let pier_approach_seg = make_coastal_seg(pier_approach_ocean, pier_approach_mask);
    let clear_seg = make_straight_ocean_seg(OceanSide::Left);

    let seg_calls = Arc::new(AtomicUsize::new(0));
    let seg_calls_b = Arc::clone(&seg_calls);
    let fish_calls_after_abort = Arc::new(AtomicUsize::new(0));
    let fish_calls_after_abort_b = Arc::clone(&fish_calls_after_abort);

    // Timeline:
    // - seg 1 (Patrol tick 1): blocking pier (enter_streak = 1) + fish outside pier -> enters Approach!
    // - seg 2 (Approach pulse 1 fresh seg): blocking pier (enter_streak = 2 -> ACTIVATES bypass!)
    //   -> MUST abort Approach, skip Aim, reverse the approach pulse via return_to_coastal_route!
    // - seg 3 (return_to_coastal_route post-return seg): blocking pier -> stays active!
    // - seg 4 (Patrol tick 2): blocking pier -> STILL active immediately (fish scan MUST be suppressed!)
    // - seg 5..=6 (Patrol ticks 3..=4): clear straight shore -> cleanly exits bypass!
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let n = seg_calls_b.fetch_add(1, Ordering::SeqCst) + 1;
            if n <= 4 {
                pier_approach_seg.clone()
            } else {
                clear_seg.clone()
            }
        }),
        fish_fn: Box::new(move |_, _| {
            let n = seg_calls.load(Ordering::SeqCst);
            if n == 1 {
                // Only fish outside pier on patrol tick 1 triggers Approach.
                vec![make_fish(440.0, 380.0, 0.90, false)]
            } else if n <= 4 {
                // While pier bypass is active (seg 2..=4), runner MUST NOT scan fish!
                fish_calls_after_abort_b.fetch_add(1, Ordering::SeqCst);
                vec![make_fish(440.0, 380.0, 0.90, false)]
            } else {
                Vec::new()
            }
        }),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_patrol_ticks = Some(4);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("R4 approach pier abort scenario must succeed cleanly");

    assert!(
        summary.phases_visited.contains(&CoastalPhase::Approach),
        "scenario must enter Approach on frame 1 (enter_streak=1)"
    );
    assert!(
        !summary.phases_visited.contains(&CoastalPhase::Aim),
        "activating pier bypass during Approach MUST abort before entering Aim"
    );
    assert_eq!(summary.core.stats.casts, 0, "ZERO casts permitted after pier abort");
    assert_eq!(
        recorded_left_mouse_down_count(&input.recorded()),
        0,
        "ZERO left-mouse cast presses permitted"
    );
    assert!(
        summary.return_steps >= 1,
        "approach displacement prior to pier abort must be reversed safely"
    );
    assert_eq!(
        fish_calls_after_abort.load(Ordering::SeqCst),
        0,
        "active pier bypass preserved into subsequent Patrol must suppress fish scanning immediately"
    );
    assert!(
        summary.pier_bypass_ticks >= 2,
        "expected active pier bypass ticks across Approach abort + subsequent Patrol, got {}",
        summary.pier_bypass_ticks
    );
    assert_eq!(
        summary.pier_bypasses, 1,
        "pier bypass must complete cleanly after 2 clear frames"
    );
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn r5_injected_policy_resets_on_every_exit_path_preventing_cross_run_leakage() {
    let mut shared_policy = UnifiedPierBypassPolicy::default();

    // 5a. Run #1 exits normally via `max_patrol_ticks = Some(2)` while pier bypass is ACTIVE.
    {
        let tmp = make_temp_dir("r5_run1_active_exit");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = make_mock_input();
        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(25),
            |seq| {
                let mut img = textured_coastal_scene(0, (seq as i32) * 24);
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                img
            },
        );
        let (ctx, _diag) = make_ctx(
            frames,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );
        let pier_seg = make_blocking_pier_seg(OceanSide::Left);
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| pier_seg.clone()),
            fish_fn: Box::new(|_, _| Vec::new()),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            }),
        };
        let cfg = CoastalFishingConfig {
            no_catch_timeout_min: 5,
            ..CoastalFishingConfig::default()
        };
        let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        rt_cfg.pitch.steps = 1;
        rt_cfg.pitch.step_delay_ms = 0;
        rt_cfg.pitch.settle_ms = 0;
        rt_cfg.max_patrol_ticks = Some(2);

        let summary1 = run_coastal_fishing_with_policy(
            &cfg,
            &ctx,
            &mut backend,
            &mut shared_policy,
            CalibrationStore::memory_only(),
            &rt_cfg,
        )
        .expect("Run #1 must succeed");
        assert!(
            summary1.pier_bypass_ticks >= 1,
            "Run #1 must activate pier bypass before exiting on max_patrol_ticks"
        );
    }

    // Immediately after Run #1 returns, `shared_policy` MUST be completely reset!
    assert!(
        !shared_policy.is_active(),
        "injected policy must NOT remain active after Run #1 returns"
    );
    assert_eq!(shared_policy.enter_streak(), 0);
    assert_eq!(shared_policy.clear_streak(), 0);
    assert!(
        shared_policy.cached_pier_mask_small().is_none(),
        "injected policy must NOT retain cached pier mask after Run #1 returns"
    );

    // 5b. Run #2 reuses the SAME `shared_policy` on a clear straight ocean shore ->
    //     frame 1 MUST NOT inherit stale active bypass or suppress fish scanning!
    {
        let tmp = make_temp_dir("r5_run2_clean_start");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        let input = make_mock_input();
        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(25),
            |seq| {
                let mut img = textured_coastal_scene(0, (seq as i32) * 24);
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                img
            },
        );
        let (ctx, _diag) = make_ctx(
            frames,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );
        let clear_seg = make_straight_ocean_seg(OceanSide::Left);
        let fish_scanned_frame1 = Arc::new(AtomicBool::new(false));
        let fish_scanned_b = Arc::clone(&fish_scanned_frame1);
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| clear_seg.clone()),
            fish_fn: Box::new(move |_, _| {
                fish_scanned_b.store(true, Ordering::SeqCst);
                Vec::new()
            }),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            }),
        };
        let cfg = CoastalFishingConfig {
            no_catch_timeout_min: 5,
            ..CoastalFishingConfig::default()
        };
        let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        rt_cfg.pitch.steps = 1;
        rt_cfg.pitch.step_delay_ms = 0;
        rt_cfg.pitch.settle_ms = 0;
        rt_cfg.max_patrol_ticks = Some(1);

        let summary2 = run_coastal_fishing_with_policy(
            &cfg,
            &ctx,
            &mut backend,
            &mut shared_policy,
            CalibrationStore::memory_only(),
            &rt_cfg,
        )
        .expect("Run #2 must succeed");
        assert_eq!(
            summary2.pier_bypass_ticks, 0,
            "Run #2 frame 1 on clear shore must NOT inherit stale pier bypass state"
        );
        assert!(
            fish_scanned_frame1.load(Ordering::SeqCst),
            "Run #2 frame 1 on clear shore must scan fish normally (not suppressed by stale bypass)"
        );
    }

    // 5c. Early error exit (pre-stopped `StopSignal` and mid-run `Err(Stopped)`) MUST ALSO reset
    //     any pre-existing or mid-run active state on the injected policy!
    let pier_seg = make_blocking_pier_seg(OceanSide::Left);
    let mut blocked = vec![0u8; (COASTAL_PLAN_W * COASTAL_PLAN_H) as usize];
    let _ = shared_policy.augment_blocked_mask(
        &pier_seg,
        OceanSide::Left,
        &mut blocked,
        COASTAL_PLAN_W,
        COASTAL_PLAN_H,
    );
    blocked.fill(0);
    let _ = shared_policy.augment_blocked_mask(
        &pier_seg,
        OceanSide::Left,
        &mut blocked,
        COASTAL_PLAN_W,
        COASTAL_PLAN_H,
    );
    assert!(shared_policy.is_active());
    assert!(shared_policy.cached_pier_mask_small().is_some());

    {
        let tmp = make_temp_dir("r5_early_err_exit");
        let clock = Arc::new(MockClock::new());
        let stop = Arc::new(StopSignal::new());
        stop.trigger(StopReason::UserRequested);
        let input = make_mock_input();
        let frames = ReactiveFrameSource::new(
            Arc::clone(&clock),
            Arc::clone(&stop),
            Duration::from_millis(25),
            |_| textured_coastal_scene(0, 0),
        );
        let (ctx, _diag) = make_ctx(
            frames,
            Arc::clone(&input),
            Arc::clone(&stop),
            Arc::clone(&clock),
            tmp.0.clone(),
        );
        let mut backend = MockCoastalBackend {
            seg_fn: Box::new(move |_| pier_seg.clone()),
            fish_fn: Box::new(|_, _| Vec::new()),
            reticle_fn: Box::new(|_, _, _| ReticleClassification {
                label: ReticleClass::None,
                confidence: 0.99,
                probs: [0.99, 0.01, 0.0, 0.0],
            }),
        };
        let cfg = CoastalFishingConfig {
            no_catch_timeout_min: 5,
            ..CoastalFishingConfig::default()
        };
        let rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
        let res = run_coastal_fishing_with_policy(
            &cfg,
            &ctx,
            &mut backend,
            &mut shared_policy,
            CalibrationStore::memory_only(),
            &rt_cfg,
        );
        assert!(matches!(
            res,
            Err(RuntimeError::Stopped(Some(StopReason::UserRequested)))
        ));
    }
    assert!(
        !shared_policy.is_active(),
        "early Stopped error exit must reset injected policy"
    );
    assert!(shared_policy.cached_pier_mask_small().is_none());
}

// ===========================================================================
// 7. Round 2 Review Regression Tests (RR1 - RR3)
// ===========================================================================

#[test]
fn rr1_alternating_pivot_and_search_sweep_escalate_to_turnaround_within_no_walk_budget() {
    let mut patrol = CoastalPatrolController::new(CoastalPatrolConfig::default());
    patrol.set_ocean_side(OceanSide::Left);

    let active_aug = CoastalObstacleAugment {
        obstacle_active: true,
        allow_without_ocean: true,
        lookahead_override_px: Some(135.0),
        standoff_bonus_px: 0.0,
        pier_beside_player: true,
        merged_pier_cells: 1600,
        pier_bottom_y: Some(340.0),
        pier_top_y: Some(160.0),
        enter_debounce_frames: 0,
        clear_debounce_frames: 0,
    };
    let frame_a = CoastalContourPlan {
        ocean_side: OceanSide::Left,
        found: true,
        at_coast_end: false,
        bearing_deg: 115.0,
        preview_bearing_deg: 115.0,
        signed_lateral_px: 0.0,
        nearest_offset_xy: (0.0, 0.0),
        dist_to_lane_px: 20.0,
        player_ocean_dist_px: 55.0,
        reach_px: 220.0,
        target_xy: (760.0, 480.0),
        preview_xy: (780.0, 510.0),
        ocean_ratio: 0.25,
        ahead_water_ratio: 0.60,
        inland_ocean_ratio: 0.10,
        is_recovery_turn: false,
        obstacle_augment: active_aug,
    };
    let frame_b = CoastalContourPlan {
        bearing_deg: 125.0,
        preview_bearing_deg: 125.0,
        at_coast_end: true,
        ..frame_a.clone()
    };

    // Exact RR1 alternating sequence A (Pivot) -> B (SearchSweep) -> A -> B ...
    // MUST escalate to Turnaround in <= COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS + 1 decisions!
    let mut pivots = 0usize;
    let mut sweeps = 0usize;
    let mut escalated = false;
    for step in 0..=(COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS + 2) {
        let plan = if step % 2 == 0 { &frame_a } else { &frame_b };
        match patrol.decide_command(plan) {
            CoastalPatrolCommand::Pivot { .. } => pivots += 1,
            CoastalPatrolCommand::SearchSweep { .. } => sweeps += 1,
            CoastalPatrolCommand::Turnaround { .. } => {
                escalated = true;
                break;
            }
            other => panic!("unexpected command during RR1 alternation: {other:?}"),
        }
    }
    assert!(
        escalated,
        "alternating Pivot / SearchSweep must escalate to Turnaround within bounded decisions"
    );
    assert!(pivots >= 1 && sweeps >= 1);
    assert_eq!(
        pivots + sweeps,
        COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS,
        "non-walk budget must trigger Turnaround right after COASTAL_MAX_CONSECUTIVE_NO_WALK_TICKS"
    );

    // Also verify alternating Pivot / lost-coast (`!found`) SearchSweep escalates within budget,
    // and that a genuine Walk resets the non-walk budget cleanly.
    let frame_lost = CoastalContourPlan {
        found: false,
        at_coast_end: false,
        ..frame_a.clone()
    };
    let frame_walk = CoastalContourPlan {
        ahead_water_ratio: 0.05,
        bearing_deg: 4.0,
        preview_bearing_deg: 4.0,
        at_coast_end: false,
        ..frame_a.clone()
    };
    let mut patrol2 = CoastalPatrolController::new(CoastalPatrolConfig {
        max_consecutive_no_walk_ticks: 4,
        ..CoastalPatrolConfig::default()
    });
    patrol2.set_ocean_side(OceanSide::Right);
    assert!(matches!(
        patrol2.decide_command(&frame_a),
        CoastalPatrolCommand::Pivot { .. }
    ));
    assert!(matches!(
        patrol2.decide_command(&frame_lost),
        CoastalPatrolCommand::SearchSweep { .. }
    ));
    // Real Walk clears the non-walk budget back to 0.
    assert!(matches!(
        patrol2.decide_command(&frame_walk),
        CoastalPatrolCommand::Walk { .. }
    ));
    for step in 0..4 {
        let p = if step % 2 == 0 { &frame_a } else { &frame_lost };
        let cmd = patrol2.decide_command(p);
        assert!(
            matches!(
                cmd,
                CoastalPatrolCommand::Pivot { .. } | CoastalPatrolCommand::SearchSweep { .. }
            ),
            "step {step} within budget=4 should emit Pivot/SearchSweep, got {cmd:?}"
        );
    }
    assert!(
        matches!(
            patrol2.decide_command(&frame_a),
            CoastalPatrolCommand::Turnaround { .. }
        ),
        "5th consecutive mixed Pivot/SearchSweep decision must escalate to Turnaround when cap=4"
    );
}

#[test]
fn rr2_approach_pier_abort_records_skip_zone_and_resumes_patrol_when_pier_vanishes() {
    let tmp = make_temp_dir("rr2_approach_skip_zone");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();

    let world_shift = Arc::new(Mutex::new((0i32, 0i32)));
    let inp_f = Arc::clone(&input);
    let sh_f = Arc::clone(&world_shift);
    let last_rec_idx = Arc::new(AtomicUsize::new(0));

    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |_seq| {
            let rec = inp_f.recorded();
            let prev_len = last_rec_idx.swap(rec.len(), Ordering::SeqCst);
            for item in &rec[prev_len..] {
                if let RecordedInput::SetHeldDiff { keys_down, .. } = item {
                    if keys_down.contains(&LogicalKey::MoveLeft) {
                        sh_f.lock().unwrap().0 += 36;
                    }
                    if keys_down.contains(&LogicalKey::MoveRight) {
                        sh_f.lock().unwrap().0 -= 36;
                    }
                    if keys_down.contains(&LogicalKey::MoveForward) {
                        sh_f.lock().unwrap().1 += 32;
                    }
                }
            }
            let (sx, sy) = *sh_f.lock().unwrap();
            let mut img = textured_coastal_scene(sx, sy);
            draw_tool_tab(&mut img);
            draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    // Ocean at x=480 (160 px left of player -> forces Approach toward fish at (440, 380)).
    let mut clear_ocean = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut clear_ocean, 0, 0, 480, REF_HEIGHT);
    let clear_seg = make_coastal_seg(clear_ocean.clone(), vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize]);
    let mut pier_mask = vec![0u8; (REF_WIDTH * REF_HEIGHT) as usize];
    fill_mask_rect(&mut pier_mask, 460, 160, 760, 340);
    let pier_seg = make_coastal_seg(clear_ocean, pier_mask);

    let seg_calls = Arc::new(AtomicUsize::new(0));
    let seg_calls_b = Arc::clone(&seg_calls);

    // Exact RR2 timeline:
    // - seg 1 (Patrol frame 1): NO pier + fish at (440, 380) -> enters Approach!
    // - seg 2 (Approach pulse 1): pier appears (enter_streak = 1) + fish still present -> pulse 2!
    // - seg 3 (Approach pulse 2): pier persists (enter_streak = 2 -> bypass ACTIVATES!) ->
    //   aborts Approach, records Skip Zone BEFORE reversing pulses!
    // - seg 4.. (return_to_coastal_route & subsequent Patrol ticks): pier IMMEDIATELY vanishes,
    //   while backend CONTINUES reporting the exact same fish at (440, 380)!
    //   Skip Zone translated back by return steps MUST suppress re-approaching that fish so
    //   patrol resumes cleanly and reaches `max_patrol_ticks = Some(3)` with `approach_attempts == 1`.
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let n = seg_calls_b.fetch_add(1, Ordering::SeqCst) + 1;
            match n {
                2 | 3 => pier_seg.clone(),
                _ => clear_seg.clone(),
            }
        }),
        fish_fn: Box::new(|_, _| vec![make_fish(440.0, 380.0, 0.90, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::None,
            confidence: 0.99,
            probs: [0.99, 0.01, 0.0, 0.0],
        }),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.max_patrol_ticks = Some(3);

    let summary = run_coastal_fishing_with_backend(
        &cfg,
        &ctx,
        &mut backend,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("RR2 approach pier abort + vanish must resume patrol without looping");

    assert_eq!(
        summary.approach_attempts, 1,
        "Skip Zone recorded on Approach pier abort must prevent re-approaching the same fish after returning"
    );
    assert!(
        summary.skip_zones_recorded >= 1,
        "Approach pier abort must record a temporary Skip Zone for the aborted target"
    );
    assert!(
        summary.return_steps >= 1,
        "Approach pulses before pier abort must be reversed via return_to_coastal_route"
    );
    assert_eq!(
        summary.patrol_ticks, 3,
        "after Skip Zone suppresses the repeated fish, patrol must resume and advance patrol_ticks"
    );
    assert_eq!(summary.core.stats.casts, 0);
    assert_eq!(recorded_left_mouse_down_count(&input.recorded()), 0);
    assert!(summary.pier_bypasses <= 1);
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}

#[test]
fn rr3_unaligned_single_pier_preserves_exact_entry_threshold_across_all_4px_grid_offsets() {
    let sw = COASTAL_PLAN_W;
    let sh = COASTAL_PLAN_H;
    let plane_len = (sw * sh) as usize;

    // Exact RR3 counterexample: 180x90 solid pier (`16,200 px >= 16,000`) tested across ALL
    // 16 `(dx, dy) in 0..4 x 0..4` grid alignments relative to the 4x downscale grid, starting
    // from Astra's exact `x in [500, 680), y in [150, 240)` unaligned rectangle.
    for dy in 0..4u32 {
        for dx in 0..4u32 {
            let x0 = 500 + dx;
            let y0 = 150 + dy;
            let x1 = x0 + 180;
            let y1 = y0 + 90;
            let seg = make_ocean_with_pier_rect(OceanSide::Left, x0, y0, x1, y1);
            assert_eq!(seg.pier_px, 16_200);

            let mut policy = UnifiedPierBypassPolicy::default();
            let mut blocked = vec![0u8; plane_len];
            let aug1 =
                policy.augment_blocked_mask(&seg, OceanSide::Left, &mut blocked, sw, sh);
            assert!(
                !aug1.obstacle_active && aug1.enter_debounce_frames == 1,
                "offset ({dx},{dy}) frame 1 must pass exact full-res entry gate (aug1={aug1:?})"
            );

            blocked.fill(0);
            let aug2 =
                policy.augment_blocked_mask(&seg, OceanSide::Left, &mut blocked, sw, sh);
            assert!(
                aug2.obstacle_active && aug2.merged_pier_cells > 0,
                "offset ({dx},{dy}) frame 2 must activate bypass without grid-alignment pixel loss (aug2={aug2:?})"
            );
            assert!(blocked.iter().any(|&v| v > 0));
        }
    }

    // Sub-threshold control (`180 x 88 = 15,840 px < 16,000`) MUST NOT activate bypass.
    let sub_seg = make_ocean_with_pier_rect(OceanSide::Left, 500, 152, 680, 240);
    assert_eq!(sub_seg.pier_px, 15_840);
    let mut policy_sub = UnifiedPierBypassPolicy::default();
    for _ in 0..3 {
        let mut blocked = vec![0u8; plane_len];
        let aug =
            policy_sub.augment_blocked_mask(&sub_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(
            !aug.obstacle_active && aug.enter_debounce_frames == 0,
            "15,840 px (< 16,000) single pier must stay below entry threshold"
        );
    }
}

#[test]
fn pr3_r3_auto_eat_preserves_active_pier_bypass_hysteresis_and_cast_suppression() {
    use crate::game::RefRect;
    use crate::tasks::fishing::vision::HUNGER_ZERO_ROI;
    use crate::vision::cv::load_template_gray_bytes;

    // 1. Construct a hysteresis-only pier frame: `x in 460..540, y in 260..420` (12,800 px < 16,000,
    //    beside the player on the left with `side_front_px > 0`, `blocking_center == false`).
    //    Prove that a fresh/reset policy CANNOT enter on this frame, whereas an already-active
    //    policy STAYS active!
    let blocking_seg = make_blocking_pier_seg(OceanSide::Left);
    let hysteresis_seg = make_ocean_with_pier_rect(OceanSide::Left, 460, 260, 540, 420);
    {
        let sw = COASTAL_PLAN_W;
        let sh = COASTAL_PLAN_H;
        let mut fresh = UnifiedPierBypassPolicy::default();
        let mut blocked = vec![0u8; (sw * sh) as usize];
        let aug_fresh =
            fresh.augment_blocked_mask(&hysteresis_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(
            !aug_fresh.obstacle_active && aug_fresh.enter_debounce_frames == 0,
            "fresh/reset policy must NOT qualify for entry on hysteresis_seg (aug={aug_fresh:?})"
        );
        let mut active = UnifiedPierBypassPolicy::default();
        blocked.fill(0);
        active.augment_blocked_mask(&blocking_seg, OceanSide::Left, &mut blocked, sw, sh);
        blocked.fill(0);
        let aug_on =
            active.augment_blocked_mask(&blocking_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(aug_on.obstacle_active);
        blocked.fill(0);
        let aug_hold =
            active.augment_blocked_mask(&hysteresis_seg, OceanSide::Left, &mut blocked, sw, sh);
        assert!(
            aug_hold.obstacle_active && aug_hold.clear_debounce_frames == 0,
            "already-active policy MUST remain active via hysteresis on hysteresis_seg (aug={aug_hold:?})"
        );
    }

    // 2. End-to-end coastal run:
    //    - Seg 1 & 2: `blocking_seg` activates bypass (`is_active == true`).
    //    - Seg 3+: `hysteresis_seg` (beside the bridge), plus a fish visible beside the pier.
    //    - Right after Seg 2 (before Seg 3), low stamina (`zero_hunger` + equipped food) triggers
    //      `auto_eat` recovery + light pitch.
    //    - Verify `obstacle_policy` was NOT reset across `auto_eat`, stayed active immediately on
    //      the first post-eat frame, and kept fish casting suppressed (`casts == 0`)!
    let z_tpl = load_template_bgr_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_z_key.png"
    ))
    .unwrap();
    let zero_tpl = load_template_gray_bytes(include_bytes!(
        "../../../../assets/templates/fishing/food_zero_mask.png"
    ))
    .unwrap();

    struct SpyPierPolicy {
        inner: UnifiedPierBypassPolicy,
        reset_before_exit: Arc<AtomicUsize>,
        seg_calls: Arc<AtomicUsize>,
        dropped_after_eat: Arc<AtomicBool>,
        z_seen: Arc<AtomicBool>,
    }
    impl CoastalContourObstaclePolicy for SpyPierPolicy {
        fn augment_blocked_mask(
            &mut self,
            seg: &CoastalSegResult,
            ocean_side: OceanSide,
            blocked_small: &mut [u8],
            sw: u32,
            sh: u32,
        ) -> CoastalObstacleAugment {
            let aug = self
                .inner
                .augment_blocked_mask(seg, ocean_side, blocked_small, sw, sh);
            if self.z_seen.load(Ordering::SeqCst) && !aug.obstacle_active {
                self.dropped_after_eat.store(true, Ordering::SeqCst);
            }
            aug
        }
        fn reset(&mut self) {
            if self.seg_calls.load(Ordering::SeqCst) > 0 {
                self.reset_before_exit.fetch_add(1, Ordering::SeqCst);
            }
            self.inner.reset();
        }
    }

    let tmp = make_temp_dir("r3_pier_auto_eat");
    let clock = Arc::new(MockClock::new());
    let stop = Arc::new(StopSignal::new());
    let input = make_mock_input();
    let seg_calls = Arc::new(AtomicUsize::new(0));
    let z_seen = Arc::new(AtomicBool::new(false));
    let anim_frames = Arc::new(AtomicUsize::new(0));

    let inp_f = Arc::clone(&input);
    let seg_f = Arc::clone(&seg_calls);
    let z_f = Arc::clone(&z_seen);
    let anim_f = Arc::clone(&anim_frames);
    let frames = ReactiveFrameSource::new(
        Arc::clone(&clock),
        Arc::clone(&stop),
        Duration::from_millis(25),
        move |seq| {
            if inp_f.recorded().iter().any(|r| {
                matches!(r, RecordedInput::Action(InputAction::KeyDown(LogicalKey::QuickFood)))
            }) {
                z_f.store(true, Ordering::SeqCst);
            }
            let mut img = textured_coastal_scene(0, (seq as i32) * 28);
            if !z_f.load(Ordering::SeqCst) {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
                // Once pier bypass has activated (seg_calls >= 2), trigger low stamina!
                if seg_f.load(Ordering::SeqCst) >= 2 {
                    for y in 0..zero_tpl.height() {
                        for x in 0..zero_tpl.width() {
                            if zero_tpl.pixel(x, y).unwrap_or(0) > 128 {
                                img.set_pixel(
                                    HUNGER_ZERO_ROI.x + 12 + x,
                                    HUNGER_ZERO_ROI.y + 6 + y,
                                    [25, 130, 245],
                                );
                            }
                        }
                    }
                    for y in 0..z_tpl.height() {
                        for x in 0..z_tpl.width() {
                            if let Some(px) = z_tpl.pixel(x, y) {
                                img.set_pixel(1081 + x, 595 + y, px);
                            }
                        }
                    }
                    let food_rect = RefRect::new(1076, 560, 28, 28);
                    for y in food_rect.y..(food_rect.y + food_rect.h) {
                        for x in food_rect.x..(food_rect.x + food_rect.w) {
                            img.set_pixel(x, y, [40, 180, 230]);
                        }
                    }
                }
            } else if anim_f.fetch_add(1, Ordering::SeqCst) >= 2 {
                draw_tool_tab(&mut img);
                draw_white_rod_icon(&mut img, ROD_ACTION_ROI);
            }
            img
        },
    );
    let (ctx, _diag) = make_ctx(
        frames,
        Arc::clone(&input),
        Arc::clone(&stop),
        Arc::clone(&clock),
        tmp.0.clone(),
    );

    let seg_b = Arc::clone(&seg_calls);
    let mut backend = MockCoastalBackend {
        seg_fn: Box::new(move |_| {
            let n = seg_b.fetch_add(1, Ordering::SeqCst) + 1;
            if n <= 2 {
                blocking_seg.clone()
            } else {
                hysteresis_seg.clone()
            }
        }),
        // Fish present beside pier on every frame: must stay suppressed while bypass stays active!
        fish_fn: Box::new(|_, _| vec![make_fish(480.0, 360.0, 0.92, false)]),
        reticle_fn: Box::new(|_, _, _| ReticleClassification {
            label: ReticleClass::Solid,
            confidence: 0.95,
            probs: [0.01, 0.02, 0.95, 0.02],
        }),
    };

    let reset_before_exit = Arc::new(AtomicUsize::new(0));
    let dropped_after_eat = Arc::new(AtomicBool::new(false));
    let mut spy = SpyPierPolicy {
        inner: UnifiedPierBypassPolicy::default(),
        reset_before_exit: Arc::clone(&reset_before_exit),
        seg_calls: Arc::clone(&seg_calls),
        dropped_after_eat: Arc::clone(&dropped_after_eat),
        z_seen: Arc::clone(&z_seen),
    };

    let cfg = CoastalFishingConfig {
        no_catch_timeout_min: 5,
        auto_eat: true,
        ..CoastalFishingConfig::default()
    };
    let mut rt_cfg = CoastalRuntimeConfig::from_coastal_config(&cfg);
    rt_cfg.pitch.steps = 1;
    rt_cfg.pitch.step_delay_ms = 0;
    rt_cfg.pitch.settle_ms = 0;
    rt_cfg.light_pitch.steps = 1;
    rt_cfg.light_pitch.step_delay_ms = 0;
    rt_cfg.light_pitch.settle_ms = 0;
    rt_cfg.auto_eat.poll_interval_ms = 40;
    rt_cfg.auto_eat.pre_eat_settle_ms = 20;
    rt_cfg.max_patrol_ticks = Some(4);
    rt_cfg.save_safety_diagnostics = false;

    let summary = run_coastal_fishing_with_policy(
        &cfg,
        &ctx,
        &mut backend,
        &mut spy,
        CalibrationStore::memory_only(),
        &rt_cfg,
    )
    .expect("R3: auto_eat during active pier bypass must recover without dropping hysteresis");

    assert_eq!(summary.core.stats.auto_eats, 1);
    assert!(
        !dropped_after_eat.load(Ordering::SeqCst),
        "R3: pier bypass hysteresis MUST remain active immediately after auto_eat recovery"
    );
    assert_eq!(
        reset_before_exit.load(Ordering::SeqCst),
        1,
        "R3: obstacle_policy.reset() must ONLY run on lifecycle exit guard, NEVER during auto_eat"
    );
    assert!(
        summary.pier_bypass_ticks >= 3,
        "expected continuous bypass ticks before and after auto_eat, got {}",
        summary.pier_bypass_ticks
    );
    assert_eq!(
        summary.core.stats.casts, 0,
        "R3: fish casting must remain suppressed throughout active pier bypass after auto_eat"
    );
    assert_eq!(recorded_left_mouse_down_count(&input.recorded()), 0);
    assert!(input.held_inputs().is_empty());
    assert_walk_only_no_right_sprint_and_zero_move_abs(&input.recorded());
}
