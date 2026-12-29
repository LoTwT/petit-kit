//! Thin 《星布谷地》(Petit Planet) domain contract.
//!
//! Strictly locked to 16:9 client area with canonical reference resolution 1280×720.
//! This layer NEVER executes side effects (no auto-eating, no reconnects, no input).

use serde::{Deserialize, Serialize};

/// Canonical 16:9 reference dimensions used across templates, ROIs, and UI coordinates.
pub const REF_WIDTH: u32 = 1280;
pub const REF_HEIGHT: u32 = 720;

/// Maximum pixel discrepancy allowed when validating 16:9 aspect ratio (`|w * 9 - h * 16|`).
/// Accounts for minor DPI rounding (1–2 px) on Windows DesktopTwin virtual displays.
pub const ASPECT_16_9_TOLERANCE: i64 = 32;

/// Bottom-right player UID mask in canonical 1280×720 coordinates.
/// Slightly wider/taller than MaaPetit's `[1140, 700, 140, 20]` to absorb minor font/DPI jitter
/// while staying strictly inside the bottom-right HUD corner.
pub const UID_MASK_REF_RECT: RefRect = RefRect {
    x: 1120,
    y: 692,
    w: 160,
    h: 28,
};

/// A point in canonical 1280×720 16:9 reference coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefPoint {
    pub x: u32,
    pub y: u32,
}

/// A rectangle in canonical 1280×720 16:9 reference coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// A point in actual client-area physical pixels (`0..client_w`, `0..client_h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientPoint {
    pub x: i32,
    pub y: i32,
}

/// A rectangle in actual client-area physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClientRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl RefPoint {
    pub const fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    /// Map canonical 1280×720 coordinates into actual 16:9 client physical pixels,
    /// clamped to `0..client_w-1` and `0..client_h-1` so edge coordinates like `(1280, 720)` never overshoot.
    pub fn to_client(self, client_w: u32, client_h: u32) -> ClientPoint {
        if client_w == 0 || client_h == 0 {
            return ClientPoint { x: 0, y: 0 };
        }
        let max_x = i64::from(client_w - 1);
        let max_y = i64::from(client_h - 1);
        let x = ((u64::from(self.x) * u64::from(client_w) + u64::from(REF_WIDTH / 2))
            / u64::from(REF_WIDTH)) as i64;
        let y = ((u64::from(self.y) * u64::from(client_h) + u64::from(REF_HEIGHT / 2))
            / u64::from(REF_HEIGHT)) as i64;
        ClientPoint {
            x: x.clamp(0, max_x) as i32,
            y: y.clamp(0, max_y) as i32,
        }
    }
}

impl RefRect {
    pub const fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    /// Map canonical 1280×720 rectangle into actual 16:9 client pixels, clamped to frame bounds.
    pub fn to_client(self, client_w: u32, client_h: u32) -> ClientRect {
        let scale_x = |v: u32| -> u32 {
            ((u64::from(v) * u64::from(client_w) + u64::from(REF_WIDTH / 2))
                / u64::from(REF_WIDTH)) as u32
        };
        let scale_y = |v: u32| -> u32 {
            ((u64::from(v) * u64::from(client_h) + u64::from(REF_HEIGHT / 2))
                / u64::from(REF_HEIGHT)) as u32
        };
        let left = scale_x(self.x).min(client_w);
        let top = scale_y(self.y).min(client_h);
        let right = scale_x(self.x.saturating_add(self.w)).min(client_w);
        let bottom = scale_y(self.y.saturating_add(self.h)).min(client_h);
        ClientRect {
            x: left,
            y: top,
            w: right.saturating_sub(left),
            h: bottom.saturating_sub(top),
        }
    }
}

/// Validate that a client area is strictly 16:9 within DPI rounding tolerance.
pub fn is_valid_16_9(width: u32, height: u32) -> bool {
    if width < 320 || height < 180 {
        return false;
    }
    let lhs = i64::from(width) * 9;
    let rhs = i64::from(height) * 16;
    (lhs - rhs).abs() <= ASPECT_16_9_TOLERANCE
}

/// Compute the UID redaction rectangle anchored to the bottom-right corner of a frame.
pub fn uid_mask_rect(frame_w: u32, frame_h: u32) -> ClientRect {
    UID_MASK_REF_RECT.to_client(frame_w, frame_h)
}

/// Black out the bottom-right player UID region in an in-place tightly-packed BGR24 buffer.
/// Every persisted diagnostic or probe screenshot MUST pass through this function.
pub fn mask_uid_bgr24(bgr: &mut [u8], width: u32, height: u32) -> ClientRect {
    let rect = uid_mask_rect(width, height);
    let stride = (width as usize).saturating_mul(3);
    if bgr.len() < stride.saturating_mul(height as usize) {
        return rect;
    }
    for y in rect.y..(rect.y + rect.h).min(height) {
        let row_start = (y as usize) * stride;
        let x0 = (rect.x as usize) * 3;
        let x1 = ((rect.x + rect.w).min(width) as usize) * 3;
        if row_start + x1 <= bgr.len() {
            bgr[row_start + x0..row_start + x1].fill(0);
        }
    }
    rect
}

/// Logical keybindings for 《星布谷地》.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicalKey {
    MoveForward,  // W
    MoveBackward, // S
    MoveLeft,     // A
    MoveRight,    // D
    Interact,     // F
    Cancel,       // Esc
    Sprint,       // Shift
    ToolWheel,    // Tab
    QuickFood,    // Z
}

impl LogicalKey {
    /// Complete whitelist of all logical keys that the engine may ever press or emergency-release.
    pub const ALL: [LogicalKey; 9] = [
        Self::MoveForward,
        Self::MoveBackward,
        Self::MoveLeft,
        Self::MoveRight,
        Self::Interact,
        Self::Cancel,
        Self::Sprint,
        Self::ToolWheel,
        Self::QuickFood,
    ];

    /// Default Windows Virtual-Key code (`VK_*`).
    pub const fn default_vk(self) -> u16 {
        match self {
            Self::MoveForward => 0x57,  // 'W'
            Self::MoveBackward => 0x53, // 'S'
            Self::MoveLeft => 0x41,     // 'A'
            Self::MoveRight => 0x44,    // 'D'
            Self::Interact => 0x46,     // 'F'
            Self::Cancel => 0x1B,       // VK_ESCAPE
            Self::Sprint => 0xA0,       // VK_LSHIFT
            Self::ToolWheel => 0x09,    // VK_TAB
            Self::QuickFood => 0x5A,    // 'Z'
        }
    }
}

/// Match standard 《星布谷地》 game window class and title.
pub fn is_petit_planet_window(class_name: &str, title: &str) -> bool {
    let class_ok = matches!(class_name, "UnityWndClass" | "UnrealWindow");
    if !class_ok {
        return false;
    }
    let normalized = title.trim().to_ascii_lowercase();
    title.trim() == "星布谷地"
        || normalized == "petit planet"
        || normalized == "petitplanet"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_ratio_validation_enforces_16_9() {
        assert!(is_valid_16_9(1280, 720));
        assert!(is_valid_16_9(1920, 1080));
        assert!(is_valid_16_9(2560, 1440));
        assert!(is_valid_16_9(1601, 900)); // 1px DPI rounding
        assert!(!is_valid_16_9(1920, 1200)); // 16:10 rejected
        assert!(!is_valid_16_9(2560, 1080)); // 21:9 rejected
        assert!(!is_valid_16_9(0, 0));
    }

    #[test]
    fn ref_point_scales_accurately() {
        assert_eq!(
            RefPoint::new(640, 360).to_client(1920, 1080),
            ClientPoint { x: 960, y: 540 }
        );
        assert_eq!(
            RefPoint::new(1280, 720).to_client(1280, 720),
            ClientPoint { x: 1279, y: 719 }
        );
        assert_eq!(
            RefPoint::new(1280, 720).to_client(1920, 1080),
            ClientPoint { x: 1919, y: 1079 }
        );
        assert_eq!(
            RefPoint::new(0, 0).to_client(1920, 1080),
            ClientPoint { x: 0, y: 0 }
        );
        assert_eq!(
            RefPoint::new(1280, 720).to_client(0, 0),
            ClientPoint { x: 0, y: 0 }
        );
    }

    #[test]
    fn mask_uid_zeroes_bottom_right_only() {
        let (w, h) = (1280u32, 720u32);
        let mut buf = vec![200u8; (w * h * 3) as usize];
        let rect = mask_uid_bgr24(&mut buf, w, h);
        assert_eq!(rect, ClientRect { x: 1120, y: 692, w: 160, h: 28 });
        // Top-left untouched
        assert_eq!(&buf[0..3], &[200, 200, 200]);
        // Bottom-right corner masked to black
        let last_px = ((h - 1) * w + (w - 1)) as usize * 3;
        assert_eq!(&buf[last_px..last_px + 3], &[0, 0, 0]);
    }

    #[test]
    fn window_matcher_identifies_game_only() {
        assert!(is_petit_planet_window("UnityWndClass", "星布谷地"));
        assert!(is_petit_planet_window("UnityWndClass", "Petit Planet"));
        assert!(is_petit_planet_window("UnrealWindow", "PetitPlanet"));
        assert!(!is_petit_planet_window("CabinetWClass", "星布谷地"));
        assert!(!is_petit_planet_window("UnityWndClass", "OtherGame"));
    }

    #[test]
    fn tool_wheel_maps_to_vk_tab_and_is_in_whitelist() {
        assert_eq!(LogicalKey::ToolWheel.default_vk(), 0x09);
        assert!(LogicalKey::ALL.contains(&LogicalKey::ToolWheel));
    }

    #[test]
    fn quick_food_maps_to_vk_z_and_is_in_9_key_whitelist() {
        assert_eq!(LogicalKey::ALL.len(), 9);
        assert_eq!(LogicalKey::QuickFood.default_vk(), 0x5A);
        assert!(LogicalKey::ALL.contains(&LogicalKey::QuickFood));
    }
}
