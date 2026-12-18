//! Pure cross-platform WGC client-area crop & DisplayConfig parsing helpers.
//!
//! Adapted from MaaPetit's battle-tested client-crop & Win11 24H2 HDR/ACM parsing
//! logic, stripped of HDR tonemapping (v1 uses SDR WGC 8-bit + HDR fail-fast).

/// Maximum DPI/DWM coordinate rounding tolerance in pixels.
pub const CROP_ROUNDING_TOLERANCE_PX: i64 = 2;

/// Default fallback SDR white level in nits (ITU-R BT.2408).
pub const DEFAULT_SDR_WHITE_NITS: f32 = 203.0;

/// Exact client-area crop rectangle inside a WGC window capture texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientCrop {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

fn compute_client_crop_tolerant(
    frame_rect: [i32; 4],
    client_origin: [i32; 2],
    client_size: [i32; 2],
    tex_size: [u32; 2],
    tol_px: i64,
) -> Option<ClientCrop> {
    let [tex_w, tex_h] = tex_size;
    let [cli_w, cli_h] = client_size;
    if tex_w == 0 || tex_h == 0 || cli_w <= 0 || cli_h <= 0 {
        return None;
    }
    let [fl, ft, fr, fb] = frame_rect;
    if fr <= fl || fb <= ft {
        return None;
    }
    let rel_left = i64::from(client_origin[0]) - i64::from(fl);
    let rel_top = i64::from(client_origin[1]) - i64::from(ft);
    if rel_left < -tol_px || rel_top < -tol_px {
        return None;
    }
    let left = u32::try_from(rel_left.max(0)).ok()?;
    let top = u32::try_from(rel_top.max(0)).ok()?;
    if left >= tex_w || top >= tex_h {
        return None;
    }
    let raw_right = i64::from(left) + i64::from(cli_w);
    let raw_bottom = i64::from(top) + i64::from(cli_h);
    if raw_right - i64::from(tex_w) > tol_px || raw_bottom - i64::from(tex_h) > tol_px {
        return None;
    }
    let width = u32::try_from(cli_w).ok()?.min(tex_w - left);
    let height = u32::try_from(cli_h).ok()?.min(tex_h - top);
    if width == 0 || height == 0 {
        return None;
    }
    Some(ClientCrop {
        left,
        top,
        width,
        height,
    })
}

/// Pick the best outer frame (`DWMWA_EXTENDED_FRAME_BOUNDS` vs `GetWindowRect`) matching WGC
/// `ContentSize` and compute a DPI-tolerant client crop rectangle.
pub fn compute_client_crop_best(
    dwm_rect: Option<[i32; 4]>,
    window_rect: Option<[i32; 4]>,
    client_origin: [i32; 2],
    client_size: [i32; 2],
    tex_size: [u32; 2],
) -> Option<ClientCrop> {
    let dist = |r: [i32; 4]| -> i64 {
        let rw = i64::from(r[2]) - i64::from(r[0]);
        let rh = i64::from(r[3]) - i64::from(r[1]);
        (rw - i64::from(tex_size[0])).abs() + (rh - i64::from(tex_size[1])).abs()
    };
    let ordered: [Option<[i32; 4]>; 2] = match (dwm_rect, window_rect) {
        (Some(d), Some(w)) if dist(w) < dist(d) => [Some(w), Some(d)],
        (d, w) => [d, w],
    };
    ordered.into_iter().flatten().find_map(|rect| {
        compute_client_crop_tolerant(
            rect,
            client_origin,
            client_size,
            tex_size,
            CROP_ROUNDING_TOLERANCE_PX,
        )
    })
}

/// Strip Alpha from a D3D11 `BGRA8` staging surface (respecting `row_pitch`) into tightly-packed BGR24.
pub fn strip_bgra_to_bgr(
    src: &[u8],
    row_pitch: usize,
    width: usize,
    height: usize,
    dst: &mut Vec<u8>,
) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let Some(min_row_bytes) = width.checked_mul(4) else {
        return false;
    };
    if row_pitch < min_row_bytes {
        return false;
    }
    let Some(required_src) = (height - 1)
        .checked_mul(row_pitch)
        .and_then(|v| v.checked_add(min_row_bytes))
    else {
        return false;
    };
    if src.len() < required_src {
        return false;
    }
    let Some(out_len) = width.checked_mul(height).and_then(|v| v.checked_mul(3)) else {
        return false;
    };
    dst.clear();
    dst.reserve(out_len);
    for y in 0..height {
        let row_start = y * row_pitch;
        let row = &src[row_start..row_start + min_row_bytes];
        for px in row.chunks_exact(4) {
            dst.push(px[0]);
            dst.push(px[1]);
            dst.push(px[2]);
        }
    }
    debug_assert_eq!(dst.len(), out_len);
    true
}

/// Parse Win11 24H2 `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2.activeColorMode`.
/// Returns `(is_hdr, is_acm_only)`: `2` = true HDR, `1` = Win11 SDR ACM (not HDR), else SDR.
pub fn parse_advanced_color_info_2(active_color_mode: i32) -> (bool, bool) {
    match active_color_mode {
        2 => (true, false),
        1 => (false, true),
        _ => (false, false),
    }
}

/// Parse legacy `DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO.value` bitflags.
pub fn parse_advanced_color_info_v1(flags: u32) -> bool {
    let enabled = (flags & (1 << 1)) != 0;
    let force_disabled = (flags & (1 << 3)) != 0;
    enabled && !force_disabled
}

/// Convert `DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel` raw value (`1000 = 80 nit`) to nits.
pub fn sdr_white_level_to_nits(raw: u32) -> f32 {
    if raw == 0 {
        return DEFAULT_SDR_WHITE_NITS;
    }
    (raw as f32 * 0.08).clamp(80.0, 1000.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_crop_best_handles_invisible_dwm_border_and_dpi_rounding() {
        let win_rc = Some([93, 50, 1387, 799]);
        let dwm_rc = Some([100, 50, 1380, 792]);
        assert_eq!(
            compute_client_crop_best(dwm_rc, win_rc, [100, 72], [1280, 720], [1294, 749]),
            Some(ClientCrop {
                left: 7,
                top: 22,
                width: 1280,
                height: 720,
            })
        );
        assert_eq!(
            compute_client_crop_best(dwm_rc, win_rc, [100, 72], [1280, 720], [1280, 742]),
            Some(ClientCrop {
                left: 0,
                top: 22,
                width: 1280,
                height: 720,
            })
        );
    }

    #[test]
    fn strip_bgra_respects_row_pitch() {
        let mut src = vec![0xEEu8; 16 + 8];
        src[0..8].copy_from_slice(&[1, 2, 3, 255, 4, 5, 6, 255]);
        src[16..24].copy_from_slice(&[7, 8, 9, 255, 10, 11, 12, 255]);
        let mut dst = Vec::new();
        assert!(strip_bgra_to_bgr(&src, 16, 2, 2, &mut dst));
        assert_eq!(dst, vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert!(!strip_bgra_to_bgr(&src[..23], 16, 2, 2, &mut dst));
    }

    #[test]
    fn display_config_hdr_excludes_acm() {
        assert_eq!(parse_advanced_color_info_2(0), (false, false));
        assert_eq!(parse_advanced_color_info_2(1), (false, true));
        assert_eq!(parse_advanced_color_info_2(2), (true, false));
        assert!(parse_advanced_color_info_v1(0b0011));
        assert!(!parse_advanced_color_info_v1(0b1011));
    }
}
