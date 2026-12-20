//! Vision & ONNX inference layer.
//!
//! - `cv`: Pure Rust stateless CV primitives (720p normalization + per-frame lazy cache,
//!   ROI cropping, OpenCV-compatible BGR->HSV & wrap-around hue masking, ZNCC template matching,
//!   safe diagnostic box drawing, and ONNX NCHW RGB f32 preprocessing). Zero OpenCV dependency.
//! - `ops`: Pure Rust Stage 2 fishing CV operators (OpenCV 4.10-aligned `INTER_NEAREST` scaling,
//!   8U CIELAB conversion, exact elliptical/rectangular morphology, Chamfer L2 3×3/5×5 distance
//!   transforms, 8-connected components, `rustfft` 2D Hann phase correlation, deterministic Hough
//!   line segment extraction, class-agnostic NMS, integral-image box blur, and numerically stable
//!   softmax). Zero OpenCV / C binding dependency.
//! - `onnx_pool`: `ort` ONNX model pool (startup warmup, explicit thread caps, per-frame reuse).
//!   Cooking tasks do NOT load any ONNX models.
//! - `probe_metrics`: Objective Stage 0 image telemetry metrics.

pub mod cv;
pub mod onnx_pool;
pub mod ops;
pub mod probe_metrics;

use std::path::PathBuf;
use thiserror::Error;

/// Unified error type for CV primitives and ONNX Runtime model execution.
#[derive(Debug, Error)]
pub enum VisionError {
    #[error("model file missing: {0}")]
    ModelMissing(PathBuf),
    #[error("failed to read file {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("ort error ({model}): {message}")]
    Ort { model: &'static str, message: String },
    #[error("DirectML requested, but petit-engine was built without `--features directml`")]
    DirectMlNotCompiled,
    #[error("invalid image buffer: {0}")]
    InvalidImage(String),
    #[error("invalid or empty ROI: {0}")]
    InvalidRoi(String),
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    #[error("template ({template_w}x{template_h}) is larger than ROI ({roi_w}x{roi_h})")]
    TemplateTooLarge {
        template_w: u32,
        template_h: u32,
        roi_w: u32,
        roi_h: u32,
    },
    #[error("failed to decode image {path}: {message}")]
    ImageDecode { path: PathBuf, message: String },
}
