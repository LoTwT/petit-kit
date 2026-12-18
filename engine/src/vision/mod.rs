//! Vision & ONNX inference layer.
//!
//! - Stateless CV primitives (pure Rust + optional OpenCV binding in Stage 1/2)
//! - `ort` ONNX model pool: startup warmup, explicit thread caps, per-frame mask reuse.
//!   Cooking tasks do NOT load any ONNX models.

pub mod onnx_pool;
pub mod probe_metrics;
