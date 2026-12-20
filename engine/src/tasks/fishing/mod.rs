//! Stage 2 shared fishing vision & ONNX AI pre/post-processing layer (`16:9` / `1280×720`).
//!
//! Strictly zero OS input side effects, zero fishing control loop, zero OpenCV, and zero OCR.
//! - `ai`: Pure-Rust pre/post-processing for the 4 ONNX models (`inland_seg`, `coastal_seg`,
//!   `fish_det`, `reticle_cls`), with decoupled pure decoders testable without `.onnx` weights.
//! - `vision`: Embedded 14-template `FishingVision`, `DialogueDetector`, `StaminaVision`,
//!   camera-aligned `ReelBackgroundModel`, `RoundLineLock`, and unified `FishingFrameReport`.

pub mod ai;
pub mod vision;

#[cfg(test)]
mod tests;
