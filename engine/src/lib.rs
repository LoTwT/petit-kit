//! Core single-process automation engine for 《星布谷地》(Petit Planet).
//!
//! Organized into 5 strict logical modules:
//! - `platform`: Windows WGC 8-bit capture, DisplayConfig HDR check, SendInput controller, focus/hotkey hooks, and offline replay.
//! - `runtime`: Single-task mutual exclusion, intent authorization, bounded log ring, UID-masked diagnostics.
//! - `vision`: Stateless CV helpers and `ort` ONNX model pool (startup warmup, thread limits, per-frame reuse).
//! - `game`: Thin 《星布谷地》 contract (16:9 1280x720 coordinate newtypes, logical keys, UID/HUD masks).
//! - `tasks`: Strongly-typed task configs and state machines (`cooking`, `pond`).

pub mod game;
pub mod platform;
pub mod runtime;
pub mod tasks;
pub mod vision;
