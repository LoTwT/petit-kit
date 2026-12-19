//! `ort` ONNX model pool for pond fishing (`inland_seg`, `fish_det`, `reticle_cls`).
//!
//! Enforces Invariant 4:
//! - Loaded & warmed up once on pond task startup (never loaded for cooking);
//! - Explicit intra-op & inter-op thread caps so inference does not starve the game CPU;
//! - Loads weights via `commit_from_memory` so non-ASCII Windows paths work reliably.

use ort::environment::Environment;
use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VisionError {
    #[error("model file missing: {0}")]
    ModelMissing(PathBuf),
    #[error("failed to read model {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("ort error ({model}): {message}")]
    Ort { model: &'static str, message: String },
    #[error("DirectML requested, but petit-engine was built without `--features directml`")]
    DirectMlNotCompiled,
}

/// Initialize and return an ONNX Runtime `Environment`.
///
/// If `dylib_path` is provided (when dynamically loading), loads that specific `.dll`/`.dylib`/`.so`;
/// otherwise `ort` reads `ORT_DYLIB_PATH` or looks beside the executable.
pub fn create_ort_environment(dylib_path: Option<&Path>) -> Result<Environment, VisionError> {
    let builder = if let Some(path) = dylib_path {
        if !path.is_file() {
            return Err(VisionError::ModelMissing(path.to_path_buf()));
        }
        #[cfg(not(feature = "ort-download"))]
        {
            ort::init_from(path).map_err(|e| VisionError::Ort {
                model: "ort_init",
                message: format!("failed to load {}: {e}", path.display()),
            })?
        }
        #[cfg(feature = "ort-download")]
        {
            ort::init()
        }
    } else {
        ort::init()
    };

    builder.build().map_err(|e| VisionError::Ort {
        model: "ort_init",
        message: format!("failed to build ORT environment: {e}"),
    })
}

/// Static specification of one of the 3 reusable ONNX weights.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub name: &'static str,
    pub rel_path: &'static str,
    pub input_h: usize,
    pub input_w: usize,
}

pub const INLAND_SEG_SPEC: ModelSpec = ModelSpec {
    name: "inland_seg",
    rel_path: "inland/inland_seg.onnx",
    input_h: 288,
    input_w: 480,
};

pub const FISH_DET_SPEC: ModelSpec = ModelSpec {
    name: "fish_det",
    rel_path: "fish/fish_det.onnx",
    input_h: 384,
    input_w: 640,
};

pub const RETICLE_CLS_SPEC: ModelSpec = ModelSpec {
    name: "reticle_cls",
    rel_path: "coastal/reticle_cls.onnx",
    input_h: 96,
    input_w: 96,
};

pub const ALL_POND_MODELS: [ModelSpec; 3] = [INLAND_SEG_SPEC, FISH_DET_SPEC, RETICLE_CLS_SPEC];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OrtPoolConfig {
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub use_directml: bool,
}

impl Default for OrtPoolConfig {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            inter_threads: 1,
            use_directml: false,
        }
    }
}

/// Summary statistics for a single model or combined patrol pass benchmark.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkStats {
    pub label: String,
    pub ep: String,
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub load_ms: f64,
    pub warmup_ms: f64,
    pub iters: usize,
    pub min_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub output_shapes: Vec<Vec<i64>>,
}

/// One loaded and warmed-up ONNX model session.
pub struct LoadedModel {
    pub spec: ModelSpec,
    pub session: Session,
    pub load_time: Duration,
    pub warmup_time: Duration,
    pub output_shapes: Vec<Vec<i64>>,
}

impl LoadedModel {
    pub fn load_and_warmup(
        env: &Environment,
        model_dir: &Path,
        spec: ModelSpec,
        cfg: OrtPoolConfig,
        warmup_runs: usize,
    ) -> Result<Self, VisionError> {
        let full_path = model_dir.join(spec.rel_path);
        if !full_path.is_file() {
            return Err(VisionError::ModelMissing(full_path));
        }
        let bytes = fs::read(&full_path).map_err(|source| VisionError::Io {
            path: full_path.clone(),
            source,
        })?;

        let t_load = Instant::now();
        let mut builder = Session::builder(env)
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?
            .with_intra_threads(cfg.intra_threads.max(1))
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?
            .with_inter_threads(cfg.inter_threads.max(1))
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?;

        if cfg.use_directml {
            #[cfg(feature = "directml")]
            {
                let dml = ort::ep::DirectML::default().build();
                builder = builder
                    .with_execution_providers([dml])
                    .map_err(|e| VisionError::Ort {
                        model: spec.name,
                        message: format!("register DirectML EP: {e}"),
                    })?;
            }
            #[cfg(not(feature = "directml"))]
            {
                return Err(VisionError::DirectMlNotCompiled);
            }
        }

        let mut session = builder
            .commit_from_memory(&bytes)
            .map_err(|e| VisionError::Ort {
                model: spec.name,
                message: e.to_string(),
            })?;
        let load_time = t_load.elapsed();

        let dummy = vec![0.5f32; 3 * spec.input_h * spec.input_w];
        let shape = [1usize, 3, spec.input_h, spec.input_w];
        let mut output_shapes = Vec::new();
        let t_warm = Instant::now();
        for run_idx in 0..warmup_runs.max(1) {
            let input_ref = TensorRef::from_array_view((shape, dummy.as_slice())).map_err(|e| {
                VisionError::Ort {
                    model: spec.name,
                    message: e.to_string(),
                }
            })?;
            let outputs = session
                .run(ort::inputs![input_ref])
                .map_err(|e| VisionError::Ort {
                    model: spec.name,
                    message: e.to_string(),
                })?;
            if run_idx == 0 {
                for (_, val) in outputs.iter() {
                    if let Some(sh) = val.dtype().tensor_shape() {
                        output_shapes.push(sh.iter().copied().collect());
                    }
                }
            }
        }
        let warmup_time = t_warm.elapsed();

        Ok(Self {
            spec,
            session,
            load_time,
            warmup_time,
            output_shapes,
        })
    }

    /// Execute one forward pass on a pre-formatted NCHW `f32` slice (`1 × 3 × H × W`).
    pub fn run_nchw_f32(&mut self, data: &[f32]) -> Result<Duration, VisionError> {
        let shape = [1usize, 3, self.spec.input_h, self.spec.input_w];
        let input_ref =
            TensorRef::from_array_view((shape, data)).map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        let t0 = Instant::now();
        let _outputs = self
            .session
            .run(ort::inputs![input_ref])
            .map_err(|e| VisionError::Ort {
                model: self.spec.name,
                message: e.to_string(),
            })?;
        Ok(t0.elapsed())
    }
}

/// Pond fishing ONNX model pool owning all 3 pre-warmed sessions.
pub struct PondModelPool {
    pub inland_seg: LoadedModel,
    pub fish_det: LoadedModel,
    pub reticle_cls: LoadedModel,
    pub config: OrtPoolConfig,
}

impl PondModelPool {
    pub fn load(
        env: &Environment,
        model_dir: &Path,
        config: OrtPoolConfig,
        warmup_runs: usize,
    ) -> Result<Self, VisionError> {
        let inland_seg =
            LoadedModel::load_and_warmup(env, model_dir, INLAND_SEG_SPEC, config, warmup_runs)?;
        let fish_det =
            LoadedModel::load_and_warmup(env, model_dir, FISH_DET_SPEC, config, warmup_runs)?;
        let reticle_cls =
            LoadedModel::load_and_warmup(env, model_dir, RETICLE_CLS_SPEC, config, warmup_runs)?;
        Ok(Self {
            inland_seg,
            fish_det,
            reticle_cls,
            config,
        })
    }
}

/// Compute latency percentiles in milliseconds from raw sample durations.
pub fn summarize_latencies(
    label: String,
    cfg: OrtPoolConfig,
    load_time: Duration,
    warmup_time: Duration,
    samples: &[Duration],
    output_shapes: Vec<Vec<i64>>,
) -> BenchmarkStats {
    let mut ms: Vec<f64> = samples
        .iter()
        .map(|d| d.as_secs_f64() * 1000.0)
        .collect();
    ms.sort_by(|a, b| a.total_cmp(b));
    let n = ms.len();
    let pct = |p: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let idx = ((n as f64 - 1.0) * p).round() as usize;
        ms[idx.min(n - 1)]
    };
    let mean_ms = if n == 0 {
        0.0
    } else {
        ms.iter().sum::<f64>() / n as f64
    };
    BenchmarkStats {
        label,
        ep: if cfg.use_directml {
            "DirectML".into()
        } else {
            "CPU".into()
        },
        intra_threads: cfg.intra_threads,
        inter_threads: cfg.inter_threads,
        load_ms: load_time.as_secs_f64() * 1000.0,
        warmup_ms: warmup_time.as_secs_f64() * 1000.0,
        iters: n,
        min_ms: ms.first().copied().unwrap_or(0.0),
        mean_ms,
        p50_ms: pct(0.50),
        p95_ms: pct(0.95),
        p99_ms: pct(0.99),
        max_ms: ms.last().copied().unwrap_or(0.0),
        output_shapes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_summary_computes_percentiles() {
        let samples: Vec<Duration> = (1..=100).map(Duration::from_millis).collect();
        let stats = summarize_latencies(
            "test".into(),
            OrtPoolConfig::default(),
            Duration::from_millis(10),
            Duration::from_millis(20),
            &samples,
            vec![],
        );
        assert_eq!(stats.iters, 100);
        assert!((stats.min_ms - 1.0).abs() < 1e-6);
        assert!((stats.max_ms - 100.0).abs() < 1e-6);
        assert!((stats.p50_ms - 50.0).abs() <= 1.0);
        assert!((stats.p95_ms - 95.0).abs() <= 1.0);
    }
}
