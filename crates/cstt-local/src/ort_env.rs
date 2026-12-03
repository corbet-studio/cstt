// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! ONNX Runtime: one execution provider per [`Accelerator`], each behind the
//! Cargo feature that compiles it in, and the loading of sessions on one of
//! them. This file holds every provider-specific line (the provider table is
//! the one of `cmbd-local`).

use crate::device::Accelerator;
#[allow(unused_imports)] // needed by the provider features
use ort::ep::ExecutionProvider;
use ort::ep::ExecutionProviderDispatch;
use ort::session::{Session, builder::GraphOptimizationLevel};
use std::path::Path;
use std::sync::OnceLock;

static ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

/// ONNX Runtime allows one environment per process; cstt creates it on first
/// use. An application that creates its own `ort` environment first must do
/// so before opening a cstt model and gets an error here.
pub(crate) fn env() -> Result<&'static ort::environment::Environment, String> {
    ENV.get_or_init(|| {
        ort::environment::init()
            .with_name("cstt")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// The execution providers that make up `a`, or `None` when this build was
/// compiled without them. The CPU has none: it is the runtime's default.
fn providers(a: Accelerator) -> Option<Vec<ExecutionProviderDispatch>> {
    // Every provider is registered with `error_on_failure`: a provider that
    // cannot start is an error here, not a silent run on the CPU.
    match a {
        Accelerator::Cpu => Some(vec![]),
        #[cfg(feature = "webgpu")]
        Accelerator::WebGpu => Some(vec![ort::ep::WebGPU::default().build().error_on_failure()]),
        #[cfg(feature = "cuda")]
        Accelerator::Cuda => Some(vec![ort::ep::CUDA::default().build().error_on_failure()]),
        #[cfg(feature = "tensorrt")]
        Accelerator::TensorRt => Some(vec![
            ort::ep::TensorRT::default().build().error_on_failure(),
            ort::ep::CUDA::default().build(),
        ]),
        #[cfg(feature = "directml")]
        Accelerator::DirectMl => Some(vec![
            ort::ep::DirectML::default()
                .with_device_filter(ort::ep::directml::DeviceFilter::Gpu)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "directml")]
        Accelerator::DirectMlNpu => Some(vec![
            ort::ep::DirectML::default()
                .with_device_filter(ort::ep::directml::DeviceFilter::Npu)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "coreml")]
        Accelerator::CoreMl => Some(vec![
            ort::ep::CoreML::default()
                .with_compute_units(ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine)
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoNpu => Some(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("NPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoGpu => Some(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("GPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoCpu => Some(vec![
            ort::ep::OpenVINO::default()
                .with_device_type("CPU")
                .build()
                .error_on_failure(),
        ]),
        #[cfg(feature = "migraphx")]
        Accelerator::MiGraphX => Some(vec![
            ort::ep::MIGraphX::default().build().error_on_failure(),
        ]),
        #[cfg(feature = "qnn")]
        Accelerator::Qnn => Some(vec![
            ort::ep::QNN::default()
                .with_backend_path(if cfg!(windows) {
                    "QnnHtp.dll"
                } else {
                    "libQnnHtp.so"
                })
                .build()
                .error_on_failure(),
        ]),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Whether the loaded ONNX Runtime was built with the provider `a` needs.
fn runtime_has(a: Accelerator) -> bool {
    match a {
        Accelerator::Cpu => true,
        #[cfg(feature = "webgpu")]
        Accelerator::WebGpu => ort::ep::WebGPU::is_available().unwrap_or(false),
        #[cfg(feature = "cuda")]
        Accelerator::Cuda => ort::ep::CUDA::is_available().unwrap_or(false),
        #[cfg(feature = "tensorrt")]
        Accelerator::TensorRt => ort::ep::TensorRT::is_available().unwrap_or(false),
        #[cfg(feature = "directml")]
        Accelerator::DirectMl | Accelerator::DirectMlNpu => {
            ort::ep::DirectML::is_available().unwrap_or(false)
        }
        #[cfg(feature = "coreml")]
        Accelerator::CoreMl => ort::ep::CoreML::is_available().unwrap_or(false),
        #[cfg(feature = "openvino")]
        Accelerator::OpenVinoNpu | Accelerator::OpenVinoGpu | Accelerator::OpenVinoCpu => {
            ort::ep::OpenVINO::is_available().unwrap_or(false)
        }
        #[cfg(feature = "migraphx")]
        Accelerator::MiGraphX => ort::ep::MIGraphX::is_available().unwrap_or(false),
        #[cfg(feature = "qnn")]
        Accelerator::Qnn => ort::ep::QNN::is_available().unwrap_or(false),
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Whether this build can drive `a` at all: its feature compiled in and the
/// loaded runtime has the provider. Never panics (a runtime that fails to
/// load is "not available").
pub(crate) fn compiled(a: Accelerator) -> bool {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    if providers(a).is_none() {
        return false;
    }
    catch_unwind(AssertUnwindSafe(|| env().is_ok() && runtime_has(a))).unwrap_or(false)
}

/// How sessions are created on one accelerator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Loader {
    pub accelerator: Accelerator,
    /// Intra-op threads; 0 lets the runtime decide.
    pub threads: usize,
}

impl Loader {
    pub fn load(&self, path: &Path) -> Result<Session, String> {
        let a = self.accelerator;
        let eps = providers(a).ok_or_else(|| format!("{a} is not compiled into this build"))?;
        let env = env()?;
        let mut b = Session::builder(env).map_err(crate::tensors::err)?;
        b = b
            .with_optimization_level(if a == Accelerator::Cpu {
                GraphOptimizationLevel::Level3
            } else {
                GraphOptimizationLevel::All
            })
            .map_err(crate::tensors::err)?;
        if self.threads > 0 {
            b = b
                .with_intra_threads(self.threads)
                .map_err(crate::tensors::err)?;
        }
        b = b.with_inter_threads(1).map_err(crate::tensors::err)?;
        if matches!(a, Accelerator::DirectMl | Accelerator::DirectMlNpu) {
            b = b.with_memory_pattern(false).map_err(crate::tensors::err)?;
            b = b
                .with_parallel_execution(false)
                .map_err(crate::tensors::err)?;
        }
        if !eps.is_empty() {
            b = b
                .with_execution_providers(eps)
                .map_err(crate::tensors::err)?;
        }
        b.commit_from_file(path)
            .map_err(|er| format!("{}: {er}", path.display()))
    }
}
