use std::{
    env,
    path::{Path, PathBuf},
    sync::Mutex,
};

use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use image::GenericImageView;
use ort::{
    environment::Environment,
    session::{
        Session,
        builder::{AutoDevicePolicy, GraphOptimizationLevel},
    },
    value::{TensorElementType, ValueType},
};
use serde::{Deserialize, Serialize};

use crate::{
    Cutout, Job,
    imaging::{
        SUPPORTED_EXTENSIONS, average_flipped_alpha, compose, flip_nchw_horizontal,
        load_image_with_icc, model_pixels, save_png,
    },
};

#[derive(Clone, Copy, Debug, Default, ValueEnum, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Cpu,
    DirectML,
    #[serde(rename = "coreml")]
    CoreML,
    #[serde(rename = "cuda")]
    Cuda,
}

impl Device {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::DirectML => "GPU · DirectML",
            Self::CoreML => "GPU · CoreML",
            Self::Cuda => "GPU · CUDA",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Self::DirectML | Self::CoreML | Self::Cuda)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub model: Option<PathBuf>,
    pub runtime: Option<PathBuf>,
    pub backend: Backend,
    pub adapter: Option<i32>,
    pub threads: Option<usize>,
    pub profile: Option<PathBuf>,
}

impl Config {
    pub fn model_path(&self) -> Result<PathBuf> {
        if let Some(path) = self
            .model
            .clone()
            .or_else(|| env_non_empty("ALPHACUT_MODEL"))
            .or_else(|| env_non_empty("BEN3_MODEL"))
        {
            return Ok(path);
        }
        let name = "ben3-1024.onnx";
        let exe_dir = executable_dir()?;
        let mut candidates = vec![exe_dir.join("model").join(name)];
        #[cfg(target_os = "macos")]
        candidates.push(exe_dir.join("../Resources/model").join(name));
        if let Ok(dir) = user_data_dir() {
            candidates.push(dir.join("model").join(name));
        }
        if let Ok(dir) = legacy_user_data_dir() {
            candidates.push(dir.join("model").join(name));
        }
        if let Some(path) = candidates.into_iter().find(|path| path.is_file()) {
            return Ok(path);
        }
        Ok(exe_dir.join("model").join(name))
    }

    pub fn runtime_path(&self) -> Result<PathBuf> {
        if let Some(path) = self
            .runtime
            .clone()
            .or_else(|| env_non_empty("ALPHACUT_ORT"))
            .or_else(|| env_non_empty("BEN3_ORT"))
        {
            return Ok(path);
        }
        #[cfg(windows)]
        let name = "onnxruntime.dll";
        #[cfg(target_os = "macos")]
        let name = "libonnxruntime.dylib";
        #[cfg(all(not(windows), not(target_os = "macos")))]
        let name = "libonnxruntime.so";
        let exe_dir = executable_dir()?;
        #[allow(unused_mut)]
        let mut candidates = vec![exe_dir.join(name)];
        #[cfg(target_os = "macos")]
        {
            candidates.push(exe_dir.join("../Frameworks").join(name));
            candidates.push(PathBuf::from("/opt/homebrew/lib").join(name));
            candidates.push(PathBuf::from("/usr/local/lib").join(name));
            if let Ok(dir) = user_data_dir() {
                candidates.push(dir.join(name));
            }
            if let Ok(dir) = legacy_user_data_dir() {
                candidates.push(dir.join(name));
            }
        }
        #[cfg(target_os = "linux")]
        {
            if let Ok(dir) = user_data_dir() {
                candidates.push(dir.join(name));
            }
            if let Ok(dir) = legacy_user_data_dir() {
                candidates.push(dir.join(name));
            }
            candidates.push(PathBuf::from("/usr/local/lib").join(name));
            candidates.push(PathBuf::from("/usr/lib").join(name));
            candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu").join(name));
            candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu").join(name));
            candidates.push(PathBuf::from("/usr/lib64").join(name));
        }
        if let Some(path) = candidates.into_iter().find(|path| path.is_file()) {
            return Ok(path);
        }
        Ok(exe_dir.join(name))
    }
}

/// Options for a single cutout run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutOptions {
    /// Whether the flip ensemble is applied before averaging.
    pub flip_ensemble: bool,
    /// Cutout strength (`-100..=100`); `0` keeps the raw model mask.
    pub strength: i8,
}

pub struct Engine {
    session: Session,
    size: u32,
    device: Device,
    fallback: Option<String>,
    config: Config,
    last_mask: Option<ModelMask>,
}

struct ModelMask {
    pixels: Vec<f32>,
    flip_ensemble: bool,
    alpha: Vec<f32>,
}

impl ModelMask {
    fn resolve(
        previous: Option<Self>,
        pixels: Vec<f32>,
        flip_ensemble: bool,
        infer: impl FnOnce(&[f32]) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let alpha = match previous
            .filter(|mask| mask.flip_ensemble == flip_ensemble && mask.pixels == pixels)
        {
            Some(mask) => mask.alpha,
            None => infer(&pixels)?,
        };
        Ok(Self {
            pixels,
            flip_ensemble,
            alpha,
        })
    }
}

impl Engine {
    pub fn open(config: Config) -> Result<Self> {
        let model = config.model_path()?;
        if !model.is_file() {
            if crate::has_custom_model_override(config.model.as_deref()) {
                bail!(
                    "Configured BEN3 model is missing at {}. Check --model, Settings, ALPHACUT_MODEL, or BEN3_MODEL.",
                    model.display()
                );
            }
            bail!(
                "BEN3 model is missing at {}. Run `alphacut download-model`, run tools/prepare-model.ps1 (Windows) or tools/prepare-model.sh (macOS/Linux), select a model in Settings, or download it in the desktop app.",
                model.display()
            );
        }
        let environment = environment(&config)?;
        let (session, device, fallback) = match config.backend {
            Backend::Cpu => (
                open_session(&environment, &model, &config, false)?,
                Device::Cpu,
                None,
            ),
            Backend::Gpu => match platform_gpu_device() {
                Some(device) => (
                    open_session(&environment, &model, &config, true)?,
                    device,
                    None,
                ),
                None => {
                    bail!("GPU acceleration requires Windows DirectML, macOS CoreML, or Linux CUDA")
                }
            },
            Backend::Auto => match platform_gpu_device() {
                Some(device) => match open_session(&environment, &model, &config, true) {
                    Ok(session) => (session, device, None),
                    Err(error) => (
                        open_session(&environment, &model, &config, false)
                            .with_context(|| format!("GPU initialization failed: {error:#}"))?,
                        Device::Cpu,
                        Some(format!("GPU unavailable: {error:#}")),
                    ),
                },
                None => (
                    open_session(&environment, &model, &config, false)?,
                    Device::Cpu,
                    None,
                ),
            },
        };
        let size = model_size(&session)?;
        Ok(Self {
            session,
            size,
            device,
            fallback,
            config,
            last_mask: None,
        })
    }

    pub fn cut(&mut self, job: &Job) -> Result<Cutout> {
        self.cut_with_options(job, CutOptions::default())
    }

    pub fn cut_with_options(&mut self, job: &Job, options: CutOptions) -> Result<Cutout> {
        self.cut_with_mask(job, options)
            .map(|(cutout, _, _)| cutout)
    }

    /// Reuses the last model mask when the input tensor and flip setting match.
    /// The current source image is always composited and saved at the requested strength.
    pub fn cut_reusing_mask(&mut self, job: &Job, options: CutOptions) -> Result<Cutout> {
        let device = self.device;
        let previous = self.last_mask.take();
        let (cutout, mask) = self.process(job, options, previous)?;
        // A flip ensemble can switch devices between its two inference passes.
        if self.device == device {
            self.last_mask = Some(mask);
        }
        Ok(cutout)
    }

    /// Runs inference for `job` and returns the composited cutout together with the
    /// raw `size * size` model alpha and the model size it was produced at.
    pub fn cut_with_mask(
        &mut self,
        job: &Job,
        options: CutOptions,
    ) -> Result<(Cutout, Vec<f32>, u32)> {
        self.last_mask = None;
        let (cutout, mask) = self.process(job, options, None)?;
        Ok((cutout, mask.alpha, self.size))
    }

    fn process(
        &mut self,
        job: &Job,
        options: CutOptions,
        previous: Option<ModelMask>,
    ) -> Result<(Cutout, ModelMask)> {
        ensure!(
            (crate::MIN_STRENGTH..=crate::MAX_STRENGTH).contains(&options.strength),
            "Cutout strength must be between {} and {}",
            crate::MIN_STRENGTH,
            crate::MAX_STRENGTH
        );
        let started = std::time::Instant::now();
        let input = std::path::absolute(&job.input)?;
        let (image, icc_profile) = load_image_with_icc(&input)?;
        let (width, height) = image.dimensions();
        let pixels = model_pixels(&image, self.size);
        let mask = ModelMask::resolve(previous, pixels, options.flip_ensemble, |pixels| {
            let mut alpha = self.run_with_fallback(pixels)?;
            if options.flip_ensemble {
                let size = self.size as usize;
                let flipped_pixels = flip_nchw_horizontal(pixels, size);
                let flipped_alpha = self.run_with_fallback(&flipped_pixels)?;
                alpha = average_flipped_alpha(&alpha, &flipped_alpha, size);
            }
            Ok(alpha)
        })?;
        let rgba = compose(image.into_rgba8(), &mask.alpha, self.size, options.strength);
        let output = save_png(&input, job.output.as_deref(), &rgba, icc_profile.as_deref())?;
        let cutout = Cutout {
            input,
            output,
            width,
            height,
            device: self.device,
            elapsed_ms: started.elapsed().as_millis() as u64,
            fallback: self.fallback.clone(),
        };
        Ok((cutout, mask))
    }

    fn run_with_fallback(&mut self, pixels: &[f32]) -> Result<Vec<f32>> {
        match run(&mut self.session, pixels, self.size) {
            Err(error) if self.device.is_gpu() && self.config.backend == Backend::Auto => {
                let mut cpu_config = self.config.clone();
                cpu_config.backend = Backend::Cpu;
                let mut cpu = Self::open(cpu_config)
                    .with_context(|| format!("GPU inference failed: {error:#}"))?;
                cpu.fallback = Some(format!("GPU inference failed: {error:#}"));
                *self = cpu;
                run(&mut self.session, pixels, self.size)
            }
            result => result,
        }
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    pub fn finish_profile(&mut self) -> Result<Option<String>> {
        self.config
            .profile
            .as_ref()
            .map(|_| self.session.end_profiling())
            .transpose()
            .map_err(Into::into)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DoctorReport {
    pub version: String,
    pub os: String,
    pub arch: String,
    pub model_path: PathBuf,
    pub model_exists: bool,
    pub runtime_path: PathBuf,
    pub runtime_exists: bool,
    pub requested_backend: Backend,
    pub active_device: Option<Device>,
    pub gpu_fallback: Option<String>,
    pub error: Option<String>,
    pub supported_extensions: Vec<&'static str>,
}

impl DoctorReport {
    /// Resolves the model and runtime paths without initializing the engine.
    pub fn probe_paths(config: &Config) -> Self {
        let mut report = Self {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            model_path: PathBuf::new(),
            model_exists: false,
            runtime_path: PathBuf::new(),
            runtime_exists: false,
            requested_backend: config.backend,
            active_device: None,
            gpu_fallback: None,
            error: None,
            supported_extensions: SUPPORTED_EXTENSIONS.to_vec(),
        };
        match config.model_path() {
            Ok(path) => {
                report.model_exists = path.is_file();
                report.model_path = path;
            }
            Err(error) => report.error = Some(format!("{error:#}")),
        }
        match config.runtime_path() {
            Ok(path) => {
                report.runtime_exists = path.is_file();
                report.runtime_path = path;
            }
            Err(error) => report.error = Some(format!("{error:#}")),
        }
        report
    }

    /// Builds a report from an engine that opened successfully.
    pub fn from_loaded(config: &Config, device: Device, fallback: Option<&str>) -> Self {
        let mut report = Self::probe_paths(config);
        report.active_device = Some(device);
        report.gpu_fallback = fallback.map(str::to_owned);
        report
    }
}

pub fn diagnose(config: &Config) -> DoctorReport {
    let mut report = DoctorReport::probe_paths(config);
    if !report.model_exists || !report.runtime_exists {
        return report;
    }
    match Engine::open(config.clone()) {
        Ok(engine) => {
            report.active_device = Some(engine.device);
            report.gpu_fallback = engine.fallback;
        }
        Err(error) => report.error = Some(format!("{error:#}")),
    }
    report
}

/// Removes the Windows `\\?\` verbatim prefix from a drive-letter path so it can be
/// embedded in the Registry, reported by `doctor`, or handed to the shell. UNC paths
/// (`\\?\UNC\...`), device paths, and ordinary paths are returned untouched.
#[cfg(windows)]
pub fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    path.to_str()
        .and_then(|string| string.strip_prefix(r"\\?\"))
        .filter(|rest| {
            let bytes = rest.as_bytes();
            bytes.get(1) == Some(&b':') && bytes[0].is_ascii_alphabetic()
        })
        .map(PathBuf::from)
        .unwrap_or(path)
}

/// Outside Windows there is no verbatim prefix, so the path is returned unchanged.
#[cfg(not(windows))]
pub fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    path
}

/// Reads an environment variable and maps an unset or empty value to `None`.
pub(crate) fn env_non_empty(name: &str) -> Option<PathBuf> {
    env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn executable_dir() -> Result<PathBuf> {
    let exe = env::current_exe()?;
    let exe = strip_windows_verbatim(std::fs::canonicalize(&exe).unwrap_or(exe));
    exe.parent()
        .map(Path::to_path_buf)
        .context("Cannot find the executable folder")
}

fn platform_gpu_device() -> Option<Device> {
    #[cfg(windows)]
    {
        Some(Device::DirectML)
    }
    #[cfg(target_os = "macos")]
    {
        Some(Device::CoreML)
    }
    #[cfg(target_os = "linux")]
    {
        Some(Device::Cuda)
    }
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

pub(crate) fn user_data_dir() -> Result<PathBuf> {
    #[cfg(windows)]
    {
        let base = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .context("Cannot find %LOCALAPPDATA%")?;
        Ok(base.join("AlphaCut-maxxing"))
    }
    #[cfg(target_os = "macos")]
    {
        let base = env::var_os("HOME")
            .map(PathBuf::from)
            .context("Cannot find $HOME")?;
        Ok(base
            .join("Library")
            .join("Application Support")
            .join("AlphaCut-maxxing"))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let base = env_non_empty("XDG_DATA_HOME")
            .or_else(|| {
                env::var_os("HOME").map(|home| PathBuf::from(home).join(".local").join("share"))
            })
            .context("Cannot find $XDG_DATA_HOME or $HOME")?;
        Ok(base.join("alphacut-maxxing"))
    }
}

/// Directory used by earlier `BEN3 Cutout` installs, kept as a fallback source for
/// previously downloaded models and runtime libraries.
fn legacy_user_data_dir() -> Result<PathBuf> {
    #[cfg(windows)]
    {
        let base = env::var_os("LOCALAPPDATA")
            .map(PathBuf::from)
            .context("Cannot find %LOCALAPPDATA%")?;
        Ok(base.join("BEN3 Cutout"))
    }
    #[cfg(target_os = "macos")]
    {
        let base = env::var_os("HOME")
            .map(PathBuf::from)
            .context("Cannot find $HOME")?;
        Ok(base
            .join("Library")
            .join("Application Support")
            .join("BEN3 Cutout"))
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let base = env_non_empty("XDG_DATA_HOME")
            .or_else(|| {
                env::var_os("HOME").map(|home| PathBuf::from(home).join(".local").join("share"))
            })
            .context("Cannot find $XDG_DATA_HOME or $HOME")?;
        Ok(base.join("ben3-cutout"))
    }
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn build_coreml_provider(cache_dir: Option<&Path>) -> ort::ep::ExecutionProviderDispatch {
    let mut provider = ort::ep::CoreML::default()
        .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
        .with_compute_units(ort::ep::coreml::ComputeUnits::All)
        .with_specialization_strategy(ort::ep::coreml::SpecializationStrategy::FastPrediction)
        .with_static_input_shapes(true);
    if let Some(dir) = cache_dir {
        provider = provider.with_model_cache_dir(dir.to_string_lossy());
    }
    provider.build().error_on_failure()
}

/// Builds the CUDA execution provider, optionally pinned to one GPU device index.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn build_cuda_provider(adapter: Option<i32>) -> ort::ep::ExecutionProviderDispatch {
    let mut provider = ort::ep::CUDA::default();
    if let Some(device_id) = adapter {
        provider = provider.with_device_id(device_id);
    }
    provider.build().error_on_failure()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn coreml_cache_dir() -> Option<PathBuf> {
    let dir = if let Some(dir) =
        env_non_empty("ALPHACUT_COREML_CACHE").or_else(|| env_non_empty("BEN3_COREML_CACHE"))
    {
        dir
    } else {
        PathBuf::from(env::var_os("HOME")?)
            .join("Library")
            .join("Caches")
            .join("AlphaCut-maxxing")
            .join("coreml-cache")
    };
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

fn environment(config: &Config) -> Result<Environment> {
    static ENVIRONMENT: Mutex<Option<(PathBuf, Environment)>> = Mutex::new(None);
    let runtime = strip_windows_verbatim(std::path::absolute(config.runtime_path()?)?);
    let mut slot = ENVIRONMENT
        .lock()
        .map_err(|_| anyhow::anyhow!("ONNX Runtime lock failed"))?;
    if let Some((active, environment)) = &*slot {
        ensure!(
            active == &runtime,
            "ONNX Runtime is already loaded from {}",
            active.display()
        );
        return Ok(environment.clone());
    }
    ensure!(
        runtime.is_file(),
        "ONNX Runtime library is missing: {}. Use the runtime bundled with AlphaCut-maxxing or set ALPHACUT_ORT.",
        runtime.display()
    );
    let environment = ort::init_from(&runtime)
        .with_context(|| format!("Failed to load ONNX Runtime from {}", runtime.display()))?;
    let environment = environment
        .with_name("AlphaCut-maxxing")
        .with_telemetry(false)
        .build()?;
    *slot = Some((runtime, environment.clone()));
    Ok(environment)
}

fn open_session(
    environment: &Environment,
    model: &Path,
    config: &Config,
    gpu: bool,
) -> Result<Session> {
    let mut builder = Session::builder(environment)?
        .with_optimization_level(if gpu {
            GraphOptimizationLevel::Level1
        } else {
            GraphOptimizationLevel::All
        })
        .map_err(ort::Error::<()>::from)?;
    if !gpu {
        // ort documents MaxEfficiency as the default device policy, which on
        // macOS registers the CoreML EP; keep CPU sessions on the CPU EP.
        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(ort::Error::<()>::from)?;
    }
    if let Some(threads) = config.threads {
        builder = builder
            .with_intra_threads(threads)
            .map_err(ort::Error::<()>::from)?;
    }
    if let Some(path) = &config.profile {
        builder = builder
            .with_profiling(path)
            .map_err(ort::Error::<()>::from)?;
    }
    if gpu {
        #[cfg(windows)]
        {
            let mut provider = ort::ep::DirectML::default();
            provider = if let Some(adapter) = config.adapter {
                provider.with_device_id(adapter)
            } else {
                provider.with_performance_preference(
                    ort::ep::directml::PerformancePreference::HighPerformance,
                )
            };
            builder = builder
                .with_memory_pattern(false)
                .map_err(ort::Error::<()>::from)?
                .with_execution_providers([provider.build().error_on_failure()])
                .map_err(ort::Error::<()>::from)?;
        }
        #[cfg(target_os = "macos")]
        {
            builder = builder
                .with_execution_providers([build_coreml_provider(coreml_cache_dir().as_deref())])
                .map_err(ort::Error::<()>::from)?;
        }
        #[cfg(target_os = "linux")]
        {
            builder = builder
                .with_execution_providers([build_cuda_provider(config.adapter)])
                .map_err(ort::Error::<()>::from)?;
        }
        #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
        bail!("GPU acceleration requires Windows DirectML, macOS CoreML, or Linux CUDA");
    }
    builder
        .commit_from_file(model)
        .with_context(|| format!("Failed to open {}", model.display()))
}

fn model_size(session: &Session) -> Result<u32> {
    let ([input], [output]) = (session.inputs(), session.outputs()) else {
        bail!("Expected the AlphaCut-maxxing ONNX graph with one input and one output");
    };
    let ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape,
        ..
    } = input.dtype()
    else {
        bail!("Expected FP32 BEN3 input");
    };
    let [1, 3, h, w] = &shape[..] else {
        bail!("Expected NCHW BEN3 input with batch size 1");
    };
    ensure!(
        input.name() == "pixels" && h == w && matches!(*h, 512 | 768 | 1024),
        "Unsupported BEN3 input dimensions"
    );
    ensure!(output.name() == "alpha", "Expected the BEN3 alpha output");
    let ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape,
        ..
    } = output.dtype()
    else {
        bail!("Expected FP32 BEN3 alpha output");
    };
    ensure!(
        shape[..] == [1, 1, *h, *w],
        "Unexpected BEN3 alpha dimensions"
    );
    Ok(*h as u32)
}

fn run(session: &mut Session, pixels: &[f32], size: u32) -> Result<Vec<f32>> {
    let size = size as usize;
    let input = ort::value::TensorRef::from_array_view(([1, 3, size, size], pixels))?;
    let outputs = session.run(ort::inputs!["pixels" => input])?;
    let (_, values) = outputs["alpha"].try_extract_tensor::<f32>()?;
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "BEN3 produced a non-finite alpha value"
    );
    Ok(values.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_reuse_requires_the_same_input_and_flip_setting() -> Result<()> {
        let mut calls = 0;
        let mut infer = |_: &[f32]| {
            calls += 1;
            Ok(vec![calls as f32])
        };
        let mut previous = None;
        let different = 0.5_f32.next_up();
        for (pixel, flip, expected) in [
            (0.5, false, 1.0),
            (0.5, false, 1.0),
            (different, false, 2.0),
            (different, true, 3.0),
            (different, true, 3.0),
            (0.5, false, 4.0),
        ] {
            let mask = ModelMask::resolve(previous, vec![pixel], flip, &mut infer)?;
            assert_eq!(mask.alpha, [expected]);
            previous = Some(mask);
        }
        Ok(())
    }

    #[test]
    #[cfg(windows)]
    fn strip_windows_verbatim_unwraps_verbatim_drive_paths() {
        assert_eq!(
            strip_windows_verbatim(PathBuf::from(r"\\?\C:\foo\bar.exe")),
            PathBuf::from(r"C:\foo\bar.exe")
        );
        assert_eq!(
            strip_windows_verbatim(PathBuf::from(r"C:\foo\bar.exe")),
            PathBuf::from(r"C:\foo\bar.exe")
        );
        assert_eq!(
            strip_windows_verbatim(PathBuf::from(r"\\?\UNC\server\share\a.png")),
            PathBuf::from(r"\\?\UNC\server\share\a.png")
        );
    }

    #[test]
    #[cfg(not(windows))]
    fn strip_windows_verbatim_is_identity_outside_windows() {
        assert_eq!(
            strip_windows_verbatim(PathBuf::from("/foo/bar.exe")),
            PathBuf::from("/foo/bar.exe")
        );
        assert_eq!(
            strip_windows_verbatim(PathBuf::from(r"\\?\C:\foo\bar.exe")),
            PathBuf::from(r"\\?\C:\foo\bar.exe")
        );
    }
}
