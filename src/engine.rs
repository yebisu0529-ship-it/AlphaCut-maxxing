use std::{
    collections::HashSet,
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
        SUPPORTED_EXTENSIONS, average_flipped_alpha, average_flipped_nchw, compose_with_fg,
        fg_delta_from_rgb, flip_nchw_horizontal, load_image_with_icc, model_pixels, save_png,
        unnormalize_nchw,
    },
};

/// Automatic model discovery priority within each search directory.
pub const DEFAULT_MODEL_CANDIDATES: &[&str] = &[
    "omnisam-fg-1024.onnx",
    "omnisam-1024.onnx",
    "ben3-1024.onnx",
];

const KNOWN_MODEL_FILENAMES: &[&str] = &[
    "omnisam-fg-1024.onnx",
    "omnisam-1024.onnx",
    "omnisam-video-512.onnx",
    "ben3-1024.onnx",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    AlphaOnly,
    AlphaForeground,
    VideoTemporal,
}

impl ModelKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::AlphaOnly => "Alpha only",
            Self::AlphaForeground => "Alpha + FG decontam",
            Self::VideoTemporal => "Video temporal + FG decontam",
        }
    }

    pub fn has_foreground_rgb(self) -> bool {
        matches!(self, Self::AlphaForeground | Self::VideoTemporal)
    }

    pub fn is_video_temporal(self) -> bool {
        matches!(self, Self::VideoTemporal)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ModelSpec {
    kind: ModelKind,
    size: u32,
    hidden_channels: usize,
}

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
        let override_path = self
            .model
            .clone()
            .or_else(|| env_non_empty("ALPHACUT_MODEL"))
            .or_else(|| env_non_empty("BEN3_MODEL"));
        let dirs = model_search_dirs()?;
        let fallback_dir = dirs
            .first()
            .cloned()
            .context("Cannot determine default model directory")?;
        Ok(resolve_model_path_in_dirs(
            override_path,
            &dirs,
            &fallback_dir,
        ))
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

fn model_search_dirs() -> Result<Vec<PathBuf>> {
    let exe_dir = executable_dir()?;
    let mut dirs = vec![exe_dir.join("model")];
    #[cfg(target_os = "macos")]
    dirs.push(exe_dir.join("../Resources/model"));
    if let Ok(dir) = user_data_dir() {
        dirs.push(dir.join("model"));
    }
    if let Ok(dir) = legacy_user_data_dir() {
        dirs.push(dir.join("model"));
    }
    Ok(dirs)
}

fn preset_model_filename(value: &Path) -> Option<&'static str> {
    let mut components = value.components();
    let (Some(std::path::Component::Normal(name)), None) = (components.next(), components.next())
    else {
        return None;
    };
    let name = name.to_str()?.to_ascii_lowercase();
    match name.as_str() {
        "omnisam-fg" | "omnisam-fg-1024" => Some("omnisam-fg-1024.onnx"),
        "omnisam" | "omnisam-1024" => Some("omnisam-1024.onnx"),
        "omnisam-video" | "omnisam-video-512" => Some("omnisam-video-512.onnx"),
        "ben3" | "ben3-1024" => Some("ben3-1024.onnx"),
        _ => None,
    }
}

fn resolve_model_path_in_dirs(
    override_path: Option<PathBuf>,
    dirs: &[PathBuf],
    fallback_dir: &Path,
) -> PathBuf {
    if let Some(path) = override_path {
        if path.is_file() {
            return path;
        }
        if path.is_dir() {
            if let Some(found) = DEFAULT_MODEL_CANDIDATES
                .iter()
                .map(|name| path.join(name))
                .find(|candidate| candidate.is_file())
            {
                return found;
            }
            return path;
        }
        if let Some(file_name) = preset_model_filename(&path) {
            if let Some(found) = dirs
                .iter()
                .map(|dir| dir.join(file_name))
                .find(|candidate| candidate.is_file())
            {
                return found;
            }
            return fallback_dir.join(file_name);
        }
        return path;
    }
    for dir in dirs {
        for name in DEFAULT_MODEL_CANDIDATES {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    fallback_dir.join("ben3-1024.onnx")
}

/// Discovers installed ONNX cutout models across the standard search directories,
/// prioritizing known OmniSAM / BEN3 models before additional `.onnx` files.
pub fn discover_models() -> Vec<PathBuf> {
    let Ok(dirs) = model_search_dirs() else {
        return Vec::new();
    };
    let mut seen = HashSet::new();
    let mut discovered = Vec::new();
    let mut push_unique = |candidate: PathBuf| {
        if !candidate.is_file() {
            return;
        }
        let canonical = strip_windows_verbatim(
            std::fs::canonicalize(&candidate).unwrap_or_else(|_| candidate.clone()),
        );
        if seen.insert(canonical) {
            discovered.push(strip_windows_verbatim(candidate));
        }
    };
    for dir in dirs {
        for known in KNOWN_MODEL_FILENAMES {
            push_unique(dir.join(known));
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut extra: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| {
                path.is_file()
                    && path
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("onnx"))
            })
            .collect();
        extra.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        for path in extra {
            push_unique(path);
        }
    }
    discovered
}

/// Options for a single cutout run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutOptions {
    /// Whether the flip ensemble is applied before averaging.
    pub flip_ensemble: bool,
    /// Cutout strength (`-100..=100`); `0` keeps the raw model mask.
    pub strength: i8,
    /// Maintain ConvGRU temporal hidden state across consecutive frames (`VideoTemporal` only).
    pub sequence: bool,
}

/// Model cutout result paired with raw full-resolution model outputs.
#[derive(Clone, Debug)]
pub struct CutOutputs {
    pub cutout: Cutout,
    pub alpha: Vec<f32>,
    pub fg_delta: Option<Vec<f32>>,
    pub model_size: u32,
}

pub struct Engine {
    session: Session,
    spec: ModelSpec,
    device: Device,
    fallback: Option<String>,
    config: Config,
    last_mask: Option<ModelMask>,
    video_state: Option<VideoState>,
}

struct ModelMask {
    pixels: Vec<f32>,
    flip_ensemble: bool,
    alpha: Vec<f32>,
    fg_delta: Option<Vec<f32>>,
}

impl ModelMask {
    fn resolve(
        previous: Option<Self>,
        pixels: Vec<f32>,
        flip_ensemble: bool,
        infer: impl FnOnce(&[f32]) -> Result<(Vec<f32>, Option<Vec<f32>>)>,
    ) -> Result<Self> {
        let (alpha, fg_delta) = match previous
            .filter(|mask| mask.flip_ensemble == flip_ensemble && mask.pixels == pixels)
        {
            Some(mask) => (mask.alpha, mask.fg_delta),
            None => infer(&pixels)?,
        };
        Ok(Self {
            pixels,
            flip_ensemble,
            alpha,
            fg_delta,
        })
    }
}

#[derive(Clone)]
struct VideoState {
    size: usize,
    hidden_channels: usize,
    quarter: usize,
    has_prev: bool,
    prev_alpha: Vec<f32>,
    prev_rgb: Vec<f32>,
    h_prev: Vec<f32>,
}

impl VideoState {
    fn new(spec: ModelSpec) -> Self {
        let size = spec.size as usize;
        let plane = size * size;
        let quarter = size / 4;
        let hidden_len = spec.hidden_channels * quarter * quarter;
        Self {
            size,
            hidden_channels: spec.hidden_channels,
            quarter,
            has_prev: false,
            prev_alpha: vec![0.0; plane],
            prev_rgb: vec![0.0; 3 * plane],
            h_prev: vec![0.0; hidden_len],
        }
    }

    fn reset(&mut self) {
        self.has_prev = false;
        self.prev_alpha.fill(0.0);
        self.prev_rgb.fill(0.0);
        self.h_prev.fill(0.0);
    }
}

struct InferenceOutput {
    alpha: Vec<f32>,
    fg_delta: Option<Vec<f32>>,
}

impl Engine {
    pub fn open(config: Config) -> Result<Self> {
        let model = config.model_path()?;
        if !model.is_file() {
            if model.is_dir() {
                bail!(
                    "No supported ONNX model found in directory {}",
                    model.display()
                );
            }
            if crate::has_custom_model_override(config.model.as_deref()) {
                bail!(
                    "Configured cutout model is missing at {}. Check --model, Settings, ALPHACUT_MODEL, or BEN3_MODEL.",
                    model.display()
                );
            }
            bail!(
                "Cutout model is missing at {}. Place omnisam-fg-1024.onnx / omnisam-1024.onnx in the model folder, run `alphacut download-model` for BEN3, select a model in Settings, or download the default model in the desktop app.",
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
        let spec = inspect_model_graph(&session)?;
        let video_state = spec.kind.is_video_temporal().then(|| VideoState::new(spec));
        Ok(Self {
            session,
            spec,
            device,
            fallback,
            config,
            last_mask: None,
            video_state,
        })
    }

    pub fn model_kind(&self) -> ModelKind {
        self.spec.kind
    }

    pub fn model_size(&self) -> u32 {
        self.spec.size
    }

    pub fn reset_temporal_state(&mut self) {
        if let Some(state) = &mut self.video_state {
            state.reset();
        }
    }

    pub fn cut(&mut self, job: &Job) -> Result<Cutout> {
        self.cut_with_options(job, CutOptions::default())
    }

    pub fn cut_with_options(&mut self, job: &Job, options: CutOptions) -> Result<Cutout> {
        self.cut_with_outputs(job, options)
            .map(|outputs| outputs.cutout)
    }

    /// Reuses the last model mask (and any learned foreground residual) when the
    /// input tensor and flip setting match. Sequence runs bypass the single-frame cache.
    pub fn cut_reusing_mask(&mut self, job: &Job, options: CutOptions) -> Result<Cutout> {
        if options.sequence {
            self.last_mask = None;
            return self.cut_with_options(job, options);
        }
        let device = self.device;
        let previous = self.last_mask.take();
        let (cutout, mask) = self.process(job, options, previous)?;
        // A flip ensemble can switch devices between its two inference passes.
        if self.device == device {
            self.last_mask = Some(mask);
        }
        Ok(cutout)
    }

    /// Runs inference for `job` and returns the composited cutout together with raw
    /// `alpha`, optional learned `fg_delta`, and model resolution.
    pub fn cut_with_outputs(&mut self, job: &Job, options: CutOptions) -> Result<CutOutputs> {
        self.last_mask = None;
        let (cutout, mask) = self.process(job, options, None)?;
        Ok(CutOutputs {
            cutout,
            alpha: mask.alpha,
            fg_delta: mask.fg_delta,
            model_size: self.spec.size,
        })
    }

    /// Runs inference for `job` and returns the composited cutout together with the
    /// raw `size * size` model alpha and the model size it was produced at.
    pub fn cut_with_mask(
        &mut self,
        job: &Job,
        options: CutOptions,
    ) -> Result<(Cutout, Vec<f32>, u32)> {
        let outputs = self.cut_with_outputs(job, options)?;
        Ok((outputs.cutout, outputs.alpha, outputs.model_size))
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
        if options.sequence {
            ensure!(
                self.spec.kind.is_video_temporal(),
                "Sequence mode requires a VideoTemporal model (such as omnisam-video-512.onnx), but loaded {} ({}x{})",
                self.spec.kind.label(),
                self.spec.size,
                self.spec.size
            );
            ensure!(
                !options.flip_ensemble,
                "Flip ensemble cannot be combined with temporal sequence mode"
            );
        } else if self.spec.kind.is_video_temporal() {
            self.reset_temporal_state();
        }
        let started = std::time::Instant::now();
        let input = std::path::absolute(&job.input)?;
        let (image, icc_profile) = load_image_with_icc(&input)?;
        let (width, height) = image.dimensions();
        let pixels = model_pixels(&image, self.spec.size);
        let mask = ModelMask::resolve(previous, pixels, options.flip_ensemble, |pixels| {
            let mut out = self.run_with_fallback(pixels, options.sequence)?;
            if options.flip_ensemble {
                let size = self.spec.size as usize;
                let flipped_pixels = flip_nchw_horizontal(pixels, size);
                let flipped_out = self.run_with_fallback(&flipped_pixels, false)?;
                out.alpha = average_flipped_alpha(&out.alpha, &flipped_out.alpha, size);
                if let (Some(primary_fg), Some(flipped_fg)) =
                    (out.fg_delta.take(), flipped_out.fg_delta)
                {
                    out.fg_delta = Some(average_flipped_nchw(&primary_fg, &flipped_fg, 3, size));
                }
            }
            Ok((out.alpha, out.fg_delta))
        })?;
        let rgba = compose_with_fg(
            image.into_rgba8(),
            &mask.alpha,
            mask.fg_delta.as_deref(),
            self.spec.size,
            options.strength,
        );
        let output = save_png(&input, job.output.as_deref(), &rgba, icc_profile.as_deref())?;
        let cutout = Cutout {
            input,
            output,
            width,
            height,
            device: self.device,
            elapsed_ms: started.elapsed().as_millis() as u64,
            fallback: self.fallback.clone(),
            fg_decontaminated: mask.fg_delta.is_some(),
        };
        Ok((cutout, mask))
    }

    fn run_with_fallback(&mut self, pixels: &[f32], sequence: bool) -> Result<InferenceOutput> {
        match run_step(
            &mut self.session,
            self.spec,
            self.video_state.as_mut(),
            pixels,
            sequence,
        ) {
            Err(error) if self.device.is_gpu() && self.config.backend == Backend::Auto => {
                let saved_state = self.video_state.take();
                let mut cpu_config = self.config.clone();
                cpu_config.backend = Backend::Cpu;
                let mut cpu = Self::open(cpu_config)
                    .with_context(|| format!("GPU inference failed: {error:#}"))?;
                cpu.fallback = Some(format!("GPU inference failed: {error:#}"));
                if saved_state.is_some() {
                    cpu.video_state = saved_state;
                }
                *self = cpu;
                run_step(
                    &mut self.session,
                    self.spec,
                    self.video_state.as_mut(),
                    pixels,
                    sequence,
                )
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_kind: Option<ModelKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_size: Option<u32>,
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
            model_kind: None,
            model_size: None,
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

    pub fn with_model_info(mut self, kind: ModelKind, size: u32) -> Self {
        self.model_kind = Some(kind);
        self.model_size = Some(size);
        self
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
            report.model_kind = Some(engine.spec.kind);
            report.model_size = Some(engine.spec.size);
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

fn find_tensor<'a>(items: &'a [(&str, &'a [i64])], name: &str) -> Option<&'a [i64]> {
    items
        .iter()
        .find_map(|&(item_name, shape)| (item_name == name).then_some(shape))
}

fn output_shape_matches(actual: &[i64], expected: &[i64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(&a, &e)| a == e || a < 0)
}

fn format_io_signature(items: &[(&str, &[i64])]) -> String {
    items
        .iter()
        .map(|(name, shape)| format!("{name}: {shape:?}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn validate_model_io(inputs: &[(&str, &[i64])], outputs: &[(&str, &[i64])]) -> Result<ModelSpec> {
    if inputs.len() == 1 {
        let (input_name, input_shape) = inputs[0];
        let [1, 3, h, w] = input_shape else {
            bail!(
                "Unsupported standalone ONNX graph: input '{input_name}' has shape {input_shape:?}; expected [1, 3, H, W]"
            );
        };
        ensure!(
            input_name == "pixels" && h == w && matches!(*h, 512 | 768 | 1024),
            "Unsupported model input '{input_name}' with shape {input_shape:?}; expected 'pixels' [1, 3, S, S] for S in {{512, 768, 1024}}"
        );
        if outputs.len() == 1
            && let Some(alpha_shape) = find_tensor(outputs, "alpha")
            && output_shape_matches(alpha_shape, &[1, 1, *h, *w])
        {
            return Ok(ModelSpec {
                kind: ModelKind::AlphaOnly,
                size: *h as u32,
                hidden_channels: 0,
            });
        }
        if outputs.len() == 2
            && let (Some(alpha_shape), Some(fg_shape)) = (
                find_tensor(outputs, "alpha"),
                find_tensor(outputs, "fg_rgb"),
            )
            && output_shape_matches(alpha_shape, &[1, 1, *h, *w])
            && output_shape_matches(fg_shape, &[1, 3, *h, *w])
        {
            return Ok(ModelSpec {
                kind: ModelKind::AlphaForeground,
                size: *h as u32,
                hidden_channels: 0,
            });
        }
    } else if inputs.len() == 5
        && outputs.len() == 3
        && let (
            Some(pixels_shape),
            Some(prev_alpha_shape),
            Some(prev_valid_shape),
            Some(prev_rgb_shape),
            Some(h_prev_shape),
        ) = (
            find_tensor(inputs, "pixels"),
            find_tensor(inputs, "prev_alpha"),
            find_tensor(inputs, "prev_valid"),
            find_tensor(inputs, "prev_rgb"),
            find_tensor(inputs, "h_prev"),
        )
        && let ([1, 3, h, w], [1, c, qh, qw]) = (pixels_shape, h_prev_shape)
        && h == w
        && matches!(*h, 512 | 768 | 1024)
        && h % 4 == 0
        && *c > 0
        && *qh == *h / 4
        && *qw == *w / 4
        && prev_alpha_shape == [1, 1, *h, *w]
        && prev_valid_shape == [1, 1, 1, 1]
        && prev_rgb_shape == [1, 3, *h, *w]
        && let (Some(alpha_shape), Some(fg_shape), Some(h_next_shape)) = (
            find_tensor(outputs, "alpha"),
            find_tensor(outputs, "fg_rgb"),
            find_tensor(outputs, "h_next"),
        )
        && output_shape_matches(alpha_shape, &[1, 1, *h, *w])
        && output_shape_matches(fg_shape, &[1, 3, *h, *w])
        && output_shape_matches(h_next_shape, &[1, *c, *qh, *qw])
    {
        return Ok(ModelSpec {
            kind: ModelKind::VideoTemporal,
            size: *h as u32,
            hidden_channels: *c as usize,
        });
    }

    bail!(
        "Unsupported ONNX graph contract: inputs [{}], outputs [{}]. Supported standalone contracts are: (1) pixels -> alpha (ben3 / omnisam-1024), (2) pixels -> (alpha, fg_rgb) (omnisam-fg-1024), or (3) (pixels, prev_alpha, prev_valid, prev_rgb, h_prev) -> (alpha, fg_rgb, h_next) (omnisam-video-512).",
        format_io_signature(inputs),
        format_io_signature(outputs),
    )
}

fn inspect_model_graph(session: &Session) -> Result<ModelSpec> {
    let mut inputs = Vec::with_capacity(session.inputs().len());
    for input in session.inputs() {
        let ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } = input.dtype()
        else {
            bail!(
                "Expected FP32 tensor for model input '{}', got {:?}",
                input.name(),
                input.dtype()
            );
        };
        inputs.push((input.name(), &shape[..]));
    }
    let mut outputs = Vec::with_capacity(session.outputs().len());
    for output in session.outputs() {
        let ValueType::Tensor {
            ty: TensorElementType::Float32,
            shape,
            ..
        } = output.dtype()
        else {
            bail!(
                "Expected FP32 tensor for model output '{}', got {:?}",
                output.name(),
                output.dtype()
            );
        };
        outputs.push((output.name(), &shape[..]));
    }
    validate_model_io(&inputs, &outputs)
}

fn run_step(
    session: &mut Session,
    spec: ModelSpec,
    video_state: Option<&mut VideoState>,
    pixels: &[f32],
    sequence: bool,
) -> Result<InferenceOutput> {
    let size = spec.size as usize;
    let size_i64 = i64::from(spec.size);
    let pixels_tensor = ort::value::TensorRef::from_array_view(([1, 3, size, size], pixels))?;

    match spec.kind {
        ModelKind::AlphaOnly => {
            let outputs = session.run(ort::inputs!["pixels" => pixels_tensor])?;
            let (alpha_shape, alpha_vals) = outputs["alpha"].try_extract_tensor::<f32>()?;
            ensure!(
                alpha_shape[..] == [1, 1, size_i64, size_i64],
                "Unexpected alpha output shape: {:?}",
                &alpha_shape[..]
            );
            ensure!(
                alpha_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite alpha value"
            );
            Ok(InferenceOutput {
                alpha: alpha_vals.to_vec(),
                fg_delta: None,
            })
        }
        ModelKind::AlphaForeground => {
            let outputs = session.run(ort::inputs!["pixels" => pixels_tensor])?;
            let (alpha_shape, alpha_vals) = outputs["alpha"].try_extract_tensor::<f32>()?;
            ensure!(
                alpha_shape[..] == [1, 1, size_i64, size_i64],
                "Unexpected alpha output shape: {:?}",
                &alpha_shape[..]
            );
            ensure!(
                alpha_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite alpha value"
            );
            let (fg_shape, fg_vals) = outputs["fg_rgb"].try_extract_tensor::<f32>()?;
            ensure!(
                fg_shape[..] == [1, 3, size_i64, size_i64],
                "Unexpected fg_rgb output shape: {:?}",
                &fg_shape[..]
            );
            ensure!(
                fg_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite fg_rgb value"
            );
            let rgb_01 = unnormalize_nchw(pixels, size);
            let fg_delta = fg_delta_from_rgb(fg_vals, &rgb_01);
            Ok(InferenceOutput {
                alpha: alpha_vals.to_vec(),
                fg_delta: Some(fg_delta),
            })
        }
        ModelKind::VideoTemporal => {
            let state =
                video_state.context("Missing temporal video state for VideoTemporal model")?;
            let prev_valid_buf = [if sequence && state.has_prev {
                1.0_f32
            } else {
                0.0_f32
            }];
            let prev_alpha = ort::value::TensorRef::from_array_view((
                [1, 1, state.size, state.size],
                state.prev_alpha.as_slice(),
            ))?;
            let prev_valid =
                ort::value::TensorRef::from_array_view(([1, 1, 1, 1], prev_valid_buf.as_slice()))?;
            let prev_rgb = ort::value::TensorRef::from_array_view((
                [1, 3, state.size, state.size],
                state.prev_rgb.as_slice(),
            ))?;
            let h_prev = ort::value::TensorRef::from_array_view((
                [1, state.hidden_channels, state.quarter, state.quarter],
                state.h_prev.as_slice(),
            ))?;
            let outputs = session.run(ort::inputs![
                "pixels" => pixels_tensor,
                "prev_alpha" => prev_alpha,
                "prev_valid" => prev_valid,
                "prev_rgb" => prev_rgb,
                "h_prev" => h_prev,
            ])?;
            let (alpha_shape, alpha_vals) = outputs["alpha"].try_extract_tensor::<f32>()?;
            ensure!(
                alpha_shape[..] == [1, 1, size_i64, size_i64],
                "Unexpected alpha output shape: {:?}",
                &alpha_shape[..]
            );
            ensure!(
                alpha_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite alpha value"
            );
            let (fg_shape, fg_vals) = outputs["fg_rgb"].try_extract_tensor::<f32>()?;
            ensure!(
                fg_shape[..] == [1, 3, size_i64, size_i64],
                "Unexpected fg_rgb output shape: {:?}",
                &fg_shape[..]
            );
            ensure!(
                fg_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite fg_rgb value"
            );
            let (h_shape, h_vals) = outputs["h_next"].try_extract_tensor::<f32>()?;
            let expected_h = [
                1,
                state.hidden_channels as i64,
                state.quarter as i64,
                state.quarter as i64,
            ];
            ensure!(
                h_shape[..] == expected_h,
                "Unexpected h_next output shape: {:?}",
                &h_shape[..]
            );
            ensure!(
                h_vals.iter().all(|value| value.is_finite()),
                "Model produced a non-finite h_next value"
            );
            let rgb_01 = unnormalize_nchw(pixels, size);
            let fg_delta = fg_delta_from_rgb(fg_vals, &rgb_01);
            let alpha = alpha_vals.to_vec();
            if sequence {
                state
                    .prev_alpha
                    .iter_mut()
                    .zip(&alpha)
                    .for_each(|(dst, &src)| *dst = src.clamp(0.0, 1.0));
                state.prev_rgb = rgb_01;
                state.h_prev = h_vals.to_vec();
                state.has_prev = true;
            }
            Ok(InferenceOutput {
                alpha,
                fg_delta: Some(fg_delta),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_reuse_requires_the_same_input_and_flip_setting() -> Result<()> {
        let mut calls = 0;
        let mut infer = |_: &[f32]| {
            calls += 1;
            Ok((vec![calls as f32], Some(vec![0.1 * calls as f32; 3])))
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
            assert_eq!(mask.fg_delta.as_deref(), Some(&[0.1 * expected; 3][..]));
            previous = Some(mask);
        }
        Ok(())
    }

    #[test]
    fn model_resolution_prefers_omnisam_fg_then_omnisam_then_ben3() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let primary = dir.path().join("primary");
        let secondary = dir.path().join("secondary");
        std::fs::create_dir_all(&primary)?;
        std::fs::create_dir_all(&secondary)?;
        let dirs = [primary.clone(), secondary.clone()];

        // None present -> fallback_dir/ben3-1024.onnx.
        assert_eq!(
            resolve_model_path_in_dirs(None, &dirs, &primary),
            primary.join("ben3-1024.onnx")
        );

        // Secondary omnisam-fg beats missing primary; primary ben3 beats secondary omnisam-fg.
        std::fs::write(secondary.join("omnisam-fg-1024.onnx"), b"fg")?;
        std::fs::write(primary.join("ben3-1024.onnx"), b"ben3")?;
        assert_eq!(
            resolve_model_path_in_dirs(None, &dirs, &primary),
            primary.join("ben3-1024.onnx")
        );

        // In the same dir: omnisam-1024 beats ben3-1024; omnisam-fg-1024 beats omnisam-1024.
        std::fs::write(primary.join("omnisam-1024.onnx"), b"still")?;
        assert_eq!(
            resolve_model_path_in_dirs(None, &dirs, &primary),
            primary.join("omnisam-1024.onnx")
        );
        std::fs::write(primary.join("omnisam-fg-1024.onnx"), b"fg")?;
        assert_eq!(
            resolve_model_path_in_dirs(None, &dirs, &primary),
            primary.join("omnisam-fg-1024.onnx")
        );
        Ok(())
    }

    #[test]
    fn model_resolution_supports_directory_override_and_presets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let primary = dir.path().join("primary");
        let custom_dir = dir.path().join("custom");
        std::fs::create_dir_all(&primary)?;
        std::fs::create_dir_all(&custom_dir)?;
        let dirs = [primary.clone()];

        std::fs::write(primary.join("omnisam-video-512.onnx"), b"video")?;
        std::fs::write(primary.join("ben3-1024.onnx"), b"ben3")?;
        assert_eq!(
            resolve_model_path_in_dirs(Some(PathBuf::from("OmniSAM-Video")), &dirs, &primary),
            primary.join("omnisam-video-512.onnx")
        );
        assert_eq!(
            resolve_model_path_in_dirs(Some(PathBuf::from("ben3")), &dirs, &primary),
            primary.join("ben3-1024.onnx")
        );
        assert_eq!(
            resolve_model_path_in_dirs(Some(PathBuf::from("omnisam-fg")), &dirs, &primary),
            primary.join("omnisam-fg-1024.onnx")
        );

        std::fs::write(custom_dir.join("omnisam-1024.onnx"), b"still")?;
        assert_eq!(
            resolve_model_path_in_dirs(Some(custom_dir.clone()), &dirs, &primary),
            custom_dir.join("omnisam-1024.onnx")
        );
        std::fs::write(custom_dir.join("omnisam-fg-1024.onnx"), b"fg")?;
        assert_eq!(
            resolve_model_path_in_dirs(Some(custom_dir.clone()), &dirs, &primary),
            custom_dir.join("omnisam-fg-1024.onnx")
        );
        Ok(())
    }

    #[test]
    fn validate_model_io_recognizes_still_fg_video_symbolic_dims_and_rejects_fusion_head()
    -> Result<()> {
        let still = validate_model_io(
            &[("pixels", &[1, 3, 1024, 1024])],
            &[("alpha", &[1, -1, 1024, 1024])],
        )?;
        assert_eq!(still.kind, ModelKind::AlphaOnly);
        assert_eq!(still.size, 1024);

        let fg = validate_model_io(
            &[("pixels", &[1, 3, 1024, 1024])],
            &[
                ("alpha", &[1, -1, 1024, 1024]),
                ("fg_rgb", &[1, -1, 1024, 1024]),
            ],
        )?;
        assert_eq!(fg.kind, ModelKind::AlphaForeground);
        assert_eq!(fg.size, 1024);

        let video = validate_model_io(
            &[
                ("pixels", &[1, 3, 512, 512]),
                ("prev_alpha", &[1, 1, 512, 512]),
                ("prev_valid", &[1, 1, 1, 1]),
                ("prev_rgb", &[1, 3, 512, 512]),
                ("h_prev", &[1, 128, 128, 128]),
            ],
            &[
                ("alpha", &[1, -1, 512, 512]),
                ("fg_rgb", &[1, -1, 512, 512]),
                ("h_next", &[-1, -1, -1, -1]),
            ],
        )?;
        assert_eq!(video.kind, ModelKind::VideoTemporal);
        assert_eq!(video.size, 512);
        assert_eq!(video.hidden_channels, 128);

        let fusion_err = validate_model_io(
            &[
                ("x_spatial", &[1, 15, -1, -1]),
                ("ben3_feat_half", &[1, 64, -1, -1]),
                ("ben3_path1", &[1, 256, -1, -1]),
                ("h_prev", &[1, 128, -1, -1]),
            ],
            &[
                ("alpha", &[1, 1, -1, -1]),
                ("fg_rgb", &[1, 3, -1, -1]),
                ("h_next", &[-1, -1, -1, -1]),
            ],
        )
        .unwrap_err();
        assert!(
            fusion_err
                .to_string()
                .contains("Unsupported ONNX graph contract")
        );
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
