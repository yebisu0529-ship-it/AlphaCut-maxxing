use std::{
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
};

use alphacut_maxxing::{
    Backend, BrushStroke, Config, CutOptions, Cutout, DEFAULT_MODEL_BYTES, DownloadOptions,
    DownloadPhase, DownloadProgress, Engine, Job, MAX_STRENGTH, MIN_STRENGTH, ObjectPickMode,
    SUPPORTED_EXTENSIONS, adjust_mask, apply_brush_stroke, discover_models,
    download_default_model_with_options, has_custom_model_override, load_image, menu,
    pick_object_in_mask, quantize_fg_delta_i16, quantize_mask_u16, recompose_and_save_png_with_fg,
    sample_fg_delta_for_dimensions, sample_mask_for_dimensions, sample_mask_u16_for_dimensions,
    settings::{self, AppSettings, CompareMode, PreviewBackground},
    sha256_file_hex,
};
use eframe::egui::{self, Align, Color32, RichText, Sense, TextureHandle, Vec2};

const MAX_MASK_UNDO_STEPS: usize = 12;
const DEFAULT_BRUSH_PERCENT: u8 = 4;

const BACKGROUND: Color32 = Color32::from_rgb(22, 22, 27);
const SURFACE: Color32 = Color32::from_rgb(33, 33, 41);
const BORDER: Color32 = Color32::from_rgb(58, 57, 70);
const TEXT: Color32 = Color32::from_rgb(247, 245, 255);
const MUTED: Color32 = Color32::from_rgb(169, 166, 190);
const ACCENT: Color32 = Color32::from_rgb(210, 192, 255);
const ERROR: Color32 = Color32::from_rgb(255, 159, 163);

/// One more than the 64-image batch limit, so a folder holding more images still
/// triggers the "up to 64 images" notice instead of silently truncating the list.
const DROP_LIMIT: usize = 65;

/// How many directory levels below a dropped folder are searched for images.
const DROP_DEPTH: usize = 3;

struct Batch {
    config: Config,
    /// `(row index, file)` pairs so a retry batch can target a single row.
    items: Vec<(usize, PathBuf)>,
    flip_ensemble: bool,
    strength: i8,
}

/// One unit of work for the inference thread: a full cutout batch, or a cheap
/// re-save of an already-computed mask at a new strength, which never re-runs
/// inference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum MaskTool {
    #[default]
    Inspect,
    KeepObject,
    RemoveObject,
    EraseBrush,
    RestoreBrush,
}

struct ActiveStroke {
    row: usize,
    card_id: egui::Id,
    last_norm: (f32, f32),
    pre_edit: Option<Vec<u16>>,
    changed: bool,
}

enum MaskAction {
    Pick {
        norm_x: f32,
        norm_y: f32,
        shift: bool,
    },
    BrushStart {
        card_id: egui::Id,
        norm_x: f32,
        norm_y: f32,
    },
    BrushMove {
        norm_x: f32,
        norm_y: f32,
    },
    BrushDab {
        norm_x: f32,
        norm_y: f32,
    },
}

enum WorkerRequest {
    DownloadModel,
    Batch(Batch),
    Resave {
        index: usize,
        input: PathBuf,
        expected_source_sha256: Option<String>,
        model_mask: Arc<[u16]>,
        fg_delta: Option<Arc<[i16]>>,
        mask_size: u32,
        strength: i8,
        mask_revision: u64,
    },
}

enum Event {
    DownloadProgress(DownloadProgress),
    DownloadFinished(PathBuf),
    DownloadFailed(String),
    Started(usize),
    Finished(usize, Box<Completed>),
    Failed(usize, String),
    /// A re-save finished with the written output path, strength, and mask revision.
    Resaved(usize, PathBuf, i8, u64),
    ResaveFailed(String),
    Done,
}

struct Completed {
    cutout: Cutout,
    /// SHA-256 hex digest of the source file at inference time so manual re-saves
    /// never pair an earlier mask with a replaced source image.
    source_sha256: Option<String>,
    /// Thumbnails kept as CPU images; GPU textures are uploaded lazily for the
    /// selected row only, see [`Studio::active_textures`].
    original: Option<egui::ColorImage>,
    transparent: Option<egui::ColorImage>,
    /// Raw unpremultiplied <=960px thumbnail of the input, kept so the live
    /// strength preview recomposites exactly like the full-size save.
    original_rgba: Option<image::RgbaImage>,
    /// Active mask resampled to the thumbnail's dimensions.
    thumb_mask: Option<Vec<f32>>,
    /// Learned foreground color residual delta resampled to the thumbnail's dimensions.
    thumb_fg_delta: Option<Vec<[f32; 3]>>,
    /// Original immutable full-resolution quantized model mask.
    model_mask: Arc<[u16]>,
    /// Optional quantized full-resolution learned foreground color residual delta.
    fg_delta: Option<Arc<[i16]>>,
    /// Active edited mask when refined interactively, matching `model_mask` dimensions.
    edited_mask: Option<Vec<u16>>,
    /// Previous `edited_mask` snapshots for undo (`None` returns to `model_mask`).
    undo_stack: Vec<Option<Vec<u16>>>,
    mask_size: u32,
    mask_revision: u64,
    preview_strength: i8,
    preview_mask_revision: u64,
    saved_strength: i8,
    saved_mask_revision: u64,
}

impl Completed {
    fn active_mask(&self) -> &[u16] {
        self.edited_mask.as_deref().unwrap_or(&self.model_mask)
    }

    fn has_mask_edits(&self) -> bool {
        self.edited_mask.is_some()
    }

    fn is_save_dirty(&self, strength: i8) -> bool {
        self.saved_strength != strength || self.saved_mask_revision != self.mask_revision
    }

    fn push_undo(&mut self, snapshot: Option<Vec<u16>>) {
        if self.undo_stack.len() >= MAX_MASK_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snapshot);
    }

    fn refresh_thumb_mask(&mut self) {
        if let Some(rgba) = &self.original_rgba {
            self.thumb_mask = Some(sample_mask_u16_for_dimensions(
                self.active_mask(),
                self.mask_size,
                rgba.width(),
                rgba.height(),
            ));
        }
        self.mask_revision = self.mask_revision.saturating_add(1);
    }

    fn undo_mask(&mut self) -> bool {
        let Some(previous) = self.undo_stack.pop() else {
            return false;
        };
        self.edited_mask = previous;
        self.refresh_thumb_mask();
        true
    }

    fn reset_mask(&mut self) -> bool {
        if self.edited_mask.is_none() {
            return false;
        }
        let snapshot = self.edited_mask.take();
        self.push_undo(snapshot);
        self.refresh_thumb_mask();
        true
    }

    fn apply_brush_step(&mut self, stroke: &BrushStroke) -> bool {
        let changed = if let Some(working) = self.edited_mask.as_mut() {
            apply_brush_stroke(&self.model_mask, working, self.mask_size, stroke)
        } else {
            let mut working = self.model_mask.to_vec();
            let hit = apply_brush_stroke(&self.model_mask, &mut working, self.mask_size, stroke);
            if hit {
                self.edited_mask = Some(working);
            }
            hit
        };
        if changed {
            self.refresh_thumb_mask();
        }
        changed
    }
}

enum Status {
    Queued,
    Running,
    Saved(Box<Completed>),
    Failed(String),
}

struct ImageRow {
    file: PathBuf,
    status: Status,
}

struct Studio {
    config: Config,
    prefs: AppSettings,
    discovered_models: Vec<PathBuf>,
    menu_installed: bool,
    split: f32,
    mask_tool: MaskTool,
    brush_percent: u8,
    active_stroke: Option<ActiveStroke>,
    model_download: Option<DownloadProgress>,
    download_cancel: Arc<AtomicBool>,
    rows: Vec<ImageRow>,
    selected: usize,
    /// GPU textures for the row shown in the preview pane, uploaded lazily so idle
    /// batch rows keep their thumbnails in system memory instead of VRAM.
    active_textures: Option<(usize, Option<TextureHandle>, Option<TextureHandle>)>,
    busy: bool,
    settings: bool,
    notice: Option<(String, Color32)>,
    worker: Sender<WorkerRequest>,
    events: Receiver<Event>,
}

pub fn run() -> eframe::Result {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let files = if args.first().is_some_and(|arg| arg == "--cut") {
        args.into_iter().skip(1).map(PathBuf::from).collect()
    } else {
        Vec::new()
    };
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1024.0, 720.0])
            .with_min_inner_size([660.0, 510.0])
            .with_drag_and_drop(true)
            .with_icon(Arc::new(app_icon())),
        ..Default::default()
    };
    eframe::run_native(
        "AlphaCut-maxxing",
        options,
        Box::new(move |creation| {
            let ctx = &creation.egui_ctx;
            apply_style(ctx);
            let (worker, requests) = mpsc::channel();
            let (updates, events) = mpsc::channel();
            let download_cancel = Arc::new(AtomicBool::new(false));
            let worker_cancel = Arc::clone(&download_cancel);
            let worker_context = ctx.clone();
            thread::spawn(move || {
                process_batches(requests, updates, worker_context, worker_cancel)
            });
            let prefs = settings::load();
            let mut app = Studio {
                config: Config {
                    backend: prefs.backend,
                    model: prefs.model.clone(),
                    ..Config::default()
                },
                prefs,
                discovered_models: discover_models(),
                menu_installed: menu::is_installed(),
                split: 0.5,
                mask_tool: MaskTool::Inspect,
                brush_percent: DEFAULT_BRUSH_PERCENT,
                active_stroke: None,
                model_download: None,
                download_cancel,
                rows: Vec::new(),
                selected: 0,
                active_textures: None,
                busy: false,
                settings: false,
                notice: None,
                worker,
                events,
            };
            app.submit(files);
            Ok(Box::new(app))
        }),
    )
}

impl Studio {
    fn submit(&mut self, files: Vec<PathBuf>) {
        if files.is_empty() || self.busy {
            return;
        }
        if files.len() > 64 {
            self.notice = Some(("Select up to 64 images per batch.".to_owned(), ERROR));
            return;
        }
        self.rows = files
            .iter()
            .map(|file| ImageRow {
                file: file.clone(),
                status: Status::Queued,
            })
            .collect();
        self.selected = 0;
        self.mask_tool = MaskTool::Inspect;
        self.active_stroke = None;
        self.active_textures = None;
        self.notice = None;
        self.download_cancel.store(false, Ordering::Relaxed);
        let items = (0..files.len()).zip(files).collect();
        let batch = Batch {
            config: self.config.clone(),
            items,
            flip_ensemble: self.prefs.flip_ensemble,
            strength: self.prefs.strength,
        };
        self.busy = self.worker.send(WorkerRequest::Batch(batch)).is_ok();
        if !self.busy {
            self.notice = Some((
                "The inference worker stopped. Restart AlphaCut-maxxing".to_owned(),
                ERROR,
            ));
        }
    }

    /// Re-runs one failed row without touching any other row: the row goes back to
    /// [`Status::Queued`], its preview textures are dropped, and a single-item batch
    /// is sent so the worker only redoes that image.
    fn retry_row(&mut self, index: usize) {
        if self.busy || index >= self.rows.len() {
            return;
        }
        let file = self.rows[index].file.clone();
        self.rows[index].status = Status::Queued;
        self.download_cancel.store(false, Ordering::Relaxed);
        if self
            .active_textures
            .as_ref()
            .is_some_and(|(held, _, _)| *held == index)
        {
            self.active_textures = None;
        }
        let batch = Batch {
            config: self.config.clone(),
            items: vec![(index, file)],
            flip_ensemble: self.prefs.flip_ensemble,
            strength: self.prefs.strength,
        };
        self.busy = self.worker.send(WorkerRequest::Batch(batch)).is_ok();
        if !self.busy {
            self.notice = Some((
                "The inference worker stopped. Restart AlphaCut-maxxing".to_owned(),
                ERROR,
            ));
        }
    }

    /// Applies worker events. If the worker channel disconnects after a panic or shutdown,
    /// every still-pending row is failed instead of hanging forever.
    fn drain_events(&mut self) {
        loop {
            match self.events.try_recv() {
                Ok(event) => match event {
                    Event::DownloadProgress(progress) => {
                        self.model_download = Some(progress);
                    }
                    Event::DownloadFinished(path) => {
                        self.model_download = None;
                        self.discovered_models = discover_models();
                        self.notice = Some((
                            format!(
                                "Downloaded verified BEN3 model to {}",
                                alphacut_maxxing::strip_windows_verbatim(path).display()
                            ),
                            ACCENT,
                        ));
                    }
                    Event::DownloadFailed(error) => {
                        self.model_download = None;
                        self.notice = Some((error, ERROR));
                    }
                    Event::Started(index) => {
                        if let Some(row) = self.rows.get_mut(index) {
                            row.status = Status::Running;
                        }
                    }
                    Event::Finished(index, completed) => {
                        if let Some(row) = self.rows.get_mut(index) {
                            row.status = Status::Saved(completed);
                        }
                    }
                    Event::Failed(index, error) => {
                        if let Some(row) = self.rows.get_mut(index) {
                            row.status = Status::Failed(error);
                        }
                    }
                    Event::Resaved(index, output, strength, revision) => {
                        if let Some(row) = self.rows.get_mut(index)
                            && let Status::Saved(saved) = &mut row.status
                        {
                            saved.cutout.output = output;
                            saved.saved_strength = strength;
                            saved.saved_mask_revision = revision;
                        }
                        self.notice = Some(("Saved adjusted PNG.".to_owned(), ACCENT));
                    }
                    Event::ResaveFailed(error) => {
                        // The previously saved PNG and the row state stay untouched.
                        self.notice = Some((error, ERROR));
                    }
                    Event::Done => {
                        self.busy = false;
                        self.model_download = None;
                    }
                },
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    for row in &mut self.rows {
                        if matches!(row.status, Status::Queued | Status::Running) {
                            row.status =
                                Status::Failed("Inference worker stopped unexpectedly.".to_owned());
                        }
                    }
                    self.model_download = None;
                    self.busy = false;
                    break;
                }
            }
        }
    }

    fn start_model_download(&mut self) {
        if self.busy {
            return;
        }
        self.notice = None;
        self.download_cancel.store(false, Ordering::Relaxed);
        self.model_download = Some(DownloadProgress {
            phase: DownloadPhase::Downloading,
            downloaded_bytes: 0,
            total_bytes: DEFAULT_MODEL_BYTES,
        });
        self.busy = self.worker.send(WorkerRequest::DownloadModel).is_ok();
        if !self.busy {
            self.model_download = None;
            self.notice = Some((
                "The inference worker stopped. Restart AlphaCut-maxxing".to_owned(),
                ERROR,
            ));
        }
    }

    fn draw_download_status(&self, ui: &mut egui::Ui, width: f32) {
        let Some(progress) = self.model_download else {
            return;
        };
        let label = match progress.phase {
            DownloadPhase::Downloading => {
                let got_mb = progress.downloaded_bytes as f64 / (1024.0 * 1024.0);
                let total_mb = progress.total_bytes as f64 / (1024.0 * 1024.0);
                let pct = (progress.fraction() * 100.0).floor() as u32;
                format!("Downloading BEN3 model... {got_mb:.1} / {total_mb:.1} MiB ({pct}%)")
            }
            DownloadPhase::Verifying => "Verifying SHA-256 checksum...".to_owned(),
        };
        ui.horizontal(|ui| {
            ui.add_sized(
                [width, 20.0],
                egui::ProgressBar::new(progress.fraction())
                    .text(label)
                    .animate(true),
            );
            if matches!(progress.phase, DownloadPhase::Downloading) && ui.button("Cancel").clicked()
            {
                self.download_cancel.store(true, Ordering::Relaxed);
            }
        });
    }

    fn choose_files(&mut self) {
        if let Some(files) = rfd::FileDialog::new()
            .add_filter("Images", SUPPORTED_EXTENSIONS)
            .pick_files()
        {
            self.submit(files);
        }
    }

    /// Persists the current preferences, keeps the engine config in sync, and shows a
    /// visible error instead of silently dropping the change when the save fails.
    fn save_prefs(&mut self) {
        self.config.backend = self.prefs.backend;
        self.config.model = self.prefs.model.clone();
        if let Err(error) = settings::save(&self.prefs) {
            self.notice = Some((format!("Failed to save settings: {error:#}"), ERROR));
        }
    }

    fn settings(&mut self, ui: &mut egui::Ui) {
        card().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Device");
                for (backend, name) in [
                    (Backend::Auto, "Auto"),
                    (Backend::Cpu, "CPU"),
                    (Backend::Gpu, "GPU"),
                ] {
                    ui.add_enabled_ui(!self.busy, |ui| {
                        if ui
                            .selectable_value(&mut self.prefs.backend, backend, name)
                            .clicked()
                        {
                            self.save_prefs();
                        }
                    });
                }
            });
            ui.add_space(8.0);
            if ui
                .checkbox(
                    &mut self.prefs.flip_ensemble,
                    "High-precision edges (2x flip ensemble)",
                )
                .changed()
            {
                self.save_prefs();
            }
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                ui.strong("Strength");
                if strength_slider(ui, &mut self.prefs.strength) {
                    self.save_prefs();
                }
            });
            ui.add_space(8.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(!self.busy, egui::Button::new("Choose ONNX model"))
                    .clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("ONNX model", &["onnx"])
                        .pick_file()
                {
                    self.prefs.model = Some(path);
                    self.save_prefs();
                }
                if self.prefs.model.is_some()
                    && ui
                        .add_enabled(!self.busy, egui::Button::new("Reset default"))
                        .clicked()
                {
                    self.prefs.model = None;
                    self.save_prefs();
                }
                if !self.config.model_path().is_ok_and(|path| path.is_file())
                    && !has_custom_model_override(self.config.model.as_deref())
                    && self.model_download.is_none()
                    && ui
                        .add_enabled(
                            !self.busy,
                            egui::Button::new("Download default model (412 MiB)"),
                        )
                        .clicked()
                {
                    self.start_model_download();
                }
                let name = self
                    .config
                    .model_path()
                    .ok()
                    .filter(|path| path.is_file())
                    .and_then(|path| {
                        path.file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                    })
                    .unwrap_or_else(|| {
                        if has_custom_model_override(self.config.model.as_deref()) {
                            "Custom model not found".to_owned()
                        } else {
                            "Model not downloaded yet".to_owned()
                        }
                    });
                ui.label(RichText::new(name).color(MUTED));
            });
            if !self.discovered_models.is_empty() {
                let discovered = self.discovered_models.clone();
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Detected").color(MUTED));
                    ui.add_enabled_ui(!self.busy, |ui| {
                        if ui
                            .selectable_label(self.prefs.model.is_none(), "Auto")
                            .clicked()
                        {
                            self.prefs.model = None;
                            self.save_prefs();
                        }
                        for path in discovered {
                            let selected = self.prefs.model.as_deref() == Some(path.as_path());
                            if ui
                                .selectable_label(selected, filename(&path))
                                .on_hover_text(path.display().to_string())
                                .clicked()
                            {
                                self.prefs.model = Some(path);
                                self.save_prefs();
                            }
                        }
                    });
                });
            }
            if self.model_download.is_some() {
                ui.add_space(6.0);
                self.draw_download_status(ui, 360.0);
            } else if !self.config.model_path().is_ok_and(|path| path.is_file())
                && !has_custom_model_override(self.config.model.as_deref())
            {
                ui.label(
                    RichText::new(
                        "Includes Meta DINOv3 weights (DINOv3.md is saved beside the model).",
                    )
                    .color(MUTED)
                    .size(11.5),
                );
            }
            ui.add_space(8.0);
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.strong(menu::platform_menu_name());
                ui.label(
                    RichText::new(if self.menu_installed {
                        "Installed"
                    } else {
                        "Not installed"
                    })
                    .color(if self.menu_installed { ACCENT } else { MUTED }),
                );
            });

            #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
            {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button(format!("Add {}…", menu::platform_menu_name()))
                        .clicked()
                    {
                        let result = std::env::current_exe()
                            .map_err(anyhow::Error::from)
                            .and_then(|exe| {
                                let exe = alphacut_maxxing::strip_windows_verbatim(
                                    std::fs::canonicalize(&exe).unwrap_or(exe),
                                );
                                #[cfg(target_os = "macos")]
                                anyhow::ensure!(
                                    !exe.to_string_lossy().contains("/AppTranslocation/"),
                                    "Move AlphaCut-maxxing.app to Applications before adding the Quick Action."
                                );
                                menu::install(&exe)
                            });
                        self.menu_installed = menu::is_installed();
                        self.notice = Some(match result {
                            Ok(()) => (format!("{} added.", menu::platform_menu_name()), ACCENT),
                            Err(error) => (format!("{error:#}"), ERROR),
                        });
                    }
                    if ui
                        .button(format!("Remove {}…", menu::platform_menu_name()))
                        .clicked()
                    {
                        let result = menu::uninstall();
                        self.menu_installed = menu::is_installed();
                        self.notice = Some(match result {
                            Ok(()) => (format!("{} removed.", menu::platform_menu_name()), ACCENT),
                            Err(error) => (format!("{error:#}"), ERROR),
                        });
                    }
                });
                ui.label(RichText::new(menu::install_hint()).color(MUTED).size(12.0));
            }

            #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
            {
                ui.label(RichText::new(menu::install_hint()).color(MUTED).size(12.0));
            }
        });
    }

    fn empty(&mut self, ui: &mut egui::Ui, dragging: bool, height: f32) {
        let border = if dragging { ACCENT } else { BORDER };
        card()
            .stroke(egui::Stroke::new(1.0_f32, border))
            .show(ui, |ui| {
                ui.set_min_height(height);
                ui.vertical_centered(|ui| {
                    ui.add_space((height * 0.2).clamp(26.0, 90.0));
                    let (icon, _) = ui.allocate_exact_size(Vec2::splat(52.0), Sense::hover());
                    let painter = ui.painter();
                    painter.rect_filled(icon, 12, Color32::from_rgb(57, 48, 78));
                    let square = egui::Rect::from_center_size(icon.center(), Vec2::splat(24.0));
                    painter.rect_stroke(
                        square,
                        4,
                        egui::Stroke::new(1.5_f32, ACCENT),
                        egui::StrokeKind::Inside,
                    );
                    for y in 0..3 {
                        for x in 0..3 {
                            if (x + y) % 2 == 0 {
                                let cell = egui::Rect::from_min_size(
                                    square.min
                                        + Vec2::new(3.0 + x as f32 * 6.0, 3.0 + y as f32 * 6.0),
                                    Vec2::splat(6.0),
                                );
                                painter.rect_filled(cell, 1, ACCENT);
                            }
                        }
                    }
                    ui.add_space(16.0);
                    ui.heading(RichText::new("Drop images here").size(26.0).strong());
                    ui.label(
                        RichText::new("Transparent PNGs are saved beside your originals.")
                            .color(MUTED),
                    );
                    ui.add_space(18.0);
                    if primary(ui, "Choose images").clicked() {
                        self.choose_files();
                    }
                    ui.add_space(10.0);
                    ui.label(
                        RichText::new("PNG, JPEG, WebP, BMP, TIFF")
                            .color(MUTED)
                            .size(12.0),
                    );
                    if self.model_download.is_some() {
                        ui.add_space(14.0);
                        self.draw_download_status(ui, 360.0);
                    } else if !self.config.model_path().is_ok_and(|path| path.is_file())
                        && !has_custom_model_override(self.config.model.as_deref())
                    {
                        ui.add_space(14.0);
                        if ui
                            .add_enabled(
                                !self.busy,
                                egui::Button::new("Download BEN3 model (412 MiB)"),
                            )
                            .clicked()
                        {
                            self.start_model_download();
                        }
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(
                                "Or choose or drop images to download automatically on first run.",
                            )
                            .color(MUTED)
                            .size(12.0),
                        );
                        ui.label(
                            RichText::new(
                                "Includes Meta DINOv3 weights (DINOv3.md is saved beside the model).",
                            )
                            .color(MUTED)
                            .size(11.5),
                        );
                    }
                });
            });
    }

    fn results(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let (complete, failed) = self
            .rows
            .iter()
            .fold((0, 0), |(complete, failed), row| match row.status {
                Status::Saved { .. } => (complete + 1, failed),
                Status::Failed(_) => (complete, failed + 1),
                _ => (complete, failed),
            });
        ui.horizontal(|ui| {
            ui.strong(format!("{complete} / {} saved", self.rows.len()));
            if failed > 0 {
                ui.label(RichText::new(format!("{failed} failed")).color(ERROR));
            }
            if self.busy {
                ui.spinner();
            }
            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add_enabled(!self.busy, primary_button("Choose images"))
                    .clicked()
                {
                    self.choose_files();
                }
            });
        });
        ui.add_space(8.0);
        if self.rows.len() > 1 {
            let prev_selected = self.selected;
            egui::ScrollArea::horizontal()
                .id_salt("batch")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        for (index, row) in self.rows.iter().enumerate() {
                            let label = filename(&row.file);
                            let short = if label.chars().count() > 26 {
                                format!("{}…", label.chars().take(25).collect::<String>())
                            } else {
                                label.to_owned()
                            };
                            ui.selectable_value(&mut self.selected, index, short)
                                .on_hover_text(label);
                        }
                    });
                });
            if self.selected != prev_selected {
                self.finish_active_stroke();
            }
            ui.add_space(8.0);
        }
        let selected = self.selected;
        let stroke_finished_this_frame =
            self.active_stroke.is_some() && !ctx.input(|input| input.pointer.primary_down());
        if stroke_finished_this_frame {
            self.finish_active_stroke();
        }
        // Live strength and mask preview: when the strength slider or interactive
        // mask changed since this row's preview was drawn, recomposite the stored
        // <=960px thumbnail pixels cleanly on CPU and drop GPU textures for re-upload.
        if let Status::Saved(saved) = &mut self.rows[selected].status
            && (saved.preview_strength != self.prefs.strength
                || saved.preview_mask_revision != saved.mask_revision)
        {
            saved.transparent = compose_preview_thumbnail(
                saved.original_rgba.as_ref(),
                saved.thumb_mask.as_deref(),
                saved.thumb_fg_delta.as_deref(),
                self.prefs.strength,
            );
            saved.preview_strength = self.prefs.strength;
            saved.preview_mask_revision = saved.mask_revision;
            self.active_textures = None;
        }
        // Upload GPU textures for the selected row only, and only once per selection,
        // so the other rows keep their thumbnails in system memory instead of VRAM.
        let (original, transparent) = match &self.rows[selected].status {
            Status::Saved(saved) => {
                if self
                    .active_textures
                    .as_ref()
                    .is_none_or(|(index, _, _)| *index != selected)
                {
                    self.active_textures = Some((
                        selected,
                        saved.original.as_ref().map(|image| {
                            ctx.load_texture(
                                "original",
                                image.clone(),
                                egui::TextureOptions::LINEAR,
                            )
                        }),
                        saved.transparent.as_ref().map(|image| {
                            ctx.load_texture("cutout", image.clone(), egui::TextureOptions::LINEAR)
                        }),
                    ));
                }
                match self.active_textures.as_ref() {
                    Some((_, original, transparent)) => (original.as_ref(), transparent.as_ref()),
                    None => (None, None),
                }
            }
            _ => {
                self.active_textures = None;
                (None, None)
            }
        };
        let row = &self.rows[self.selected];
        ui.label(RichText::new(filename(&row.file)).color(MUTED));
        ui.add_space(6.0);
        let mut save_settings = false;
        let mut resave_request: Option<WorkerRequest> = None;
        let mut finish_stroke_requested = false;
        let mut undo_requested = !self.busy
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z));
        let mut reset_requested = false;
        let mut mask_actions = Vec::new();
        let active_stroke_card = self.active_stroke.as_ref().map(|stroke| stroke.card_id);
        match &row.status {
            Status::Saved(saved) => {
                let cutout = &saved.cutout;
                ui.horizontal_wrapped(|ui| {
                    ui.strong(format!("{} × {}", cutout.width, cutout.height));
                    ui.label(
                        RichText::new(format!(
                            "{} · {} ms",
                            cutout.device.label(),
                            cutout.elapsed_ms
                        ))
                        .color(ACCENT),
                    );
                    if cutout.fg_decontaminated {
                        ui.label(RichText::new("FG decontam").color(ACCENT));
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Compare").color(MUTED));
                    for (mode, name) in [
                        (CompareMode::SideBySide, "Side-by-side"),
                        (CompareMode::SplitSlider, "Split slider"),
                    ] {
                        if ui
                            .selectable_value(&mut self.prefs.compare_mode, mode, name)
                            .clicked()
                        {
                            save_settings = true;
                        }
                    }
                    ui.separator();
                    ui.label(RichText::new("Backdrop").color(MUTED));
                    for (backdrop, name) in [
                        (PreviewBackground::Checkerboard, "Checker"),
                        (PreviewBackground::Dark, "Dark"),
                        (PreviewBackground::Light, "Light"),
                        (PreviewBackground::Green, "Green"),
                    ] {
                        if ui
                            .selectable_value(&mut self.prefs.preview_bg, backdrop, name)
                            .clicked()
                        {
                            save_settings = true;
                        }
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Strength").color(MUTED));
                    if strength_slider(ui, &mut self.prefs.strength) {
                        save_settings = true;
                    }
                    if saved.is_save_dirty(self.prefs.strength)
                        && ui
                            .add_enabled(!self.busy, egui::Button::new("Save adjusted PNG"))
                            .clicked()
                    {
                        resave_request = Some(WorkerRequest::Resave {
                            index: selected,
                            input: cutout.input.clone(),
                            expected_source_sha256: saved.source_sha256.clone(),
                            model_mask: Arc::from(saved.active_mask()),
                            fg_delta: saved.fg_delta.clone(),
                            mask_size: saved.mask_size,
                            strength: self.prefs.strength,
                            mask_revision: saved.mask_revision,
                        });
                    }
                });
                ui.add_space(6.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Mask").color(MUTED));
                    for (tool, name) in [
                        (MaskTool::Inspect, "View"),
                        (MaskTool::KeepObject, "Keep object"),
                        (MaskTool::RemoveObject, "Remove object"),
                        (MaskTool::EraseBrush, "Erase"),
                        (MaskTool::RestoreBrush, "Restore"),
                    ] {
                        if ui
                            .selectable_value(&mut self.mask_tool, tool, name)
                            .clicked()
                        {
                            finish_stroke_requested = true;
                        }
                    }
                    if matches!(
                        self.mask_tool,
                        MaskTool::EraseBrush | MaskTool::RestoreBrush
                    ) {
                        ui.separator();
                        ui.label(RichText::new("Brush").color(MUTED));
                        ui.add(
                            egui::Slider::new(&mut self.brush_percent, 1..=14)
                                .suffix("%")
                                .show_value(true),
                        );
                    }
                    if !saved.undo_stack.is_empty()
                        && ui
                            .add_enabled(!self.busy, egui::Button::new("Undo"))
                            .clicked()
                    {
                        undo_requested = true;
                    }
                    if saved.has_mask_edits()
                        && ui
                            .add_enabled(!self.busy, egui::Button::new("Reset mask"))
                            .clicked()
                    {
                        reset_requested = true;
                    }
                });
                if let Some(hint) = mask_tool_hint(self.mask_tool) {
                    ui.label(RichText::new(hint).color(MUTED).size(12.0));
                }
                ui.add_space(6.0);
                let original_bg = if self.prefs.preview_bg == PreviewBackground::Dark {
                    PreviewBackground::Dark
                } else {
                    PreviewBackground::Checkerboard
                };
                let preview_height = (ui.available_height() - 224.0).clamp(140.0, 390.0);
                let mut mask_ui = MaskInteraction {
                    tool: self.mask_tool,
                    brush_percent: self.brush_percent,
                    card_id: egui::Id::new("mask-original"),
                    active_card: active_stroke_card,
                    allow_dab: !stroke_finished_this_frame,
                    actions: &mut mask_actions,
                };
                match self.prefs.compare_mode {
                    CompareMode::SideBySide => {
                        ui.columns(2, |columns| {
                            preview(
                                &mut columns[0],
                                "Original",
                                original,
                                original_bg,
                                preview_height,
                                &mut mask_ui,
                            );
                            mask_ui.card_id = egui::Id::new("mask-transparent");
                            preview(
                                &mut columns[1],
                                "Transparent PNG",
                                transparent,
                                self.prefs.preview_bg,
                                preview_height,
                                &mut mask_ui,
                            );
                        });
                    }
                    CompareMode::SplitSlider => {
                        mask_ui.card_id = egui::Id::new("mask-split");
                        split_preview(
                            ui,
                            &mut self.split,
                            self.prefs.preview_bg,
                            original,
                            transparent,
                            preview_height,
                            &mut mask_ui,
                        );
                    }
                }
                ui.add_space(12.0);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Open output folder").clicked()
                        && let Err(error) = reveal_output(&cutout.output)
                    {
                        self.notice = Some((format!("{error:#}"), ERROR));
                    }
                    if ui.button("Copy output path").clicked() {
                        ui.ctx().copy_text(cutout.output.display().to_string());
                    }
                });
                ui.label(
                    RichText::new(cutout.output.display().to_string())
                        .color(MUTED)
                        .size(12.0),
                );
                if let Some(message) = &cutout.fallback {
                    ui.label(RichText::new("GPU unavailable. Processed on CPU.").color(MUTED))
                        .on_hover_text(message);
                }
            }
            Status::Queued => {
                if self.model_download.is_some() {
                    self.draw_download_status(ui, 360.0);
                } else {
                    ui.label(RichText::new("Waiting to process").color(MUTED));
                }
            }
            Status::Running => {
                if self.model_download.is_some() {
                    self.draw_download_status(ui, 360.0);
                } else {
                    ui.label(RichText::new("Removing background…").color(MUTED));
                }
            }
            Status::Failed(error) => {
                ui.colored_label(ERROR, error);
                if !self.busy && ui.button("Retry").clicked() {
                    self.retry_row(self.selected);
                }
            }
        }
        if finish_stroke_requested {
            self.finish_active_stroke();
        }
        if undo_requested {
            self.finish_active_stroke();
            if let Some(row) = self.rows.get_mut(selected)
                && let Status::Saved(saved) = &mut row.status
                && saved.undo_mask()
            {
                ctx.request_repaint();
            }
        } else if reset_requested {
            self.finish_active_stroke();
            if let Some(row) = self.rows.get_mut(selected)
                && let Status::Saved(saved) = &mut row.status
                && saved.reset_mask()
            {
                ctx.request_repaint();
            }
        } else if !mask_actions.is_empty() && self.apply_mask_actions(selected, mask_actions) {
            ctx.request_repaint();
        }
        if save_settings {
            self.save_prefs();
            ctx.request_repaint();
        }
        if let Some(request) = resave_request {
            self.busy = self.worker.send(request).is_ok();
            if self.busy {
                self.notice = None;
                ctx.request_repaint();
            } else {
                self.notice = Some((
                    "The inference worker stopped. Restart AlphaCut-maxxing".to_owned(),
                    ERROR,
                ));
            }
        }
    }

    fn finish_active_stroke(&mut self) {
        let Some(stroke) = self.active_stroke.take() else {
            return;
        };
        if stroke.changed
            && let Some(row) = self.rows.get_mut(stroke.row)
            && let Status::Saved(saved) = &mut row.status
        {
            saved.push_undo(stroke.pre_edit);
        }
    }

    fn apply_mask_actions(&mut self, index: usize, actions: Vec<MaskAction>) -> bool {
        let tool = self.mask_tool;
        let radius_norm = f32::from(self.brush_percent) / 100.0;
        let mut mutated = false;
        for action in actions {
            match action {
                MaskAction::Pick {
                    norm_x,
                    norm_y,
                    shift,
                } => {
                    self.finish_active_stroke();
                    let mode = match tool {
                        MaskTool::KeepObject if shift => ObjectPickMode::AddFromBase,
                        MaskTool::KeepObject => ObjectPickMode::KeepOnly,
                        MaskTool::RemoveObject => ObjectPickMode::Remove,
                        _ => continue,
                    };
                    if let Some(row) = self.rows.get_mut(index)
                        && let Status::Saved(saved) = &mut row.status
                    {
                        let snapshot = saved.edited_mask.clone();
                        let mut working = snapshot
                            .clone()
                            .unwrap_or_else(|| saved.model_mask.to_vec());
                        if pick_object_in_mask(
                            &saved.model_mask,
                            &mut working,
                            saved.mask_size,
                            norm_x,
                            norm_y,
                            mode,
                        ) {
                            saved.push_undo(snapshot);
                            saved.edited_mask = Some(working);
                            saved.refresh_thumb_mask();
                            mutated = true;
                        }
                    }
                }
                MaskAction::BrushStart {
                    card_id,
                    norm_x,
                    norm_y,
                } => {
                    self.finish_active_stroke();
                    let erase = match tool {
                        MaskTool::EraseBrush => true,
                        MaskTool::RestoreBrush => false,
                        _ => continue,
                    };
                    if let Some(row) = self.rows.get_mut(index)
                        && let Status::Saved(saved) = &mut row.status
                    {
                        let snapshot = saved.edited_mask.clone();
                        let stroke = BrushStroke {
                            from: (norm_x, norm_y),
                            to: (norm_x, norm_y),
                            radius_norm,
                            image_width: saved.cutout.width.max(1),
                            image_height: saved.cutout.height.max(1),
                            erase,
                        };
                        let changed = saved.apply_brush_step(&stroke);
                        if changed {
                            mutated = true;
                        }
                        self.active_stroke = Some(ActiveStroke {
                            row: index,
                            card_id,
                            last_norm: (norm_x, norm_y),
                            pre_edit: snapshot,
                            changed,
                        });
                    }
                }
                MaskAction::BrushMove { norm_x, norm_y } => {
                    let erase = match tool {
                        MaskTool::EraseBrush => true,
                        MaskTool::RestoreBrush => false,
                        _ => continue,
                    };
                    let Some(active) = &mut self.active_stroke else {
                        continue;
                    };
                    if active.row != index {
                        continue;
                    }
                    let delta = (norm_x - active.last_norm.0).hypot(norm_y - active.last_norm.1);
                    if delta < 1e-4 {
                        continue;
                    }
                    let from = active.last_norm;
                    active.last_norm = (norm_x, norm_y);
                    if let Some(row) = self.rows.get_mut(index)
                        && let Status::Saved(saved) = &mut row.status
                    {
                        let stroke = BrushStroke {
                            from,
                            to: (norm_x, norm_y),
                            radius_norm,
                            image_width: saved.cutout.width.max(1),
                            image_height: saved.cutout.height.max(1),
                            erase,
                        };
                        if saved.apply_brush_step(&stroke) {
                            active.changed = true;
                            mutated = true;
                        }
                    }
                }
                MaskAction::BrushDab { norm_x, norm_y } => {
                    self.finish_active_stroke();
                    let erase = match tool {
                        MaskTool::EraseBrush => true,
                        MaskTool::RestoreBrush => false,
                        _ => continue,
                    };
                    if let Some(row) = self.rows.get_mut(index)
                        && let Status::Saved(saved) = &mut row.status
                    {
                        let snapshot = saved.edited_mask.clone();
                        let stroke = BrushStroke {
                            from: (norm_x, norm_y),
                            to: (norm_x, norm_y),
                            radius_norm,
                            image_width: saved.cutout.width.max(1),
                            image_height: saved.cutout.height.max(1),
                            erase,
                        };
                        if saved.apply_brush_step(&stroke) {
                            saved.push_undo(snapshot);
                            mutated = true;
                        }
                    }
                }
            }
        }
        mutated
    }
}

impl eframe::App for Studio {
    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.download_cancel.store(true, Ordering::Relaxed);
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_events();
        if self.busy {
            ctx.request_repaint_after(std::time::Duration::from_millis(80));
        }
        let (dropped, dragging) = ctx.input(|input| {
            let dropped: Vec<PathBuf> = input
                .raw
                .dropped_files
                .iter()
                .filter_map(|file| file.path.clone())
                .collect();
            (dropped, !input.raw.hovered_files.is_empty())
        });
        if !dropped.is_empty() {
            if self.busy {
                self.notice = Some(("Wait for the current batch to finish.".to_owned(), MUTED));
            } else {
                let expanded = collect_dropped_images(&dropped);
                if expanded.is_empty() {
                    self.notice = Some(("No supported images found.".to_owned(), MUTED));
                } else {
                    self.submit(expanded);
                }
            }
        }
        if !self.busy
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::COMMAND, egui::Key::O))
        {
            self.choose_files();
        }
        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(BACKGROUND).inner_margin(24.0))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(RichText::new("AlphaCut-maxxing").size(30.0).strong());
                    ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                        if ui.toggle_value(&mut self.settings, "Settings").clicked()
                            && self.settings
                        {
                            self.discovered_models = discover_models();
                        }
                    });
                });
                ui.label(RichText::new("Local background removal").color(MUTED));
                ui.add_space(14.0);
                let workspace_height = ui.available_height();
                egui::ScrollArea::vertical()
                    .id_salt("workspace")
                    .show(ui, |ui| {
                        if self.settings {
                            self.settings(ui);
                            ui.add_space(12.0);
                        }
                        if let Some((notice, color)) = &self.notice {
                            ui.colored_label(*color, notice);
                            ui.add_space(8.0);
                        }
                        if self.rows.is_empty() {
                            let height =
                                workspace_height - if self.settings { 300.0 } else { 48.0 };
                            self.empty(ui, dragging, height.max(250.0));
                        } else {
                            self.results(ui, ctx);
                        }
                    });
            });
    }
}

/// Inference thread. [`WorkerRequest::Batch`] items run through the model and keep
/// the full-resolution quantized mask, so a later [`WorkerRequest::Resave`] can
/// rewrite the PNG at a new strength without re-running inference.
fn process_batches(
    requests: Receiver<WorkerRequest>,
    updates: Sender<Event>,
    ctx: egui::Context,
    download_cancel: Arc<AtomicBool>,
) {
    let send = |event| {
        let connected = updates.send(event).is_ok();
        ctx.request_repaint();
        connected
    };
    let mut warm: Option<(Config, Engine)> = None;
    for request in requests {
        match request {
            WorkerRequest::DownloadModel => {
                match download_default_model_with_options(
                    None,
                    DownloadOptions {
                        cancel: Some(&download_cancel),
                        hide_console: true,
                    },
                    |progress| {
                        let _ = send(Event::DownloadProgress(progress));
                    },
                ) {
                    Ok(path) => {
                        if !send(Event::DownloadFinished(path)) {
                            return;
                        }
                    }
                    Err(error) => {
                        if !send(Event::DownloadFailed(format!("{error:#}"))) {
                            return;
                        }
                    }
                }
                if !send(Event::Done) {
                    return;
                }
            }
            WorkerRequest::Batch(batch) => {
                let mut load_error = None;
                for (index, input) in batch.items {
                    if !send(Event::Started(index)) {
                        return;
                    }
                    if warm
                        .as_ref()
                        .is_none_or(|(config, _)| config != &batch.config)
                        && load_error.is_none()
                    {
                        warm = None;
                        if !batch.config.model_path().is_ok_and(|path| path.is_file())
                            && !has_custom_model_override(batch.config.model.as_deref())
                        {
                            match download_default_model_with_options(
                                None,
                                DownloadOptions {
                                    cancel: Some(&download_cancel),
                                    hide_console: true,
                                },
                                |progress| {
                                    let _ = send(Event::DownloadProgress(progress));
                                },
                            ) {
                                Ok(path) => {
                                    if !send(Event::DownloadFinished(path)) {
                                        return;
                                    }
                                }
                                Err(error) => {
                                    let message = format!("{error:#}");
                                    let _ = send(Event::DownloadFailed(message.clone()));
                                    load_error = Some(message);
                                }
                            }
                        }
                        if load_error.is_none() {
                            match Engine::open(batch.config.clone()) {
                                Ok(engine) => warm = Some((batch.config.clone(), engine)),
                                Err(error) => load_error = Some(format!("{error:#}")),
                            }
                        }
                    }
                    let event = if let Some((_, engine)) = warm.as_mut() {
                        let job = Job {
                            input,
                            output: None,
                        };
                        match engine.cut_with_outputs(
                            &job,
                            CutOptions {
                                flip_ensemble: batch.flip_ensemble,
                                strength: batch.strength,
                                sequence: false,
                            },
                        ) {
                            Ok(outputs) => {
                                let cutout = outputs.cutout;
                                let mask_size = outputs.model_size;
                                let source_sha256 = sha256_file_hex(&cutout.input).ok();
                                let original_rgba = thumbnail_rgba(&cutout.input);
                                let original = original_rgba.as_ref().map(color_image_from_rgba);
                                let thumb_mask = original_rgba.as_ref().map(|rgba| {
                                    sample_mask_for_dimensions(
                                        &outputs.alpha,
                                        mask_size,
                                        rgba.width(),
                                        rgba.height(),
                                    )
                                });
                                let thumb_fg_delta =
                                    outputs.fg_delta.as_deref().and_then(|delta| {
                                        original_rgba.as_ref().map(|rgba| {
                                            sample_fg_delta_for_dimensions(
                                                delta,
                                                mask_size,
                                                rgba.width(),
                                                rgba.height(),
                                            )
                                        })
                                    });
                                let transparent = compose_preview_thumbnail(
                                    original_rgba.as_ref(),
                                    thumb_mask.as_deref(),
                                    thumb_fg_delta.as_deref(),
                                    batch.strength,
                                );
                                let model_mask = Arc::from(quantize_mask_u16(&outputs.alpha));
                                let fg_delta = outputs
                                    .fg_delta
                                    .as_deref()
                                    .map(|delta| Arc::from(quantize_fg_delta_i16(delta)));
                                Event::Finished(
                                    index,
                                    Box::new(Completed {
                                        cutout,
                                        source_sha256,
                                        original,
                                        transparent,
                                        original_rgba,
                                        thumb_mask,
                                        thumb_fg_delta,
                                        model_mask,
                                        fg_delta,
                                        edited_mask: None,
                                        undo_stack: Vec::new(),
                                        mask_size,
                                        mask_revision: 0,
                                        preview_strength: batch.strength,
                                        preview_mask_revision: 0,
                                        saved_strength: batch.strength,
                                        saved_mask_revision: 0,
                                    }),
                                )
                            }
                            Err(error) => Event::Failed(index, format!("{error:#}")),
                        }
                    } else {
                        Event::Failed(index, load_error.clone().unwrap_or_default())
                    };
                    if !send(event) {
                        return;
                    }
                }
                if !send(Event::Done) {
                    return;
                }
            }
            WorkerRequest::Resave {
                index,
                input,
                expected_source_sha256,
                model_mask,
                fg_delta,
                mask_size,
                strength,
                mask_revision,
            } => {
                let event = if let Some(expected) = expected_source_sha256
                    && sha256_file_hex(&input).ok().as_deref() != Some(expected.as_str())
                {
                    Event::ResaveFailed(
                        "Source image changed on disk since inference. Re-run cutout on the updated file."
                            .to_owned(),
                    )
                } else {
                    match recompose_and_save_png_with_fg(
                        &input,
                        None,
                        &model_mask,
                        fg_delta.as_deref(),
                        mask_size,
                        strength,
                    ) {
                        Ok(output) => Event::Resaved(index, output, strength, mask_revision),
                        Err(error) => Event::ResaveFailed(format!("{error:#}")),
                    }
                };
                if !send(event) {
                    return;
                }
                if !send(Event::Done) {
                    return;
                }
            }
        }
    }
}

/// Decodes `path` and downscales it to at most 960px on the long side, keeping the
/// raw unpremultiplied pixels so the live strength preview recomposites exactly
/// like the full-size save.
fn thumbnail_rgba(path: &Path) -> Option<image::RgbaImage> {
    load_image(path)
        .ok()
        .map(|img| img.thumbnail(960, 960).into_rgba8())
}

fn color_image_from_rgba(image: &image::RgbaImage) -> egui::ColorImage {
    egui::ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    )
}

/// Recomposites the thumbnail at `strength` from the raw input pixels and the model
/// mask resampled to the thumbnail's size, matching the full-size compositor. The
/// result stays a CPU image; the caller uploads it as a GPU texture only when shown.
fn compose_preview_thumbnail(
    original_rgba: Option<&image::RgbaImage>,
    thumb_mask: Option<&[f32]>,
    thumb_fg_delta: Option<&[[f32; 3]]>,
    strength: i8,
) -> Option<egui::ColorImage> {
    let original = original_rgba?;
    let mask = thumb_mask?;
    let mut bytes = Vec::with_capacity(original.as_raw().len());
    for (index, (pixel, &raw_alpha)) in original
        .as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(mask)
        .enumerate()
    {
        let raw_alpha = raw_alpha.clamp(0.0, 1.0);
        let alpha = (f32::from(pixel[3]) * adjust_mask(raw_alpha, strength)).round() as u8;
        if alpha == 0 {
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        } else if let Some(delta) = thumb_fg_delta.and_then(|d| d.get(index))
            && raw_alpha < 0.999
        {
            let r =
                ((f32::from(pixel[0]) / 255.0 + delta[0]).clamp(0.0, 1.0) * 255.0).round() as u8;
            let g =
                ((f32::from(pixel[1]) / 255.0 + delta[1]).clamp(0.0, 1.0) * 255.0).round() as u8;
            let b =
                ((f32::from(pixel[2]) / 255.0 + delta[2]).clamp(0.0, 1.0) * 255.0).round() as u8;
            bytes.extend_from_slice(&[r, g, b, alpha]);
        } else {
            bytes.extend_from_slice(&[pixel[0], pixel[1], pixel[2], alpha]);
        }
    }
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [original.width() as usize, original.height() as usize],
        &bytes,
    ))
}

fn filename(path: &Path) -> &str {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("Image")
}

/// Expands dropped paths into image files. Dropped folders are walked recursively up
/// to [`DROP_DEPTH`] levels, keeping supported images whose name is not a previous
/// `_cutout` output, while files dropped directly are all kept. Collection stops at
/// [`DROP_LIMIT`] entries so the caller can still report the batch limit for larger
/// folders.
fn collect_dropped_images(dropped: &[PathBuf]) -> Vec<PathBuf> {
    let mut collected = Vec::new();
    for path in dropped {
        if path.is_dir() {
            walk_images(path, 0, &mut collected);
        } else {
            collected.push(path.clone());
        }
        if collected.len() >= DROP_LIMIT {
            break;
        }
    }
    collected
}

/// Recursively collects supported images below `directory`, sorted by path. Directory
/// symlinks are not followed, so a cyclic link tree cannot recurse or duplicate
/// entries forever.
fn walk_images(directory: &Path, depth: usize, collected: &mut Vec<PathBuf>) {
    if depth > DROP_DEPTH || collected.len() >= DROP_LIMIT {
        return;
    }
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    let mut entries: Vec<std::fs::DirEntry> = entries.filter_map(|entry| entry.ok()).collect();
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.symlink_metadata().is_ok_and(|meta| meta.is_dir()) {
            walk_images(&path, depth + 1, collected);
        } else if is_supported_image(&path) {
            collected.push(path);
        }
        if collected.len() >= DROP_LIMIT {
            return;
        }
    }
}

/// Whether `path` is an image the engine accepts that is not a cutout this app
/// previously generated.
fn is_supported_image(path: &Path) -> bool {
    let Some(extension) = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
    else {
        return false;
    };
    if !SUPPORTED_EXTENSIONS.contains(&extension.as_str()) {
        return false;
    }
    let stem = path
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    !is_generated_cutout_stem(&stem)
}

/// Whether a file stem names a cutout this app previously generated: `name_cutout`,
/// or a duplicate download of one such as `name_cutout (2)` with ASCII digits between
/// the parentheses. Anything else — including stems that merely contain "cutout",
/// like `hero_cutout_ref` — is kept as an input image.
fn is_generated_cutout_stem(stem: &str) -> bool {
    if stem.ends_with("_cutout") {
        return true;
    }
    if !stem.ends_with(')') {
        return false;
    }
    let Some(open) = stem.rfind(" (") else {
        return false;
    };
    if !stem[..open].ends_with("_cutout") {
        return false;
    }
    let digits = &stem[open + 2..stem.len() - 1];
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Decodes the embedded 64x64 app icon into RGBA data for the window icon.
fn app_icon() -> egui::IconData {
    let image = image::load_from_memory(include_bytes!("../assets/icon-64.png"))
        .expect("embedded icon-64.png is valid")
        .into_rgba8();
    egui::IconData {
        width: image.width(),
        height: image.height(),
        rgba: image.into_raw(),
    }
}

/// Opens the folder containing `path` in the platform file manager, highlighting the
/// file where the platform supports it, and reaps the spawned child where the
/// platform would otherwise leave a zombie.
#[cfg(windows)]
fn reveal_output(path: &Path) -> std::io::Result<()> {
    use std::os::windows::process::CommandExt;
    // Verbatim `\\?\...` paths make explorer's /select highlight fail, and its
    // argument parser is quirky, so pass the select clause as one raw argument.
    let clean = alphacut_maxxing::strip_windows_verbatim(path.to_path_buf());
    if clean.is_file() {
        let text = clean.display().to_string();
        if !text.contains('"') {
            return std::process::Command::new("explorer.exe")
                .raw_arg(format!("/select,\"{text}\""))
                .spawn()
                .map(|_| ());
        }
    }
    let folder = clean.parent().unwrap_or(Path::new("."));
    std::process::Command::new("explorer.exe")
        .arg(folder)
        .spawn()
        .map(|_| ())
}

#[cfg(target_os = "macos")]
fn reveal_output(path: &Path) -> std::io::Result<()> {
    let mut child = if path.is_file() {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn()?
    } else {
        let folder = path.parent().unwrap_or(Path::new("."));
        std::process::Command::new("open").arg(folder).spawn()?
    };
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos")))]
fn reveal_output(path: &Path) -> std::io::Result<()> {
    let folder = path.parent().unwrap_or(Path::new("."));
    let mut child = std::process::Command::new("xdg-open").arg(folder).spawn()?;
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

fn apply_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.override_text_color = Some(TEXT);
    visuals.selection.bg_fill = Color32::from_rgb(83, 60, 130);
    visuals.widgets.inactive.bg_fill = SURFACE;
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(54, 49, 71);
    visuals.widgets.active.bg_fill = Color32::from_rgb(83, 60, 130);
    visuals.widgets.noninteractive.bg_stroke.color = BORDER;
    ctx.set_visuals(visuals);
    ctx.style_mut(|style| {
        style.spacing.button_padding = egui::vec2(12.0, 7.0);
        style.spacing.item_spacing = egui::vec2(8.0, 7.0);
    });
    if let Some(data) = cjk_font_candidates()
        .into_iter()
        .find_map(|path| std::fs::read(path).ok())
    {
        let mut fonts = egui::FontDefinitions::default();
        fonts
            .font_data
            .insert("cjk".to_owned(), egui::FontData::from_owned(data).into());
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push("cjk".to_owned());
        ctx.set_fonts(fonts);
    }
}

/// Candidate system CJK font files for the current platform, in preference order.
fn cjk_font_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    #[cfg(windows)]
    {
        if let Some(windows) = std::env::var_os("WINDIR") {
            let fonts = PathBuf::from(windows).join("Fonts");
            candidates.push(fonts.join("meiryo.ttc"));
            candidates.push(fonts.join("YuGothM.ttc"));
        }
    }
    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from(
            "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        ));
        candidates.push(PathBuf::from("/System/Library/Fonts/Hiragino Sans GB.ttc"));
        candidates.push(PathBuf::from("/System/Library/Fonts/AppleSDGothicNeo.ttc"));
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        candidates.push(PathBuf::from(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        ));
        candidates.push(PathBuf::from(
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        ));
    }
    candidates
}

fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .stroke(egui::Stroke::new(1.0_f32, BORDER))
        .corner_radius(12)
        .inner_margin(16.0)
}

fn primary_button(text: &str) -> egui::Button<'_> {
    egui::Button::new(
        RichText::new(text)
            .strong()
            .color(Color32::from_rgb(39, 24, 64)),
    )
    .fill(ACCENT)
    .min_size(egui::vec2(132.0, 33.0))
}

fn primary(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(primary_button(text))
}

/// Compact cutout-strength slider shared by the settings card and the results
/// toolbar: `+n`/`-n` value formatting plus a small `Reset` back to `0`. Returns
/// whether the value changed, so callers can persist it or recomposite the preview.
fn strength_slider(ui: &mut egui::Ui, strength: &mut i8) -> bool {
    let changed = ui
        .add(
            egui::Slider::new(strength, MIN_STRENGTH..=MAX_STRENGTH).custom_formatter(
                |value, _| {
                    let n = value.round() as i32;
                    if n > 0 {
                        format!("+{n}")
                    } else {
                        format!("{n}")
                    }
                },
            ),
        )
        .changed();
    if *strength != 0 && ui.button("Reset").clicked() {
        *strength = 0;
        return true;
    }
    changed
}

struct MaskInteraction<'a> {
    tool: MaskTool,
    brush_percent: u8,
    card_id: egui::Id,
    active_card: Option<egui::Id>,
    allow_dab: bool,
    actions: &'a mut Vec<MaskAction>,
}

fn mask_tool_hint(tool: MaskTool) -> Option<&'static str> {
    match tool {
        MaskTool::Inspect => None,
        MaskTool::KeepObject => {
            Some("Click a subject to keep. Shift + click adds another kept subject.")
        }
        MaskTool::RemoveObject => Some("Click an unwanted foreground object to drop it."),
        MaskTool::EraseBrush => Some("Click or drag on either preview to erase from the mask."),
        MaskTool::RestoreBrush => {
            Some("Click or drag on either preview to restore inside the original model mask.")
        }
    }
}

fn pointer_to_norm_strict(pos: egui::Pos2, image_rect: egui::Rect) -> Option<(f32, f32)> {
    if image_rect.width() <= 0.0 || image_rect.height() <= 0.0 || !image_rect.contains(pos) {
        return None;
    }
    Some((
        ((pos.x - image_rect.left()) / image_rect.width()).clamp(0.0, 1.0),
        ((pos.y - image_rect.top()) / image_rect.height()).clamp(0.0, 1.0),
    ))
}

fn pointer_to_norm_clamped(pos: egui::Pos2, image_rect: egui::Rect) -> (f32, f32) {
    (
        ((pos.x - image_rect.left()) / image_rect.width().max(1.0)).clamp(0.0, 1.0),
        ((pos.y - image_rect.top()) / image_rect.height().max(1.0)).clamp(0.0, 1.0),
    )
}

fn handle_mask_overlay(
    ui: &egui::Ui,
    response: &egui::Response,
    image_rect: egui::Rect,
    mask_ui: &mut MaskInteraction<'_>,
) {
    let card_id = mask_ui.card_id;
    match mask_ui.tool {
        MaskTool::Inspect => {}
        MaskTool::KeepObject | MaskTool::RemoveObject => {
            if response.hovered()
                && response
                    .hover_pos()
                    .is_some_and(|pointer| image_rect.contains(pointer))
            {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            if response.clicked()
                && let Some(pointer) = response.interact_pointer_pos()
                && let Some((norm_x, norm_y)) = pointer_to_norm_strict(pointer, image_rect)
            {
                let shift = ui.input(|input| input.modifiers.shift);
                mask_ui.actions.push(MaskAction::Pick {
                    norm_x,
                    norm_y,
                    shift,
                });
            }
        }
        MaskTool::EraseBrush | MaskTool::RestoreBrush => {
            if let Some(pointer) = response.hover_pos()
                && image_rect.contains(pointer)
            {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                let radius_px = (f32::from(mask_ui.brush_percent) / 100.0)
                    * image_rect.width().min(image_rect.height());
                let ring_color = if mask_ui.tool == MaskTool::EraseBrush {
                    Color32::from_rgb(242, 108, 122)
                } else {
                    ACCENT
                };
                let overlay = ui.painter_at(image_rect);
                overlay.circle_stroke(
                    pointer,
                    radius_px,
                    egui::Stroke::new(2.5_f32, Color32::from_black_alpha(150)),
                );
                overlay.circle_stroke(pointer, radius_px, egui::Stroke::new(1.5_f32, ring_color));
            }
            let pos = response
                .interact_pointer_pos()
                .or_else(|| ui.input(|input| input.pointer.latest_pos()));
            if response.is_pointer_button_down_on()
                && ui.input(|input| input.pointer.primary_down())
            {
                if mask_ui.active_card.is_none() {
                    if let Some(pointer) = pos
                        && let Some((norm_x, norm_y)) = pointer_to_norm_strict(pointer, image_rect)
                    {
                        mask_ui.actions.push(MaskAction::BrushStart {
                            card_id,
                            norm_x,
                            norm_y,
                        });
                    }
                } else if mask_ui.active_card == Some(card_id)
                    && let Some(pointer) = pos
                {
                    let (norm_x, norm_y) = pointer_to_norm_clamped(pointer, image_rect);
                    mask_ui
                        .actions
                        .push(MaskAction::BrushMove { norm_x, norm_y });
                }
            } else if mask_ui.allow_dab
                && response.clicked()
                && mask_ui.active_card.is_none()
                && let Some(pointer) = response.interact_pointer_pos()
                && let Some((norm_x, norm_y)) = pointer_to_norm_strict(pointer, image_rect)
            {
                mask_ui
                    .actions
                    .push(MaskAction::BrushDab { norm_x, norm_y });
            }
        }
    }
}

fn preview(
    ui: &mut egui::Ui,
    label: &str,
    texture: Option<&TextureHandle>,
    bg: PreviewBackground,
    height: f32,
    mask_ui: &mut MaskInteraction<'_>,
) {
    card().inner_margin(12.0).show(ui, |ui| {
        ui.strong(label);
        let sense = if mask_ui.tool == MaskTool::Inspect {
            Sense::hover()
        } else {
            Sense::click_and_drag()
        };
        let (rect, response) =
            ui.allocate_exact_size(egui::vec2(ui.available_width().max(1.0), height), sense);
        let painter = ui.painter_at(rect);
        draw_backdrop(&painter, rect, bg);
        if let Some(texture) = texture {
            let size = texture.size_vec2();
            let scale = (rect.width() / size.x.max(1.0)).min(rect.height() / size.y.max(1.0));
            let image = egui::Rect::from_center_size(rect.center(), size * scale);
            painter.image(
                texture.id(),
                image,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
            handle_mask_overlay(ui, &response, image, mask_ui);
        }
    });
}

/// Single wide compare card with original on the left of a draggable divider and the
/// transparent cutout on the right, over the selected preview backdrop.
fn split_preview(
    ui: &mut egui::Ui,
    split: &mut f32,
    bg: PreviewBackground,
    original: Option<&TextureHandle>,
    transparent: Option<&TextureHandle>,
    height: f32,
    mask_ui: &mut MaskInteraction<'_>,
) {
    card().inner_margin(12.0).show(ui, |ui| {
        let heading = if mask_ui.tool == MaskTool::Inspect {
            "Compare (drag divider)"
        } else {
            "Compare (mask tool active)"
        };
        ui.strong(heading);
        let (rect, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(1.0), height),
            Sense::click_and_drag(),
        );
        let size = original
            .or(transparent)
            .map(|texture| texture.size_vec2())
            .unwrap_or(Vec2::splat(1.0));
        let scale = (rect.width() / size.x.max(1.0)).min(rect.height() / size.y.max(1.0));
        // The divider maps onto the fitted image area, not the whole card, so the
        // pointer lands exactly where the split line is drawn.
        let image_rect = egui::Rect::from_center_size(rect.center(), size * scale);
        if mask_ui.tool == MaskTool::Inspect {
            if (response.dragged() || response.clicked())
                && let Some(pointer) = response.interact_pointer_pos()
            {
                *split = ((pointer.x - image_rect.left()) / image_rect.width().max(1.0))
                    .clamp(0.02, 0.98);
            }
            if response.hovered()
                && response
                    .hover_pos()
                    .is_some_and(|pointer| image_rect.contains(pointer))
            {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }
        let painter = ui.painter_at(rect);
        draw_backdrop(&painter, rect, bg);
        let split_x = image_rect.left() + image_rect.width() * *split;
        if let Some(texture) = original {
            ui.painter_at(egui::Rect::from_min_max(
                image_rect.min,
                egui::pos2(split_x, image_rect.bottom()),
            ))
            .image(
                texture.id(),
                image_rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        if let Some(texture) = transparent {
            ui.painter_at(egui::Rect::from_min_max(
                egui::pos2(split_x, image_rect.top()),
                image_rect.max,
            ))
            .image(
                texture.id(),
                image_rect,
                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let knob = egui::pos2(split_x, image_rect.center().y);
        painter.line_segment(
            [
                egui::pos2(split_x, image_rect.top()),
                egui::pos2(split_x, image_rect.bottom()),
            ],
            egui::Stroke::new(2.0_f32, ACCENT),
        );
        painter.circle_filled(knob, 10.0_f32, SURFACE);
        painter.circle_stroke(knob, 10.0_f32, egui::Stroke::new(2.0_f32, ACCENT));
        if original.is_some() || transparent.is_some() {
            handle_mask_overlay(ui, &response, image_rect, mask_ui);
        }
    });
}

/// Fills `rect` with the selected preview backdrop style.
fn draw_backdrop(painter: &egui::Painter, rect: egui::Rect, bg: PreviewBackground) {
    match bg {
        PreviewBackground::Checkerboard => {
            let tile = 16.0;
            painter.rect_filled(rect, 0, Color32::from_rgb(72, 71, 82));
            for y in 0..(rect.height() / tile).ceil() as i32 {
                for x in 0..(rect.width() / tile).ceil() as i32 {
                    if (x + y) % 2 == 0 {
                        let min = rect.min + egui::vec2(x as f32 * tile, y as f32 * tile);
                        painter.rect_filled(
                            egui::Rect::from_min_size(min, Vec2::splat(tile)),
                            0,
                            Color32::from_rgb(93, 92, 106),
                        );
                    }
                }
            }
        }
        PreviewBackground::Dark => {
            painter.rect_filled(rect, 0, Color32::from_rgb(24, 24, 28));
        }
        PreviewBackground::Light => {
            painter.rect_filled(rect, 0, Color32::from_rgb(240, 242, 246));
        }
        PreviewBackground::Green => {
            painter.rect_filled(rect, 0, Color32::from_rgb(38, 178, 96));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use alphacut_maxxing::{Cutout, Device};

    use super::{Completed, MAX_MASK_UNDO_STEPS, is_generated_cutout_stem};

    #[test]
    fn completed_mask_edits_track_revision_undo_and_reset() {
        let model_mask: Arc<[u16]> = Arc::from(vec![65535; 16]);
        let mut completed = Completed {
            cutout: Cutout {
                input: PathBuf::from("in.png"),
                output: PathBuf::from("in_cutout.png"),
                width: 4,
                height: 4,
                device: Device::Cpu,
                fallback: None,
                elapsed_ms: 1,
                fg_decontaminated: false,
            },
            source_sha256: None,
            original: None,
            transparent: None,
            original_rgba: None,
            thumb_mask: None,
            thumb_fg_delta: None,
            model_mask,
            fg_delta: None,
            edited_mask: None,
            undo_stack: Vec::new(),
            mask_size: 4,
            mask_revision: 0,
            preview_strength: 0,
            preview_mask_revision: 0,
            saved_strength: 0,
            saved_mask_revision: 0,
        };
        assert!(!completed.is_save_dirty(0));
        for step in 0..=MAX_MASK_UNDO_STEPS {
            let snapshot = completed.edited_mask.clone();
            completed.push_undo(snapshot);
            completed.edited_mask = Some(vec![step as u16; 16]);
            completed.refresh_thumb_mask();
        }
        assert_eq!(completed.undo_stack.len(), MAX_MASK_UNDO_STEPS);
        assert!(completed.is_save_dirty(0));
        assert!(completed.reset_mask());
        assert!(!completed.has_mask_edits());
        assert!(completed.undo_mask());
        assert!(completed.has_mask_edits());
    }

    #[test]
    fn generated_cutout_stems_are_detected() {
        assert!(is_generated_cutout_stem("photo_cutout"));
        assert!(is_generated_cutout_stem("photo_cutout (2)"));
        assert!(is_generated_cutout_stem("photo_cutout (12)"));
        assert!(is_generated_cutout_stem("はるか_cutout (3)"));
    }

    #[test]
    fn other_stems_stay_input_images() {
        assert!(!is_generated_cutout_stem("hero_cutout_ref"));
        assert!(!is_generated_cutout_stem("photo"));
        assert!(!is_generated_cutout_stem("photo (2)"));
        assert!(!is_generated_cutout_stem("cutout (2)"));
        assert!(!is_generated_cutout_stem("photo_cutout (x)"));
        assert!(!is_generated_cutout_stem("photo_cutout ()"));
        assert!(!is_generated_cutout_stem("photo_cutout (2"));
        assert!(!is_generated_cutout_stem(""));
    }

    #[test]
    fn compose_preview_thumbnail_applies_fg_delta_on_edges_only() {
        let original = image::RgbaImage::from_fn(3, 1, |x, _| match x {
            0 => image::Rgba([200, 50, 50, 255]),
            1 => image::Rgba([100, 100, 100, 255]),
            _ => image::Rgba([40, 80, 120, 255]),
        });
        let mask = [0.0_f32, 0.5, 0.9995];
        let delta = [[0.2, 0.0, 0.0], [0.2, -0.1, 0.1], [0.2, 0.0, 0.0]];
        let out = super::compose_preview_thumbnail(Some(&original), Some(&mask), Some(&delta), 0)
            .expect("preview image");
        assert_eq!(
            out.pixels[0],
            eframe::egui::Color32::from_rgba_unmultiplied(0, 0, 0, 0)
        );
        assert_eq!(
            out.pixels[1],
            eframe::egui::Color32::from_rgba_unmultiplied(
                ((100.0_f32 / 255.0 + 0.2) * 255.0).round() as u8,
                ((100.0_f32 / 255.0 - 0.1) * 255.0).round() as u8,
                ((100.0_f32 / 255.0 + 0.1) * 255.0).round() as u8,
                128,
            )
        );
        assert_eq!(
            out.pixels[2],
            eframe::egui::Color32::from_rgba_unmultiplied(40, 80, 120, 255)
        );

        let soft_img = image::RgbaImage::from_pixel(1, 1, image::Rgba([100, 100, 100, 255]));
        let soft_out = super::compose_preview_thumbnail(
            Some(&soft_img),
            Some(&[0.8]),
            Some(&[[0.2, 0.0, 0.0]]),
            -100,
        )
        .expect("soft preview image");
        assert_eq!(
            soft_out.pixels[0],
            eframe::egui::Color32::from_rgba_unmultiplied(151, 100, 100, 255)
        );
    }
}
