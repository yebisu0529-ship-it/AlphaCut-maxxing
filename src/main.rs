mod mcp;

use std::{
    io::{self, Write},
    path::PathBuf,
};

use alphacut_maxxing::{
    Backend, Config, CutOptions, DownloadPhase, Engine, Job, download_default_model,
    has_custom_model_override, verify_expected_model_file,
};
use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use serde_json::json;

#[derive(Parser)]
#[command(
    version,
    about = "AlphaCut-maxxing: remove image backgrounds locally with OmniSAM and BEN3"
)]
struct Cli {
    #[command(flatten)]
    engine: EngineArgs,
    #[command(subcommand)]
    command: Command,
}

#[derive(Args)]
struct EngineArgs {
    /// Path to an OmniSAM or BEN3 ONNX model file, a directory of models, or a preset name
    /// (`omnisam-fg`, `omnisam`, `omnisam-video`, `ben3`). `Config` also resolves `ALPHACUT_MODEL`
    /// and legacy `BEN3_MODEL`.
    #[arg(long, global = true)]
    model: Option<PathBuf>,
    /// Path to the ONNX Runtime shared library. `Config` also resolves the
    /// `ALPHACUT_ORT` environment variable, falling back to the legacy `BEN3_ORT`.
    #[arg(long, global = true)]
    ort: Option<PathBuf>,
    #[arg(long, global = true, value_enum, default_value = "auto")]
    backend: Backend,
    #[arg(long, global = true)]
    adapter: Option<i32>,
    #[arg(long, global = true)]
    threads: Option<usize>,
}

#[derive(Subcommand)]
enum Command {
    /// Save one or more local images as transparent PNGs.
    Cut {
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Explicit PNG path for one image. The destination must be new.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Emit one JSON result per input.
        #[arg(long)]
        json: bool,
        /// Write an ONNX Runtime profiling trace using this output prefix.
        #[arg(long)]
        profile: Option<PathBuf>,
        /// Run horizontal flip ensemble (2x inference) to refine tricky edges.
        #[arg(long)]
        flip_ensemble: bool,
        /// Cutout strength from -100 (softer, preserves fine hair) to 100 (stronger, removes fringes).
        #[arg(long, default_value_t = 0, allow_hyphen_values = true, value_parser = clap::value_parser!(i8).range(-100..=100))]
        strength: i8,
        /// Preserve temporal ConvGRU state across ordered inputs (`omnisam-video-512.onnx` only).
        #[arg(long)]
        sequence: bool,
        /// Skip automatic download of the default BEN3 model when missing.
        #[arg(long)]
        no_download: bool,
    },
    /// Download and verify the default BEN3 1024px ONNX model from Hugging Face.
    ///
    /// Saves to `--output` or the per-user data directory and ignores global
    /// `--model`, `--ort`, and `--backend` options.
    DownloadModel {
        /// Save the model to this path instead of the per-user data directory.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Serve a local MCP tool over stdin and stdout.
    Mcp,
    /// Inspect model, ONNX Runtime, execution provider, and menu status.
    Doctor {
        /// Emit diagnostic report as JSON.
        #[arg(long)]
        json: bool,
    },
    #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
    /// Add or remove the right-click menu integration.
    Menu {
        #[command(subcommand)]
        action: MenuAction,
    },
    #[command(hide = true)]
    Flect {
        #[arg(long, conflicts_with_all = ["input", "output"], required_unless_present = "input")]
        manifest: Option<PathBuf>,
        #[arg(long, requires = "output")]
        input: Option<PathBuf>,
        #[arg(long, requires = "input")]
        output: Option<PathBuf>,
    },
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
#[derive(Subcommand)]
enum MenuAction {
    /// Register the right-click integration for the current user.
    Install {
        /// Defaults to the desktop executable beside this executable.
        #[arg(long)]
        desktop: Option<PathBuf>,
    },
    /// Remove the right-click integration.
    Uninstall,
    /// Report whether the right-click integration is installed.
    Status,
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
const DESKTOP_EXECUTABLE: &str = if cfg!(windows) {
    "alphacut-desktop.exe"
} else {
    "alphacut-desktop"
};

fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut config = Config {
        model: cli.engine.model.filter(|p| !p.as_os_str().is_empty()),
        runtime: cli.engine.ort.filter(|p| !p.as_os_str().is_empty()),
        backend: cli.engine.backend,
        adapter: cli.engine.adapter,
        threads: cli.engine.threads,
        profile: None,
    };
    ensure!(
        config.threads != Some(0),
        "--threads must be greater than zero"
    );
    ensure!(
        config.adapter.is_none_or(|index| index >= 0),
        "--adapter must be non-negative"
    );
    match cli.command {
        Command::Cut {
            inputs,
            output,
            json,
            profile,
            flip_ensemble,
            strength,
            sequence,
            no_download,
        } => {
            ensure!(
                output.is_none() || inputs.len() == 1,
                "--output requires exactly one input"
            );
            config.profile = profile;
            if !no_download
                && !has_custom_model_override(config.model.as_deref())
                && !config.model_path()?.is_file()
            {
                let runtime = config.runtime_path()?;
                ensure!(
                    runtime.is_file(),
                    "ONNX Runtime library is missing at {}. Install it first or pass --ort before cutting.",
                    runtime.display()
                );
                if let Some(out) = output.as_ref() {
                    ensure!(
                        !out.exists(),
                        "Output destination already exists at {}",
                        out.display()
                    );
                }
                if inputs.iter().any(|path| path.is_file()) {
                    download_model_to_stderr(None)?;
                }
            }
            let jobs = inputs.into_iter().map(|input| Job {
                input,
                output: output.clone(),
            });
            let options = CutOptions {
                flip_ensemble,
                strength,
                sequence,
            };
            run_jobs(config, jobs, json, false, options)
        }
        Command::DownloadModel { output } => {
            let saved = download_model_to_stderr(output.as_deref())?;
            println!(
                "{}",
                alphacut_maxxing::strip_windows_verbatim(saved).display()
            );
            Ok(())
        }
        Command::Mcp => mcp::serve(config),
        Command::Doctor { json } => doctor(config, json),
        #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
        Command::Menu { action } => menu_action(action),
        Command::Flect {
            manifest,
            input,
            output,
        } => {
            let jobs: Vec<Job> = if let Some(path) = manifest {
                let data = std::fs::read(&path)
                    .with_context(|| format!("Cannot read {}", path.display()))?;
                serde_json::from_slice(data.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(&data))?
            } else {
                vec![Job {
                    input: input.context("--input is required")?,
                    output,
                }]
            };
            ensure!(
                jobs.iter().all(|job| job.output.is_some()),
                "Flect jobs require explicit output paths"
            );
            if jobs.is_empty() {
                return Ok(());
            }
            run_jobs(config, jobs, true, true, CutOptions::default())
        }
    }
}

fn doctor(config: Config, json: bool) -> Result<()> {
    let report = alphacut_maxxing::diagnose(&config);
    if json {
        let mut value = serde_json::to_value(&report)?;
        let object = value
            .as_object_mut()
            .context("Doctor report must serialize to a JSON object")?;
        object.insert(
            "menu_installed".to_owned(),
            alphacut_maxxing::menu::is_installed().into(),
        );
        object.insert(
            "menu_name".to_owned(),
            alphacut_maxxing::menu::platform_menu_name().into(),
        );
        println!("{value}");
        return Ok(());
    }
    println!("Version: {}", report.version);
    println!("OS/Arch: {}/{}", report.os, report.arch);
    println!(
        "Model: {} ({})",
        report.model_path.display(),
        if report.model_exists {
            "found"
        } else {
            "missing"
        }
    );
    if let (Some(kind), Some(size)) = (report.model_kind, report.model_size) {
        println!("Model graph: {} ({size}x{size})", kind.label());
    }
    println!(
        "Runtime: {} ({})",
        report.runtime_path.display(),
        if report.runtime_exists {
            "found"
        } else {
            "missing"
        }
    );
    println!(
        "Requested backend: {}",
        match report.requested_backend {
            Backend::Auto => "auto",
            Backend::Cpu => "cpu",
            Backend::Gpu => "gpu",
        }
    );
    println!(
        "Active device: {}",
        match report.active_device {
            Some(device) => device.label(),
            None => "not loaded",
        }
    );
    println!(
        "Context menu: {} ({})",
        alphacut_maxxing::menu::platform_menu_name(),
        if alphacut_maxxing::menu::is_installed() {
            "installed"
        } else {
            "not installed"
        }
    );
    if let Some(message) = &report.gpu_fallback {
        println!("Fallback: {message}");
    }
    if let Some(message) = &report.error {
        println!("Error: {message}");
    }
    Ok(())
}

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
fn menu_action(action: MenuAction) -> Result<()> {
    match action {
        MenuAction::Install { desktop } => {
            let exe = std::env::current_exe()?;
            // Resolve symlinks so a symlinked CLI binary still finds its sibling
            // desktop executable, then drop any `\\?\` verbatim prefix.
            let exe = alphacut_maxxing::strip_windows_verbatim(
                std::fs::canonicalize(&exe).unwrap_or(exe),
            );
            let desktop = desktop.unwrap_or_else(|| exe.with_file_name(DESKTOP_EXECUTABLE));
            alphacut_maxxing::menu::install(&desktop)?;
            println!(
                "{} installed for the current user. {}",
                alphacut_maxxing::menu::platform_menu_name(),
                alphacut_maxxing::menu::install_hint()
            );
        }
        MenuAction::Uninstall => {
            alphacut_maxxing::menu::uninstall()?;
            println!("{} removed.", alphacut_maxxing::menu::platform_menu_name());
        }
        MenuAction::Status => {
            println!(
                "{}: {}",
                alphacut_maxxing::menu::platform_menu_name(),
                if alphacut_maxxing::menu::is_installed() {
                    "installed"
                } else {
                    "not installed"
                }
            );
        }
    }
    Ok(())
}

fn run_jobs(
    config: Config,
    jobs: impl IntoIterator<Item = Job>,
    json_lines: bool,
    flect: bool,
    options: CutOptions,
) -> Result<()> {
    let mut engine = Engine::open(config)?;
    if options.sequence {
        ensure!(
            engine.model_kind().is_video_temporal(),
            "--sequence requires a VideoTemporal model (such as omnisam-video-512.onnx)"
        );
        ensure!(
            !options.flip_ensemble,
            "--flip-ensemble cannot be combined with --sequence"
        );
        engine.reset_temporal_state();
    }
    let mut failed = 0;
    let mut stdout = io::stdout().lock();
    for job in jobs {
        match engine.cut_with_options(&job, options) {
            Ok(cutout) if json_lines => {
                if flect {
                    writeln!(
                        stdout,
                        "{}",
                        json!({
                            "input": job.input.to_string_lossy(),
                            "output": cutout.output.to_string_lossy(),
                            "ok": true
                        })
                    )?;
                } else {
                    let result = serde_json::to_value(&cutout).unwrap_or_else(|_| {
                        let mut value = json!({
                            "input": job.input.to_string_lossy(),
                            "output": cutout.output.to_string_lossy(),
                            "width": &cutout.width,
                            "height": &cutout.height,
                            "device": &cutout.device,
                            "elapsed_ms": &cutout.elapsed_ms,
                            "fg_decontaminated": cutout.fg_decontaminated,
                        });
                        if let Some(fallback) = &cutout.fallback {
                            value["fallback"] = fallback.as_str().into();
                        }
                        value
                    });
                    writeln!(stdout, "{}", json!({"ok": true, "result": result}))?;
                }
            }
            Ok(cutout) => {
                if let Some(message) = &cutout.fallback {
                    eprintln!("{message}");
                }
                let fg_tag = if cutout.fg_decontaminated {
                    " · fg"
                } else {
                    ""
                };
                writeln!(
                    stdout,
                    "{}  [{} · {} ms{fg_tag}]",
                    cutout.output.display(),
                    cutout.device.label(),
                    cutout.elapsed_ms
                )?;
            }
            Err(error) => {
                failed += 1;
                if options.sequence {
                    engine.reset_temporal_state();
                }
                if json_lines {
                    writeln!(
                        stdout,
                        "{}",
                        json!({
                            "input": job.input.to_string_lossy(),
                            "ok": false,
                            "error": format!("{error:#}")
                        })
                    )?;
                } else {
                    eprintln!("{}: {error:#}", job.input.display());
                }
            }
        }
        stdout.flush()?;
    }
    if let Some(path) = engine.finish_profile()? {
        eprintln!("ONNX Runtime profile: {path}");
    }
    ensure!(flect || failed == 0, "{failed} image(s) failed");
    Ok(())
}

fn download_model_to_stderr(output: Option<&std::path::Path>) -> Result<PathBuf> {
    let target = match output {
        Some(path) => path.to_path_buf(),
        None => alphacut_maxxing::default_download_model_path()?,
    };
    let already_valid = verify_expected_model_file(&target).unwrap_or(false);
    if !already_valid {
        eprintln!(
            "Downloading default BEN3 1024px ONNX model (412 MiB) from StudioYebisu-ship-it/AlphaCut-maxxing-ONNX..."
        );
        eprintln!(
            "License notice: model includes Meta DINOv3 weights (https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX/blob/main/DINOV3_LICENSE.md)."
        );
    }
    let mut last_step: i32 = -1;
    let mut announced_verify = false;
    let path = download_default_model(output, |progress| match progress.phase {
        DownloadPhase::Downloading => {
            if already_valid {
                return;
            }
            let pct = (progress.fraction() * 100.0).floor() as i32;
            let bucket = pct / 10;
            if bucket > last_step {
                last_step = bucket;
                let got_mb = progress.downloaded_bytes as f64 / (1024.0 * 1024.0);
                let total_mb = progress.total_bytes as f64 / (1024.0 * 1024.0);
                eprintln!("  {pct:>3}% ({got_mb:.1} / {total_mb:.1} MiB)");
            }
        }
        DownloadPhase::Verifying => {
            if !announced_verify {
                announced_verify = true;
                eprintln!("Verifying SHA-256 checksum...");
            }
        }
    })?;
    let ready = alphacut_maxxing::strip_windows_verbatim(path.clone());
    if already_valid {
        eprintln!("Verified existing BEN3 model at {}", ready.display());
    } else {
        eprintln!("Model ready at {}", ready.display());
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_accepts_negative_strength() {
        let cli = Cli::parse_from(["alphacut", "cut", "--strength", "-50", "photo.jpg"]);
        let Command::Cut {
            inputs, strength, ..
        } = cli.command
        else {
            panic!("expected cut command");
        };
        assert_eq!(strength, -50);
        assert_eq!(inputs, [PathBuf::from("photo.jpg")]);
    }

    #[test]
    fn cut_rejects_out_of_range_strength() {
        let result = Cli::try_parse_from(["alphacut", "cut", "--strength", "150", "photo.jpg"]);
        assert!(result.is_err());
    }

    #[test]
    fn download_model_and_no_download_flags_parse() {
        let dl = Cli::parse_from(["alphacut", "download-model", "-o", "custom.onnx"]);
        let Command::DownloadModel { output } = dl.command else {
            panic!("expected download-model command");
        };
        assert_eq!(output, Some(PathBuf::from("custom.onnx")));

        let cut = Cli::parse_from(["alphacut", "cut", "--no-download", "photo.jpg"]);
        let Command::Cut { no_download, .. } = cut.command else {
            panic!("expected cut command");
        };
        assert!(no_download);
    }

    #[test]
    fn sequence_and_model_preset_flags_parse() {
        let cli = Cli::parse_from([
            "alphacut",
            "--model",
            "omnisam-fg",
            "cut",
            "--sequence",
            "frame_001.png",
            "frame_002.png",
        ]);
        assert_eq!(cli.engine.model, Some(PathBuf::from("omnisam-fg")));
        let Command::Cut {
            inputs, sequence, ..
        } = cli.command
        else {
            panic!("expected cut command");
        };
        assert!(sequence);
        assert_eq!(
            inputs,
            [
                PathBuf::from("frame_001.png"),
                PathBuf::from("frame_002.png")
            ]
        );
    }
}
