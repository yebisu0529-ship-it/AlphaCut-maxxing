use std::{
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use alphacut_maxxing::{Config, CutOptions, Engine, Job, MAX_STRENGTH, MIN_STRENGTH};
use anyhow::{Result, ensure};
use rmcp::{
    RoleServer, ServerHandler, ServiceExt,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ServerCapabilities, ServerConfig},
    schemars,
    service::RequestContext,
    tool, tool_handler, tool_router,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct CutRequest {
    #[schemars(description = "One to 64 absolute paths to local image files on this computer.")]
    inputs: Vec<String>,
    #[schemars(description = "Optional absolute path to a new .png file. For one input only.")]
    output: Option<String>,
    #[serde(default)]
    #[schemars(
        description = "Run horizontal flip ensemble (2x inference) for refined edges like hair or glass. Defaults to false."
    )]
    flip_ensemble: bool,
    #[serde(default)]
    #[schemars(
        description = "Set true on consecutive calls to reuse the last mask when adjusting strength. The model input and flip_ensemble must match. Defaults to false."
    )]
    reuse_mask: bool,
    #[serde(default)]
    #[schemars(
        description = "Cutout strength from -100 (softer, preserves fine hair and semi-transparent edges) to 100 (stronger, trims faint background fringes). Defaults to 0."
    )]
    strength: i32,
    #[serde(default)]
    #[schemars(
        description = "Keep temporal ConvGRU hidden state across ordered inputs when using a VideoTemporal model (`omnisam-video-512.onnx`). Defaults to false."
    )]
    sequence: bool,
}

struct CutoutServer {
    config: Config,
    engine: Arc<Mutex<Option<Engine>>>,
    tool_router: ToolRouter<Self>,
}

#[tool_router]
impl CutoutServer {
    #[tool(
        description = "Remove the background from local image files using AlphaCut-maxxing (OmniSAM with optional learned foreground color decontamination, or BEN3). Write new transparent PNG files and return their paths. The original files are preserved."
    )]
    async fn remove_background(
        &self,
        Parameters(request): Parameters<CutRequest>,
        context: RequestContext<RoleServer>,
    ) -> CallToolResult {
        let config = self.config.clone();
        let engine = Arc::clone(&self.engine);
        let result = tokio::task::spawn_blocking(move || {
            cut_batch(config, engine, request, || context.ct.is_cancelled())
        })
        .await;

        match result {
            Ok(Ok(value)) if value["succeeded"] == 0 => CallToolResult::structured_error(value),
            Ok(Ok(value)) => CallToolResult::structured(value),
            Ok(Err(error)) => {
                CallToolResult::structured_error(json!({"error": format!("{error:#}")}))
            }
            Err(error) => CallToolResult::structured_error(json!({"error": error.to_string()})),
        }
    }

    #[tool(
        description = "Check the AlphaCut-maxxing model, ONNX Runtime, GPU/CPU device status, and context-menu registration without modifying files."
    )]
    async fn get_engine_status(&self) -> CallToolResult {
        let config = self.config.clone();
        let engine = Arc::clone(&self.engine);
        let result = tokio::task::spawn_blocking(move || engine_status(config, engine)).await;

        match result {
            Ok(Ok(value)) => CallToolResult::structured(value),
            Ok(Err(error)) => {
                CallToolResult::structured_error(json!({"error": format!("{error:#}")}))
            }
            Err(error) => CallToolResult::structured_error(json!({"error": error.to_string()})),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for CutoutServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("AlphaCut-maxxing removes image backgrounds locally with OmniSAM (supporting learned fg_rgb color decontamination and temporal video sequences) or BEN3. Use remove_background with absolute local image paths (optional flip_ensemble or sequence), or get_engine_status to inspect model and GPU/CPU readiness.")
    }
}

/// Whether `path` is an absolute path on a local filesystem. On Windows, only drive
/// letter prefixes (`Disk` and `VerbatimDisk`) are accepted, so UNC paths
/// (`\\server\share`), verbatim UNC (`\\?\UNC\...`) and device namespace paths
/// (`\\.\...`) are rejected, and a crafted input or output path cannot make this
/// process authenticate outbound to a remote SMB server (NTLM credential leak) or
/// touch device paths.
fn is_safe_local_absolute(path: &Path) -> bool {
    if !path.is_absolute() || !path.has_root() {
        return false;
    }
    // Allow only plain drive-letter prefixes (and their verbatim form); UNC shares and
    // device namespace paths must never reach the filesystem layer.
    #[cfg(windows)]
    {
        matches!(
            path.components().next(),
            Some(std::path::Component::Prefix(prefix))
                if matches!(
                    prefix.kind(),
                    std::path::Prefix::Disk(..) | std::path::Prefix::VerbatimDisk(..)
                )
        )
    }
    #[cfg(not(windows))]
    true
}

fn cut_batch(
    config: Config,
    engine: Arc<Mutex<Option<Engine>>>,
    request: CutRequest,
    cancelled: impl Fn() -> bool,
) -> Result<serde_json::Value> {
    ensure!(
        (1..=64).contains(&request.inputs.len()),
        "Specify between 1 and 64 input paths"
    );
    ensure!(
        request.output.is_none() || request.inputs.len() == 1,
        "An explicit output requires one input"
    );
    let output = request.output.map(PathBuf::from);
    ensure!(
        output
            .as_ref()
            .is_none_or(|path| is_safe_local_absolute(path)),
        "The output path must be a local absolute path"
    );
    let inputs: Vec<_> = request.inputs.into_iter().map(PathBuf::from).collect();
    ensure!(
        inputs.iter().all(|path| is_safe_local_absolute(path)),
        "Input paths must be local absolute paths"
    );
    ensure!(
        (i32::from(MIN_STRENGTH)..=i32::from(MAX_STRENGTH)).contains(&request.strength),
        "Cutout strength must be between {MIN_STRENGTH} and {MAX_STRENGTH}"
    );
    let options = CutOptions {
        flip_ensemble: request.flip_ensemble,
        strength: request.strength as i8,
        sequence: request.sequence,
    };
    let mut engine = engine.lock().unwrap_or_else(|poisoned| {
        let mut guard = poisoned.into_inner();
        *guard = None;
        guard
    });
    ensure!(!cancelled(), "Background removal cancelled");
    if engine.is_none() {
        *engine = Some(Engine::open(config)?);
    }
    let engine = engine.as_mut().expect("engine is initialized");
    if options.sequence {
        ensure!(
            engine.model_kind().is_video_temporal(),
            "Sequence mode requires a VideoTemporal model (such as omnisam-video-512.onnx)"
        );
        ensure!(
            !options.flip_ensemble,
            "flip_ensemble cannot be combined with sequence mode"
        );
        engine.reset_temporal_state();
    }
    let mut succeeded = 0;
    let mut results = Vec::with_capacity(inputs.len());
    for input in inputs {
        ensure!(!cancelled(), "Background removal cancelled");
        let job = Job {
            input,
            output: output.clone(),
        };
        let result = if request.reuse_mask {
            engine.cut_reusing_mask(&job, options)
        } else {
            engine.cut_with_options(&job, options)
        };
        match result {
            Ok(cutout) => {
                succeeded += 1;
                results.push(json!({"ok": true, "result": cutout}));
            }
            Err(error) => {
                if options.sequence {
                    engine.reset_temporal_state();
                }
                results.push(json!({
                    "ok": false,
                    "input": job.input.to_string_lossy(),
                    "error": format!("{error:#}")
                }));
            }
        }
    }
    Ok(json!({"succeeded": succeeded, "failed": results.len() - succeeded, "results": results}))
}

fn engine_status(config: Config, engine: Arc<Mutex<Option<Engine>>>) -> Result<serde_json::Value> {
    // Use try_lock so status checks return immediately behind an active batch and
    // recover cleanly if a prior inference panic poisoned the mutex.
    let (loaded, engine_busy) = match engine.try_lock() {
        Ok(guard) => (
            guard.as_ref().map(|loaded| {
                (
                    loaded.device(),
                    loaded.fallback().map(str::to_owned),
                    loaded.model_kind(),
                    loaded.model_size(),
                )
            }),
            false,
        ),
        Err(std::sync::TryLockError::WouldBlock) => (None, true),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => {
            let mut guard = poisoned.into_inner();
            *guard = None;
            (None, false)
        }
    };
    let (report, engine_loaded) = match loaded {
        Some((device, fallback, kind, size)) => (
            alphacut_maxxing::DoctorReport::from_loaded(&config, device, fallback.as_deref())
                .with_model_info(kind, size),
            true,
        ),
        None => (
            alphacut_maxxing::DoctorReport::probe_paths(&config),
            engine_busy,
        ),
    };
    let mut value = serde_json::to_value(&report)?;
    if let Some(object) = value.as_object_mut() {
        object.insert("engine_loaded".to_owned(), engine_loaded.into());
        object.insert("engine_busy".to_owned(), engine_busy.into());
        object.insert(
            "menu_installed".to_owned(),
            alphacut_maxxing::menu::is_installed().into(),
        );
        object.insert(
            "menu_name".to_owned(),
            alphacut_maxxing::menu::platform_menu_name().into(),
        );
    }
    Ok(value)
}

#[tokio::main(flavor = "current_thread")]
pub async fn serve(config: Config) -> Result<()> {
    let server = CutoutServer {
        config,
        engine: Arc::new(Mutex::new(None)),
        tool_router: CutoutServer::tool_router(),
    };
    server
        .serve(rmcp::transport::stdio())
        .await?
        .waiting()
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    fn local_absolute_paths_accept_drives_and_reject_unc() {
        assert!(is_safe_local_absolute(Path::new(r"C:\photos\a.png")));
        assert!(is_safe_local_absolute(Path::new(r"\\?\C:\photos\a.png")));
        assert!(!is_safe_local_absolute(Path::new(r"\\server\share\a.png")));
        assert!(!is_safe_local_absolute(Path::new(
            r"\\?\UNC\server\share\a.png"
        )));
        assert!(!is_safe_local_absolute(Path::new(r"\\.\C:\photos\a.png")));
        assert!(!is_safe_local_absolute(Path::new(r"\\.\PhysicalDrive0")));
        assert!(!is_safe_local_absolute(Path::new(
            r"\\.\UNC\host\share\x.png"
        )));
        assert!(!is_safe_local_absolute(Path::new(
            r"\\?\GLOBALROOT\Device\Mup\host\share\x.png"
        )));
        assert!(!is_safe_local_absolute(Path::new("a.png")));
    }

    #[test]
    #[cfg(not(windows))]
    fn local_absolute_paths_accept_root_and_reject_relative() {
        assert!(is_safe_local_absolute(Path::new("/tmp/a.png")));
        assert!(!is_safe_local_absolute(Path::new("a.png")));
    }
}
