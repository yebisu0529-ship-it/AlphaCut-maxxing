# Changelog

All notable changes to AlphaCut-maxxing are documented here. Follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-10

### Added

- Support OmniSAM standalone ONNX models (`omnisam-fg-1024.onnx`, `omnisam-1024.onnx`, and `omnisam-video-512.onnx`) across the engine, CLI, MCP server, and desktop app while keeping `ben3-1024.onnx` supported as a selectable model and automatic fallback.
- Learned foreground color decontamination (`fg_rgb`) for `omnisam-fg-1024.onnx` and `omnisam-video-512.onnx` applied along semi-transparent edges (`raw_alpha < 0.999`) during PNG export, MCP mask reuse, live desktop preview, and `Save adjusted PNG`.
- Stateful temporal ConvGRU recurrence via `--sequence` (`alphacut cut`) and `sequence` (MCP `remove_background`) for ordered frame sequences on `omnisam-video-512.onnx`.
- Automatic model discovery priority (`omnisam-fg-1024.onnx` -> `omnisam-1024.onnx` -> `ben3-1024.onnx`), directory and preset (`omnisam-fg`, `omnisam`, `omnisam-video`, `ben3`) resolution for `--model` / `ALPHACUT_MODEL`, `model_kind` / `model_size` reporting in `doctor` and `get_engine_status`, and one-click detected model chips in desktop **Settings**.

## [0.1.2] - 2026-12-06

### Added

- MCP clients can set `reuse_mask` on consecutive `remove_background` calls to adjust cutout strength without repeating inference on the same model input (#11).

### Changed

- Reuse horizontally interpolated mask rows when scaling the mask up vertically during cutout composition (#10).

## [0.1.1] - 2026-12-03

### Changed

- Sample RGB8 and RGBA8 inputs directly during preprocessing, avoiding a full-resolution RGB copy while preserving model input values (#9).

## [0.1.0] - 2026-12-03

Initial open-source release shipped as `alphacut` (CLI), `alphacut-desktop` (GUI) and `AlphaCut-maxxing.app`, configured via `ALPHACUT_MODEL`, `ALPHACUT_ORT` and `ALPHACUT_COREML_CACHE` (legacy `BEN3_*` fallbacks supported).

### Added

- Rust + ONNX Runtime BEN3 inference core with Lanczos4 preprocessing, bilinear alpha upscaling, soft-alpha multiplication with existing alpha, atomic `_cutout.png` output and `--flip-ensemble`.
- DirectML (Windows), CoreML (macOS), NVIDIA CUDA EP (Linux, via CUDA-enabled `ALPHACUT_ORT`, API 30+) and CPU backends with automatic GPU-to-CPU fallback.
- Cross-platform `eframe` desktop GUI (`alphacut-desktop`) with file/folder drag-and-drop, side-by-side and split-slider comparison, `Checker` / `Dark` / `Light` / `Green` backdrops, persistent `settings.json` and Ctrl+O / Cmd+O picking.
- Adjustable cutout strength (`-100..=100`) across CLI (`--strength`), MCP (`strength`), settings and desktop GUI with live preview and zero-reinference `Save adjusted PNG`.
- Interactive pure-CPU Rust mask editing in `alphacut-desktop` with zero extra model download, including `View`, 1-click `Keep object` (`Shift` + click multi-select, preserving soft hair and edge halos), `Remove object`, soft `Erase` / `Restore` brushes (`Brush` `1%..=14%`), `Undo` (Ctrl+Z / Cmd+Z, 12 steps) and `Reset mask`.
- Per-user right-click integration via Settings or `alphacut menu`, adding `AlphaCut-maxxing · 背景を透過` (`HKCU`) on Windows Explorer, Finder Quick Action (`AlphaCut-maxxing.workflow`) on macOS, and `.desktop` launcher, hicolor icon (`assets/icon-256.png`), GNOME Files (Nautilus) script and KDE Dolphin service menu on Linux, plus optional `alphacut flect --manifest` Flect batch integration.
- Stdio MCP server (`remove_background`, `get_engine_status`), `alphacut` CLI (`cut`, `doctor`, `menu`, `mcp`), parity and MCP test harnesses, packaging scripts and GitHub Actions CI/Release workflows.
- First-class Linux packaging with MIT ONNX Runtime 1.31.1 CPU libraries (`libonnxruntime.so` and `libonnxruntime_providers_shared.so`) staged by `tools/install-runtime-linux.sh` and bundled into `alphacut-maxxing-linux-x64.tar.gz` (plus `.sha256`) by `tools/package-linux.sh`.
- macOS 14+ `AlphaCut-maxxing.app` bundle matching the pinned ONNX Runtime 1.31.1 arm64 dylib (`minos 14.0.0`).
- One-command model export (`tools/prepare-model.ps1` / `tools/prepare-model.sh`) with checksum-verified pinned downloads and the `ben3-mlx` selected-mask-head graph optimization (`ben3-1024.onnx`).
- Unauthenticated SHA-256-verified auto-download of the pinned CoreML-compatible `selected-v2` export (`ben3-1024.onnx`, `431,653,403` bytes) from `StudioYebisu-ship-it/AlphaCut-maxxing-ONNX` via `alphacut download-model`, first-run `alphacut cut` (unless `--no-download`) and `alphacut-desktop`, staging `BEN3-MIT.txt` and `DINOv3.md` beside the model.
- Brand and showcase assets in `assets/` (`banner.png`, `logo.png`, `icon.png`, `icon-256.png`, `icon-64.png`, `icon.ico` via `build.rs` + `app.rc`, `icon.icns`, `demo-wipe.gif` and `showcase-3subjects.png`).
- English and Japanese docs (`README.md`, `README.ja.md`), contributor acknowledgements (`CONTRIBUTORS.md`), prebuilt quick starts for Windows, macOS and Linux, pinned upstream credits and consolidated `licenses/THIRD-PARTY-NOTICES.md` shipped in all release archives.

### Fixed

- The selected-mask-head export now reshapes each gathered head weight and bias to its per-head shape, so the CoreML EP no longer fails the final `Conv` with `X num_dims does not match W num_dims` on macOS (#3, #5). The graph's `COREML_CACHE_KEY` changes with it, so CoreML programs compiled from the earlier graph are not reused. Existing `ben3-*.onnx` exports must be removed and re-exported with `tools/prepare-model.sh` / `tools/prepare-model.ps1` to pick up the fix.
- `--backend cpu` and the CPU session that `--backend auto` falls back to now set ONNX Runtime's automatic device policy to `PreferCPU`, preventing macOS CPU runs from registering 74 CoreML partitions per image and spiking memory to ~27 GB (#4, #6).
- `settings.rs` now calls `sync_all()` before atomically replacing `settings.json` (#7).
- `build.rs` now sorts Windows SDK version directories by parsed numeric version components instead of lexicographic path order (#8).
