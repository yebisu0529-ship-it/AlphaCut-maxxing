# AlphaCut-maxxing

![AlphaCut-maxxing](assets/banner.png)

[日本語版 (README.ja.md)](README.ja.md)

Local background removal powered by OmniSAM and BEN3. One Rust + ONNX Runtime engine backs all four entrypoints (desktop app, right-click menus, CLI and MCP server). Everything runs on your machine, with full CPU support on all platforms (MIT ONNX Runtime 1.31.1 CPU libraries are bundled in the macOS `.app` and Linux tarball, and Windows stages CPU + DirectML ONNX Runtime via `install-runtime.ps1`). On first interactive use (`alphacut download-model`, `alphacut cut`, or `alphacut-desktop`), `ben3-1024.onnx` downloads automatically from Hugging Face via system `curl` with SHA-256 verification under MIT and Meta DINOv3 terms if no local OmniSAM or BEN3 model is present, needing no Python or API key (MCP and Flect require preparing or downloading the model beforehand). Outputs are written atomically as full-resolution RGBA PNGs with soft alpha beside the originals, leaving source files untouched. Supports PNG, JPEG, WebP, BMP and TIFF still images with EXIF orientation applied before inference, up to 16384x16384 and 50 megapixels. Source lives at [yebisu0529-ship-it/AlphaCut-maxxing](https://github.com/yebisu0529-ship-it/AlphaCut-maxxing), with the product logo at [assets/logo.png](assets/logo.png).

## Showcase

![AlphaCut-maxxing wipe demo](assets/demo-wipe.gif)

Before/After animated wipe loop on a Krea 2 anime character, cut out locally with AlphaCut-maxxing.

![AlphaCut-maxxing 3-subject comparison](assets/showcase-3subjects.png)

3:2 comparison sheet showing Original, Transparent Cutout and Alpha Mask for a backlit Maine Coon cat, a mechanical rangefinder camera and a Backlit Street Hair portrait. All showcase inputs are AI-generated demo images created by the repository author for AlphaCut-maxxing and distributed under the repository MIT license.

## Entrypoints

### Desktop GUI (`alphacut-desktop`)

- Drop files or folders onto the window (folders scan up to depth 3, max 64 images per batch), or open files with **Choose images** / Ctrl+O (Cmd+O on macOS). On Linux Wayland, upstream `winit` does not emit file drop events, so use **Choose images** / Ctrl+O or launch with `env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET ./alphacut-desktop`.
- Preview cutouts over `Checker`, `Dark`, `Light` or `Green` backdrops in `Side-by-side` or draggable `Split Slider` comparison modes.
- Refine cutouts in the interactive **Mask** bar. **View** inspects the current comparison without altering the mask, **Keep object** isolates the clicked connected foreground region (~10% alpha core plus soft edge halo; **Shift** + click adds another kept region), and **Remove object** drops a clicked connected foreground object without disturbing separate subjects.
- **Erase** and **Restore** soft brushes with adjustable **Brush** size (`1%..=14%`) separate touching objects or clean fine edges, restoring only inside the original model foreground. **Undo** (Ctrl+Z on Windows/Linux, Cmd+Z on macOS, up to 12 steps) and **Reset mask** revert edits.
- All mask editing and the live **Strength** slider (`-100` to `100`, default `0`, where positive trims faint fringes and negative preserves fine hair or semi-transparent detail) run purely on CPU in Rust with zero extra AI model downloads and zero GPU requirement. **Save adjusted PNG** exports from the cached mask without re-running inference, writing a new numbered `_cutout (N).png` file without overwriting earlier outputs.
- Cutout inference also runs without a GPU by choosing `Device: CPU` in **Settings**, while `auto` falls back to CPU automatically when GPU initialization fails. Optional `2x flip ensemble` averages a mirrored second pass to steady tricky edges like hair and glass. In **Settings**, detected models (`omnisam-fg-1024.onnx`, `omnisam-1024.onnx`, `omnisam-video-512.onnx`, `ben3-1024.onnx`, or custom `.onnx` files in the model directories) appear as one-click chips beside `Auto`, and models with `fg_rgb` apply learned color decontamination along semi-transparent edges (`FG decontam` badge).
- Results save as `<name>_cutout.png` beside each source file (` (2)`, ` (3)` on collisions) and report source resolution, active device and any CPU fallback. Preferences (backend, model path, flip ensemble, strength, backdrop, comparison mode) persist in `settings.json` under `%APPDATA%\AlphaCut-maxxing` (Windows), `~/Library/Application Support/AlphaCut-maxxing` (macOS) or `$XDG_CONFIG_HOME/alphacut-maxxing` (Linux, default `~/.config/alphacut-maxxing`).

### Right-click integration

Install per user from **Settings** or `alphacut menu install`, remove with `menu uninstall`, and inspect with `menu status`.

- **Windows Explorer** registers `AlphaCut-maxxing · 背景を透過` under `HKCU\Software\Classes\SystemFileAssociations` for every supported extension, requiring no admin rights. On Windows 11 it appears under **Show more options**.
- **macOS Finder** writes the Quick Action `AlphaCut-maxxing.workflow` into `~/Library/Services` (invoking `--cut`), adding **Quick Actions → AlphaCut-maxxing** without registering Finder **Open With**.
- **Linux** installs a `.desktop` launcher, a hicolor PNG icon (`assets/icon-256.png`), a GNOME Files (Nautilus) script and a KDE Dolphin service menu.
- Alternatively, [Flect](integrations/flect/README.md) can use AlphaCut-maxxing as the backend for its own batch Explorer menu.

### CLI (`alphacut`)

```powershell
.\alphacut.exe download-model
.\alphacut.exe cut photo.jpg illustration.png
.\alphacut.exe cut --backend cpu --threads 8 photo.jpg -o photo-alpha.png
.\alphacut.exe cut --backend gpu --adapter 0 --json photo.jpg
.\alphacut.exe cut --flip-ensemble photo.jpg
.\alphacut.exe cut --strength 30 photo.jpg
.\alphacut.exe doctor --json
.\alphacut.exe menu install
```

- `cut` processes one or more images with `--model <path|dir|preset>` (`omnisam-fg`, `omnisam`, `omnisam-video`, `ben3`), `--backend auto|cpu|gpu`, `--adapter <index>` (Windows DirectML), `--threads <n>` (intra-op threads), `--flip-ensemble`, `--strength <-100..100>` (default `0`), `--sequence` (keep ConvGRU temporal hidden state across ordered frames with `omnisam-video-512.onnx`), `--no-download` (skip automatic first-run download), `--json` (one JSON result per input), `--profile <prefix>` (ONNX Runtime trace) and `-o <path>` (single-input output PNG).
- `download-model` downloads and SHA-256-verifies the pinned `ben3-1024.onnx` model into the per-user folder without an API key (`-o <path>` selects a custom path), writing `BEN3-MIT.txt` and `DINOv3.md` beside it. `cut` and `alphacut-desktop` also download it automatically on first use unless an OmniSAM/BEN3 model is already available or a custom model override is set.
- `doctor` prints the resolved model, graph contract (`Alpha only`, `Alpha + FG decontam`, or `Video temporal + FG decontam`) and size, runtime library, requested backend, active device and any GPU fallback reason (`--json` for machine-readable output).
- `menu install|uninstall|status` manages the per-user right-click integration (`--desktop <path>` overrides the desktop executable beside the CLI).

### MCP server (`alphacut mcp`)

Serves the engine over Model Context Protocol on stdio. Keep the process running to reuse the loaded model; it runs with the launching user's filesystem permissions.

- `remove_background` accepts `inputs` (1 to 64 absolute image paths), optional `output` (new absolute `.png` path for a single input), optional `flip_ensemble`, optional `reuse_mask` (default `false`), optional `strength` (`-100` to `100`, default `0`) and optional `sequence` (default `false`, carries ConvGRU state across ordered inputs when `omnisam-video-512.onnx` is loaded), returning per-image status, output path, dimensions, device and `fg_decontaminated`.
- `get_engine_status` reports the resolved model, graph kind and size when loaded, runtime library, active backend and device (`engine_loaded: false` and `active_device` `null` before the first `remove_background` call).

## Platform support

| Platform | Status | CPU | GPU | Native runtime |
| --- | --- | --- | --- | --- |
| Windows x64 | Verified on hardware | Yes | DirectML | `onnxruntime.dll` + `DirectML.dll` via `tools/install-runtime.ps1` (Windows ML 2.6.93, ONNX Runtime 1.30.1) |
| macOS Apple Silicon (arm64) | Verified on Apple M3 Pro (CoreML + CPU) | Yes | CoreML | `libonnxruntime.dylib` via `tools/install-runtime-macos.sh` (ONNX Runtime 1.31.1, macOS 14+ / `minos 14.0.0`) |
| macOS Intel (x86_64) | Runs with system runtime | Yes | Not available | Homebrew `onnxruntime` via `ALPHACUT_ORT` |
| Linux x64 release / arm64 source build | First-class (`x64` tarball on `ubuntu-latest`, glibc 2.34+, GUI, CLI, MCP, menus) | Yes | NVIDIA CUDA EP via `ALPHACUT_ORT` (API 30+) | Bundled MIT ONNX Runtime 1.31.1 CPU (`libonnxruntime.so` + `libonnxruntime_providers_shared.so`), restaged by `install-runtime-linux.sh` |

- `auto` tries the GPU first and falls back to CPU if initialization fails, reporting fallback across every entrypoint. Runtime libraries must expose ONNX Runtime API 30 or later.
- CoreML runs as `MLProgram` with `FastPrediction` specialization, static input shapes and all compute units, caching compiled graphs locally. The pinned macOS NuGet package ships `osx-arm64` only; on Intel Macs run `brew install onnxruntime` and set `ALPHACUT_ORT` to `/usr/local/lib/libonnxruntime.dylib` if needed.
- Packaging scripts are `tools/package-windows.ps1`, `tools/package-macos.sh` (macOS 14+ `AlphaCut-maxxing.app`) and `tools/package-linux.sh` (`alphacut-maxxing-linux-x64.tar.gz` + `.sha256`).

## Quick start

### Prebuilt releases

Download the platform archive and its `.sha256` checksum from GitHub Releases and unpack it. Each archive includes the executables, setup scripts and bundled third-party notices.

**Windows (`alphacut-maxxing-win-x64.zip`)**

```powershell
Expand-Archive .\alphacut-maxxing-win-x64.zip -DestinationPath .
cd .\alphacut-maxxing-win-x64
powershell -ExecutionPolicy Bypass -File .\install-runtime.ps1
.\alphacut-desktop.exe
```

`install-runtime.ps1` stages the CPU + DirectML runtime DLLs beside the executables. In the desktop app, click **Download BEN3 model (412 MiB)** or choose/drop images to download and verify `ben3-1024.onnx` automatically via `curl`, or run `.\alphacut.exe download-model` in the CLI with no Python needed. Use `-ExecutionPolicy Bypass` because downloaded ZIP scripts carry a Zone.Identifier mark. Verify with `.\alphacut.exe doctor`.

**macOS (`alphacut-maxxing-macos-arm64.zip`)**

```bash
unzip alphacut-maxxing-macos-arm64.zip
cd alphacut-maxxing-macos-arm64
xattr -dr com.apple.quarantine "AlphaCut-maxxing.app"
open "AlphaCut-maxxing.app"
```

The MIT `libonnxruntime.dylib` (Apple Silicon) is already bundled in `AlphaCut-maxxing.app/Contents/Frameworks`, so after `xattr -dr com.apple.quarantine` for the ad-hoc signed bundle, click **Download BEN3 model (412 MiB)** or choose/drop an image to auto-download `ben3-1024.onnx` into `~/Library/Application Support/AlphaCut-maxxing/model/`. Run `./install-runtime-macos.sh` only to reinstall the runtime or use the standalone CLI outside the `.app`.

**Linux (`alphacut-maxxing-linux-x64.tar.gz`)**

```bash
sha256sum -c alphacut-maxxing-linux-x64.tar.gz.sha256
tar -xzf alphacut-maxxing-linux-x64.tar.gz
cd alphacut-maxxing-linux-x64
./alphacut-desktop
```

The tarball bundles the MIT ONNX Runtime 1.31.1 CPU libraries. With system `curl` installed, click **Download BEN3 model (412 MiB)**, choose or drop images, or run `./alphacut download-model` to fetch and verify `ben3-1024.onnx` into `${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing/model/`. Use `./install-runtime-linux.sh` to restage the runtime if moved, `./alphacut cut` / `./alphacut doctor` for the CLI, and `./alphacut menu install` for desktop and file-manager menus.

### Build from source

All platforms require Rust 1.92+. `uv` is optional and only needed when re-exporting ONNX weights locally with `tools/prepare-model.*`.

**Windows** (MSVC Build Tools required)

```powershell
cargo build --locked --release --target x86_64-pc-windows-msvc
.\tools\prepare-model.ps1
.\tools\install-runtime.ps1 -Destination .\target\x86_64-pc-windows-msvc\release
.\tools\package-windows.ps1 -WithRuntime -Model .\dist\model\ben3-1024.onnx -Zip
.\dist\alphacut-maxxing-win-x64\alphacut-desktop.exe
```

**macOS** (Xcode Command Line Tools required)

```bash
cargo build --locked --release
./tools/install-runtime-macos.sh --dest target/release
./tools/prepare-model.sh
./tools/package-macos.sh --model dist/model/ben3-1024.onnx --with-runtime --zip
open dist/alphacut-maxxing-macos/"AlphaCut-maxxing.app"
```

Running `./tools/install-runtime-macos.sh` without `--dest` installs `libonnxruntime.dylib` into `~/Library/Application Support/AlphaCut-maxxing` for standalone `target/release/alphacut` or unmodified `.app` runs.

**Linux** (X11/Wayland/Mesa dev packages required for GUI build, display server at runtime)

```bash
cargo build --locked --release
export ALPHACUT_MODEL=/path/to/ben3-1024.onnx
export ALPHACUT_ORT=/path/to/libonnxruntime.so
./target/release/alphacut cut photo.jpg
```

Run `./tools/install-runtime-linux.sh` to stage the MIT CPU runtime, or point `ALPHACUT_ORT` at a CUDA-enabled `libonnxruntime.so` (API 30+) to enable the NVIDIA CUDA EP. Launch the GUI with `./target/release/alphacut-desktop`.

## Model preparation and resolution order

By default, `alphacut download-model`, `alphacut cut` (unless `--no-download`) and `alphacut-desktop` (on Download button click or first batch) download the CoreML-compatible `selected-v2` export of `ben3-1024.onnx` (`431,653,403` bytes) unauthenticated via system `curl` from [AlphaCut-maxxing-ONNX](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) at a pinned commit, verify its SHA-256 checksum, save without clobbering to `<user_data>/model/ben3-1024.onnx`, and stage both MIT (`BEN3-MIT.txt`) and Meta DINOv3 (`DINOv3.md`) license notices beside it.

To reproduce or customize the ONNX export from source instead, `tools/prepare-model.ps1` (Windows) and `tools/prepare-model.sh` (macOS/Linux) download the pinned [BEN3 safetensors checkpoint](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI/tree/daa332318560b94800483f8670cbaf0c5dd1c4e9) and [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3/tree/cfce04a13e61694af02745df5314a39ccf09498f) `ben3_runtime.py`, verify both SHA-256 checksums, create a uv-managed Python 3.13 environment with pinned dependencies, and run `tools/export_ben3.py` to write `dist/model/ben3-1024.onnx` by default. Use `--size 512|768|1024` for input size and `--weights`, `--reference` and `--output` for local files; because automatic discovery looks for `ben3-1024.onnx`, pass `--model`, set `ALPHACUT_MODEL`, or select the file in Settings when using custom 512px or 768px exports.

By default the exporter applies the selected-mask-head optimization from [ben3-mlx](https://github.com/kikutadev/ben3-mlx/tree/6788e4467a33e3d2dd15512c48c124e13c886830) (ArgMax + Gather so unused mask heads never run; pass `--all-mask-heads` / `-AllMaskHeads` for the original three-head graph). The Rust pipeline resizes with Lanczos4, normalizes with ImageNet mean/std, runs inference, bilinearly upscales the mask, multiplies existing alpha, zeroes RGB on fully transparent pixels (`alpha == 0`), preserves the source ICC profile, and writes the PNG atomically. RGB8 and RGBA8 preprocessing reads the decoded pixels directly, avoiding an additional full-resolution RGB buffer. When enlarging the output mask vertically, the compositor reuses two rows of horizontally interpolated values.

Resolution order (first match wins):

- **Explicit overrides** take priority (`--model` / `--ort` flags or desktop **Settings**), followed by `ALPHACUT_MODEL`, `ALPHACUT_ORT` and `ALPHACUT_COREML_CACHE`. Legacy `BEN3_MODEL`, `BEN3_ORT` and `BEN3_COREML_CACHE` remain supported as fallbacks when `ALPHACUT_*` variables are unset. `--model` / `ALPHACUT_MODEL` accepts a `.onnx` file path, a directory containing models (resolved in default priority order), or a preset name (`omnisam-fg`, `omnisam`, `omnisam-video`, `ben3`).
- **Supported ONNX contracts**:
  - `omnisam-fg-1024.onnx`: `pixels [1, 3, 1024, 1024]` to `(alpha, fg_rgb)` with learned edge color decontamination (applied where raw alpha is `< 0.999`, preserving opaque interior RGB untouched).
  - `omnisam-1024.onnx` / `ben3-1024.onnx`: `pixels [1, 3, S, S]` (`S` in `512 | 768 | 1024`) to `alpha`.
  - `omnisam-video-512.onnx`: stateful temporal recurrence (`pixels`, `prev_alpha`, `prev_valid`, `prev_rgb`, `h_prev`) to `(alpha, fg_rgb, h_next)` for `--sequence` / MCP `sequence`.
- **Model fallbacks** check each search directory (`model/` beside the executable, `Contents/Resources/model` inside the macOS `.app`, then `model/` in the per-user data folder) in priority order: `omnisam-fg-1024.onnx` → `omnisam-1024.onnx` → `ben3-1024.onnx`.
- **Runtime fallbacks** check beside the executable, then on macOS `Contents/Frameworks` inside `.app`, `/opt/homebrew/lib`, `/usr/local/lib` and `~/Library/Application Support/AlphaCut-maxxing`, and on Linux `${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing`, `/usr/local/lib`, `/usr/lib`, `/usr/lib/x86_64-linux-gnu`, `/usr/lib/aarch64-linux-gnu` and `/usr/lib64`.
- **Per-user folders** use `%LOCALAPPDATA%\AlphaCut-maxxing` (Windows), `~/Library/Application Support/AlphaCut-maxxing` (macOS) and `${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing` (Linux), honoring legacy `BEN3 Cutout` / `ben3-cutout` folders as fallbacks. Caches live in `~/Library/Caches/AlphaCut-maxxing/coreml-cache` (macOS) and `${XDG_CACHE_HOME:-~/.cache}/alphacut-maxxing/runtime-cache` (Linux).

## MCP client configuration

Point your MCP client at the CLI's absolute path with `["mcp"]` (Windows):

```json
{
  "mcpServers": {
    "alphacut-maxxing": {
      "command": "C:\\Apps\\AlphaCut-maxxing\\alphacut.exe",
      "args": ["mcp"]
    }
  }
}
```

macOS `.app`:

```json
{
  "mcpServers": {
    "alphacut-maxxing": {
      "command": "/Applications/AlphaCut-maxxing.app/Contents/MacOS/alphacut",
      "args": ["mcp"]
    }
  }
}
```

Both `remove_background` and `get_engine_status` are exposed. Pass absolute paths (e.g., `C:\Photos\portrait.jpg` or `/Users/you/Photos/portrait.jpg`); omit `output` to save beside the input or supply a new `.png` path.

To try several strengths on one image, set `"reuse_mask": true` on the first `remove_background` call and on each adjustment in the same MCP session. With matching model input and `flip_ensemble`, the server reuses the last mask and writes a new PNG using the current source image. This option defaults to `false` and retains up to 16 MiB for the 1024px model when enabled.

## Numerical parity

`tools/check_parity.py` compares the Rust engine (`selected-head` graph) against the pinned ComfyUI-BEN3 PyTorch FP32 CPU baseline:

| Image | Size (px) | Alpha MAE (8-bit) | Max diff (8-bit) | IoU vs ComfyUI | GPU vs CPU IoU |
| --- | --- | --- | --- | --- | --- |
| `dog.jpg` | 1546x1213 | 0.0161 | 10 | 0.999809 | 1.000000 |
| `messi.jpg` | 548x342 | 0.0243 | 37 | 0.999244 | 1.000000 |
| `illustration.png` | 540x811 | 0.0130 | 12 | 0.999920 | 1.000000 |

IoU is measured at the 0.5 alpha threshold. GPU numbers used Windows DirectML; DirectML and CPU stay within one 8-bit alpha step on every sample.

## Flect integration

[integrations/flect/README.md](integrations/flect/README.md) patches [Flect](https://github.com/Ko7ayuki/Flect/tree/9caf61b33995360e9e7b790532f7ddd7ca408bbb) (`9caf61b33995360e9e7b790532f7ddd7ca408bbb`) so its AI background-removal action invokes `alphacut flect --manifest <file>` (a JSON list of input/output pairs processed in one session, returning one JSON line per file) while keeping Flect's Explorer menu, progress UI, cancellation and naming. Set `FLECT_BEN3_EXE` to point to `alphacut.exe`.

## Upstream and licensing

- [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3/tree/852e1a702beec9ab1d2fed2f09c9e36899f14c4e) public multi-hypothesis generator (commercial fusion network is proprietary).
- [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3/tree/cfce04a13e61694af02745df5314a39ccf09498f) reference implementation and numerical baseline.
- [Studio Yebisu BEN3 safetensors](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI/tree/daa332318560b94800483f8670cbaf0c5dd1c4e9) verified checkpoint.
- [AlphaCut-maxxing-ONNX](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) prebuilt selected-head `ben3-1024.onnx` auto-download mirror.
- [ben3-mlx](https://github.com/kikutadev/ben3-mlx/tree/6788e4467a33e3d2dd15512c48c124e13c886830) selected-mask-head graph optimization.
- [Flect](https://github.com/Ko7ayuki/Flect/tree/9caf61b33995360e9e7b790532f7ddd7ca408bbb) Explorer integration point and batch contract.

Licensing and redistribution notices:

- **Code and patches** are [MIT](LICENSE) for this repository and [Apache 2.0](licenses/Flect-Apache-2.0.txt) for the Flect patch.
- **BEN3 / DINOv3 models** require [licenses/BEN3-MIT.txt](licenses/BEN3-MIT.txt) and the separate DINOv3 license ([licenses/DINOv3.md](licenses/DINOv3.md)) with distributed weights and ONNX derivatives.
- **Runtimes and notices** require `Windows-ML-LICENSE.txt` and `Windows-ML-ThirdPartyNotices.txt` under Microsoft's separate redistributable terms (`tools/package-windows.ps1 -WithRuntime`), `ONNXRuntime-LICENSE.txt` and `ONNXRuntime-ThirdPartyNotices.txt` from the macOS/Linux runtime installers, and [licenses/THIRD-PARTY-NOTICES.md](licenses/THIRD-PARTY-NOTICES.md) (bundled in every release archive covering embedded fonts, direct Rust crates, model, integration and runtime notices).

## Contributors

- [@penta2himajin](https://github.com/penta2himajin) (Kenya Nara) ran Apple Silicon M3 Pro hardware validation, fixed the CoreML `selected-head` weight rank (#3 / #5), and set `PreferCPU` so macOS CPU runs avoid accidental CoreML partitions (#4 / #6).
- [@Tamanekokko](https://github.com/Tamanekokko) (TamaneKanna) reported the missing `sync_all()` durability step in `settings.rs` (#7) and the non-numeric Windows SDK directory sort order in `build.rs` (#8).
- [@TKY-27](https://github.com/TKY-27) (Ana) eliminated the extra full-resolution RGB copy during RGB8 and RGBA8 preprocessing while preserving bit-identical model inputs (#9), reused horizontally interpolated mask rows when upscaling vertically (#10), and added MCP `reuse_mask` to skip redundant inference during strength re-adjustments (#11).
