# AlphaCut-maxxing

![AlphaCut-maxxing](assets/banner.png)

[English (README.md)](README.md)

OmniSAM および BEN3 モデルで画像の背景をローカルに透過させるアプリです。Rust + ONNX Runtime の単一エンジンがデスクトップアプリ (`alphacut-desktop` / `AlphaCut-maxxing.app`)、右クリックメニュー連携、CLI (`alphacut`)、MCP Server の 4 つの入り口を支えます。推論はすべて手元で完結し、全プラットフォームで GPU なしでも動作します (macOS `.app` と Linux tarball は MIT 版 ONNX Runtime 1.31.1 CPU ライブラリを同梱し、Windows 版は `install-runtime.ps1` で CPU + DirectML ランタイムを配置します)。手元に OmniSAM または BEN3 モデルがない場合、初回の対話操作 (`alphacut download-model`、`alphacut cut`、`alphacut-desktop`) ではシステムの `curl` 経由で API キーや Python 不要のまま `ben3-1024.onnx` を自動ダウンロードし、SHA-256 と MIT + Meta DINOv3 ライセンス付きで検証・配置します (MCP と Flect 連携では事前の取得・配置が必要です)。出力はフル解像度のソフトアルファ付き RGBA PNG として元画像の隣にアトミック保存され、元画像は変更されません。PNG / JPEG / WebP / BMP / TIFF の静止画に対応し、EXIF の向きを推論前に反映します (上限 16384x16384、50 メガピクセル)。ソースは [yebisu0529-ship-it/AlphaCut-maxxing](https://github.com/yebisu0529-ship-it/AlphaCut-maxxing) (Cargo パッケージ `alphacut-maxxing` / ライブラリ `alphacut_maxxing`)、プロダクトロゴは [assets/logo.png](assets/logo.png) です。

## ショーケース

![AlphaCut-maxxing wipe demo](assets/demo-wipe.gif)

Krea 2 のアニメキャラクターをローカルで透過した Before/After ワイプデモです。

![AlphaCut-maxxing 3-subject comparison](assets/showcase-3subjects.png)

逆光の Maine Coon 猫、レンジファインダーカメラ、Backlit Street Hair のポートレートについて Original / Transparent Cutout / Alpha Mask を並べた 3:2 比較シートです。掲載デモ用の 4 枚の入力画像は、いずれもリポジトリ作者が AlphaCut-maxxing 用に作成した AI 生成画像であり、本リポジトリの MIT ライセンスのもとで公開しています。

## 4 つの入り口

### デスクトップアプリ (`alphacut-desktop`)

- ファイルやフォルダをドロップ (深さ 3 まで走査、1 バッチ最大 64 枚)、または **Choose images** / Ctrl+O (macOS は Cmd+O) で開始します。Linux Wayland では上流の `winit` がファイルドロップイベントを発行しないため、**Choose images** / Ctrl+O を使うか `env -u WAYLAND_DISPLAY -u WAYLAND_SOCKET ./alphacut-desktop` で起動してください。
- プレビュー背景は `Checker` / `Dark` / `Light` / `Green`、比較表示は `Side-by-side` とドラッグ可能な `Split Slider` から切り替えられます。
- 対話的な **Mask** バーで手動仕上げができます。**View** はマスクを編集せずに現在の比較表示を確認し、**Keep object** はクリックした連結前景領域 (約 10% 以上のアルファコアとソフトハロ) を残します (**Shift** + クリックで保持領域を追加)。**Remove object** は分離された不要な連結前景オブジェクトを取り除きます。
- **Erase** / **Restore** ソフトブラシは **Brush** サイズ (`1%..=14%`) を調整でき、触れ合う被写体の分離や細部の修正をきれいに仕上げます (復元は元モデル前景の内側のみ)。**Undo** (Windows/Linux は Ctrl+Z、macOS は Cmd+Z、最大 12 ステップ) と **Reset mask** でやり直せます。
- マスク編集とリアルタイム **Strength** スライダー (`-100` から `100`、既定 `0`、プラスで淡いフリンジを除去、マイナスで細かい髪や半透明を保持) はすべて Rust の純粋 CPU 処理で、追加 AI モデルダウンロードも GPU 要件もゼロです。**Save adjusted PNG** はキャッシュ済みマスクから再推論なしに連番付きの新規 `_cutout (N).png` として保存し、既存の出力は上書きしません。
- カットアウト推論も GPU 不要で動作します (**Settings** の `Device: CPU`、`auto` は GPU 初期化失敗時に自動で CPU へフォールバック)。任意の `2x flip ensemble` は左右反転 2 パスの平均で髪やグラスの境界を安定させます。**Settings** では探索ディレクトリ内の検出済みモデル (`omnisam-fg-1024.onnx`、`omnisam-1024.onnx`、`omnisam-video-512.onnx`、`ben3-1024.onnx`、その他の `.onnx`) を `Auto` の隣からワンクリックで切り替えられ、`fg_rgb` 対応モデルでは半透明境界の色漏れ除去が有効になります (`FG decontam` 表示)。
- 出力は `<名前>_cutout.png` (重複時は ` (2)`, ` (3)`) として保存され、結果ビューに元解像度・使用デバイス・CPU フォールバックの有無を表示します。設定は `settings.json` として `%APPDATA%\AlphaCut-maxxing` (Windows)、`~/Library/Application Support/AlphaCut-maxxing` (macOS)、`$XDG_CONFIG_HOME/alphacut-maxxing` (Linux、既定 `~/.config/alphacut-maxxing`) に保存されます。

### 右クリックメニュー / Quick Action

**Settings** か `alphacut menu install` で現在のユーザー向けに導入し、`menu uninstall` で解除、`menu status` で状態を確認します。

- **Windows エクスプローラー** は対応拡張子ごとに `HKCU\Software\Classes\SystemFileAssociations` へ `AlphaCut-maxxing · 背景を透過` を登録します (管理者権限不要)。Windows 11 では **その他のオプションを確認** の下に表示されます。
- **macOS Finder** は `~/Library/Services` に Quick Action `AlphaCut-maxxing.workflow` (`--cut` 呼び出し) を配置し、**クイックアクション → AlphaCut-maxxing** を追加します (**このアプリケーションで開く** には登録しません)。
- **Linux** は `.desktop` ランチャー、hicolor PNG アイコン (`assets/icon-256.png`)、GNOME Files (Nautilus) スクリプト、KDE Dolphin サービスメニューを導入します。
- [Flect](integrations/flect/README.md) 自身のバッチ用エクスプローラー連携のバックエンドとして使うこともできます。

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

macOS / Linux では `./alphacut` を同じサブコマンドで実行します。

- `cut` は 1 枚以上の画像を処理します。`--model <パス|ディレクトリ|プリセット>` (`omnisam-fg`、`omnisam`、`omnisam-video`、`ben3`)、`--backend auto|cpu|gpu`、`--adapter <番号>` (Windows DirectML)、`--threads <数>`、`--flip-ensemble`、`--strength -100..=100` (既定 `0`)、`--sequence` (`omnisam-video-512.onnx` 使用時に連番入力へ ConvGRU 隠れ状態を引き継ぐ)、`--no-download` (自動モデル取得を無効化)、`--json` (入力ごとの JSON 結果)、`--profile <prefix>` (ONNX Runtime トレース)、`-o <出力PNG>` (単一入力用) を指定できます。
- `download-model` はピン留めした `ben3-1024.onnx` を API キー不要で `StudioYebisu-ship-it/AlphaCut-maxxing-ONNX` から取得し、SHA-256 検証のうえユーザーフォルダ (`-o <出力パス>` で変更可能) へ配置して `BEN3-MIT.txt` と `DINOv3.md` を同梱します。`cut` と `alphacut-desktop` もローカルモデルも明示上書きも無い場合のみ初回時に自動取得します。
- `doctor` は解決済みモデル、グラフ契約 (`Alpha only` / `Alpha + FG decontam` / `Video temporal + FG decontam`) と解像度、ランタイムライブラリ、要求バックエンド、アクティブデバイス、GPU フォールバック理由を表示します (`--json` 対応)。
- `menu install|uninstall|status` でユーザー向け右クリック連携を管理します (`--desktop <path>` でデスクトップ実行ファイルの場所を上書き可能)。

### MCP Server (`alphacut mcp`)

同じエンジンを Model Context Protocol (stdio) 経由で提供します。プロセスを起動したままにすると読み込み済みモデルを再利用でき、起動ユーザーと同じファイルシステム権限で動作します。

- `remove_background` は `inputs` (絶対パス 1 から 64 枚)、任意の `output` (単一入力時の新規 `.png` 絶対パス)、任意の `flip_ensemble`、`reuse_mask` (既定 `false`)、`strength` (`-100` から `100`、既定 `0`)、`sequence` (既定 `false`、`omnisam-video-512.onnx` 使用時に連続フレーム間で ConvGRU 状態を保持) を受け取り、画像ごとの成否・出力パス・解像度・デバイス・`fg_decontaminated` を返します。
- `get_engine_status` は解決済みモデル、読み込み済みの場合はグラフ種別と入力サイズ、ランタイム、アクティブなバックエンドとデバイスを返します (最初の `remove_background` 呼び出し前は `engine_loaded: false`、`active_device` は `null`)。

## 対応プラットフォーム

| プラットフォーム | 状態 | CPU | GPU | ネイティブランタイム |
| --- | --- | --- | --- | --- |
| Windows x64 | 実機で検証済み | 対応 | DirectML | `tools/install-runtime.ps1` が配置する `onnxruntime.dll` + `DirectML.dll` (Windows ML 2.6.93、ONNX Runtime 1.30.1) |
| macOS Apple Silicon (arm64) | Apple M3 Pro 実機で検証済み (CoreML + CPU) | 対応 | CoreML | `tools/install-runtime-macos.sh` が配置する `libonnxruntime.dylib` (ONNX Runtime 1.31.1、macOS 14+ / `minos 14.0.0`) |
| macOS Intel (x86_64) | システムのランタイムで動作 | 対応 | 非対応 | Homebrew `onnxruntime` を `ALPHACUT_ORT` で指定 |
| Linux x64 リリース / arm64 ソースビルド | ファーストクラス対応 (`ubuntu-latest` 上でビルドした `x64` tarball、glibc 2.34 以上、GUI / CLI / MCP、メニュー連携) | 対応 | NVIDIA CUDA EP (`ALPHACUT_ORT` で API 30 以上を指定) | 同梱の MIT ONNX Runtime 1.31.1 CPU (`libonnxruntime.so` + `libonnxruntime_providers_shared.so`)、`install-runtime-linux.sh` で再配置 |

- `auto` は GPU を試して初期化できなければ CPU にフォールバックし、すべての入り口で結果を通知します。ランタイムは ONNX Runtime API 30 以上が必要です。
- CoreML は `MLProgram` (`FastPrediction` 特殊化、静的入力形状、全コンピュートユニット) で動作し、コンパイル済みグラフをローカルキャッシュします。ピン留め済み macOS NuGet パッケージは `osx-arm64` のみ収録しており、Intel Mac では `brew install onnxruntime` の後、必要に応じて `ALPHACUT_ORT` に `/usr/local/lib/libonnxruntime.dylib` を指定してください。
- パッケージングスクリプトは `tools/package-windows.ps1`、`tools/package-macos.sh` (macOS 14 以降向け `AlphaCut-maxxing.app`)、`tools/package-linux.sh` (`alphacut-maxxing-linux-x64.tar.gz` + `.sha256`) です。

## クイックスタート

### ビルド済みリリースパッケージ

GitHub Releases から各プラットフォームのアーカイブと `.sha256` チェックサムを取得して展開します。実行ファイル、準備スクリプト、サードパーティ通知が同梱されています。

**Windows (`alphacut-maxxing-win-x64.zip`)**

```powershell
Expand-Archive .\alphacut-maxxing-win-x64.zip -DestinationPath .
cd .\alphacut-maxxing-win-x64
powershell -ExecutionPolicy Bypass -File .\install-runtime.ps1
.\alphacut-desktop.exe
```

`install-runtime.ps1` が CPU + DirectML ランタイム DLL を実行ファイルの隣に配置します。アプリ内の **Download BEN3 model (412 MiB)** ボタンか画像の選択・ドロップ、または CLI の `.\alphacut.exe download-model` で Python 不要のまま `ben3-1024.onnx` を自動取得・SHA-256 検証します。ダウンロードした ZIP 内のスクリプトには Zone.Identifier が付くため `-ExecutionPolicy Bypass` を指定してください。構成確認は `.\alphacut.exe doctor` で行えます。

**macOS (`alphacut-maxxing-macos-arm64.zip`)**

```bash
unzip alphacut-maxxing-macos-arm64.zip
cd alphacut-maxxing-macos-arm64
xattr -dr com.apple.quarantine "AlphaCut-maxxing.app"
open "AlphaCut-maxxing.app"
```

Apple Silicon 用の MIT `libonnxruntime.dylib` は `AlphaCut-maxxing.app/Contents/Frameworks` に同梱済みのため、アドホック署名バンドル向けの `xattr -dr com.apple.quarantine` 後、**Download BEN3 model (412 MiB)** ボタンか画像の選択・ドロップで `~/Library/Application Support/AlphaCut-maxxing/model/` へ自動ダウンロードして動作します。`./install-runtime-macos.sh` はランタイム再導入時か `.app` 外で単体 CLI を使う場合のみ実行してください。

**Linux (`alphacut-maxxing-linux-x64.tar.gz`)**

```bash
sha256sum -c alphacut-maxxing-linux-x64.tar.gz.sha256
tar -xzf alphacut-maxxing-linux-x64.tar.gz
cd alphacut-maxxing-linux-x64
./alphacut-desktop
```

MIT ONNX Runtime 1.31.1 CPU ライブラリが同梱済みで、システムに `curl` が入っていれば **Download BEN3 model (412 MiB)**、画像の選択・ドロップ、または `./alphacut download-model` から `${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing/model/` へモデルを自動配置します。フォルダ移動後の再配置には `./install-runtime-linux.sh`、CLI には `./alphacut cut` / `./alphacut doctor`、メニュー導入には `./alphacut menu install` を使ってください。

### ソースからビルド

全プラットフォームで Rust 1.92 以上が必要です (`uv` は `tools/prepare-model.*` でローカル再変換したい場合のみ必要です)。

**Windows** (MSVC Build Tools が必要)

```powershell
cargo build --locked --release --target x86_64-pc-windows-msvc
.\tools\prepare-model.ps1
.\tools\install-runtime.ps1 -Destination .\target\x86_64-pc-windows-msvc\release
.\tools\package-windows.ps1 -WithRuntime -Model .\dist\model\ben3-1024.onnx -Zip
.\dist\alphacut-maxxing-win-x64\alphacut-desktop.exe
```

**macOS** (Xcode Command Line Tools が必要)

```bash
cargo build --locked --release
./tools/install-runtime-macos.sh --dest target/release
./tools/prepare-model.sh
./tools/package-macos.sh --model dist/model/ben3-1024.onnx --with-runtime --zip
open dist/alphacut-maxxing-macos/"AlphaCut-maxxing.app"
```

`./tools/install-runtime-macos.sh` を `--dest` なしで実行すると `~/Library/Application Support/AlphaCut-maxxing` に `libonnxruntime.dylib` が配置され、単体 `target/release/alphacut` や未変更の `.app` から読み込めます。

**Linux** (GUI ビルドに X11 / Wayland / Mesa 開発パッケージ、実行にディスプレイサーバーが必要)

```bash
cargo build --locked --release
export ALPHACUT_MODEL=/path/to/ben3-1024.onnx
export ALPHACUT_ORT=/path/to/libonnxruntime.so
./target/release/alphacut cut photo.jpg
```

MIT CPU ランタイムは `./tools/install-runtime-linux.sh` で配置でき、`ALPHACUT_ORT` を CUDA 対応 `libonnxruntime.so` (API 30 以上) に向けると NVIDIA CUDA EP が有効になります。GUI は `./target/release/alphacut-desktop` で起動します。

## モデルの用意と探索順序

既定では、`alphacut download-model`、`alphacut cut` (`--no-download` 指定時を除く)、`alphacut-desktop` (ダウンロードボタン押下時または初回バッチ実行時) が CoreML 対応の `selected-v2` 版 `ben3-1024.onnx` (`431,653,403` バイト) をピン留め済みの [AlphaCut-maxxing-ONNX](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) から認証なしで取得し、SHA-256 を検証して `<user_data>/model/ben3-1024.onnx` に非上書きコミットするとともに MIT (`BEN3-MIT.txt`) と Meta DINOv3 (`DINOv3.md`) のライセンスファイルを隣に配置します。

ソースから ONNX 変換を再現・変更したい場合は、`tools/prepare-model.ps1` (Windows) と `tools/prepare-model.sh` (macOS / Linux) を使ってピン留めした [BEN3 safetensors チェックポイント](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI/tree/daa332318560b94800483f8670cbaf0c5dd1c4e9) と [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3/tree/cfce04a13e61694af02745df5314a39ccf09498f) の `ben3_runtime.py` を取得し、`uv` 管理の Python 3.13 環境で `tools/export_ben3.py` から `dist/model/ben3-1024.onnx` を生成できます。`--size 512|768|1024` で入力サイズを選び、`--weights` / `--reference` / `--output` でローカルファイルを再利用できます (自動探索は `ben3-1024.onnx` を探すため、`512` や `768` のカスタムモデルを使う場合は `--model`、`ALPHACUT_MODEL`、またはデスクトップ **Settings** で指定してください)。

既定では [ben3-mlx](https://github.com/kikutadev/ben3-mlx/tree/6788e4467a33e3d2dd15512c48c124e13c886830) の selected-mask-head 最適化を適用し、ArgMax + Gather で未使用の 2 ヘッドを実行しません (元の 3 ヘッド構成は `--all-mask-heads` / `-AllMaskHeads`)。Rust パイプラインは Lanczos4 リサイズ、ImageNet 正規化、推論、バイリニア拡大、既存アルファとの乗算、完全透明ピクセル (`alpha == 0`) の RGB ゼロ化、ICC プロファイル保持、アトミック書き込みを行います。RGB8・RGBA8 の前処理ではデコード済みの画素を直接参照し、元解像度の RGB バッファを追加で確保しません。マスクを縦方向に拡大して合成するときは、横方向に補間した2行を再利用します。

探索順序 (最初に一致したものが優先):

- **明示指定** (`--model` / `--ort` フラグやデスクトップ **Settings**) が最優先で、次いで環境変数 `ALPHACUT_MODEL`、`ALPHACUT_ORT`、`ALPHACUT_COREML_CACHE`。未設定時はレガシーの `BEN3_MODEL`、`BEN3_ORT`、`BEN3_COREML_CACHE` にフォールバックします。`--model` / `ALPHACUT_MODEL` には `.onnx` ファイル、モデル入りディレクトリ (既定優先順で解決)、またはプリセット名 (`omnisam-fg`、`omnisam`、`omnisam-video`、`ben3`) を指定できます。
- **対応 ONNX 契約**:
  - `omnisam-fg-1024.onnx`: `pixels [1, 3, 1024, 1024]` から `(alpha, fg_rgb)` を出力し、不透明内部の元 RGB を保ったまま半透明境界 (`alpha < 0.999`) のみ学習済みデコンタミネーションを適用します。
  - `omnisam-1024.onnx` / `ben3-1024.onnx`: `pixels [1, 3, S, S]` (`S` は `512 | 768 | 1024`) から `alpha` を出力します。
  - `omnisam-video-512.onnx`: 時系列状態引き継ぎ (`pixels`, `prev_alpha`, `prev_valid`, `prev_rgb`, `h_prev`) から `(alpha, fg_rgb, h_next)` を出力し、`--sequence` / MCP `sequence` に対応します。
- **モデル探索** は各探索ディレクトリ (実行ファイルの隣の `model/`、macOS `.app` 内の `Contents/Resources/model`、ユーザーデータフォルダ内の `model/`) ごとに `omnisam-fg-1024.onnx` → `omnisam-1024.onnx` → `ben3-1024.onnx` の順で探索します。
- **ランタイム探索** は実行ファイルの隣、次いで macOS は `.app` 内の `Contents/Frameworks`・`/opt/homebrew/lib`・`/usr/local/lib`・`~/Library/Application Support/AlphaCut-maxxing`、Linux は `${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing`・`/usr/local/lib`・`/usr/lib`・`/usr/lib/x86_64-linux-gnu`・`/usr/lib/aarch64-linux-gnu`・`/usr/lib64` の順です。
- **ユーザーフォルダ** は `%LOCALAPPDATA%\AlphaCut-maxxing` (Windows)、`~/Library/Application Support/AlphaCut-maxxing` (macOS)、`${XDG_DATA_HOME:-~/.local/share}/alphacut-maxxing` (Linux) を使い、レガシー名の `BEN3 Cutout` / `ben3-cutout` もフォールバックとして認識します。キャッシュは `~/Library/Caches/AlphaCut-maxxing/coreml-cache` (macOS) と `${XDG_CACHE_HOME:-~/.cache}/alphacut-maxxing/runtime-cache` (Linux) です。

## MCP クライアント設定

CLI の絶対パスと引数 `["mcp"]` を指定します (Windows 例):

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

`remove_background` と `get_engine_status` の両方が利用できます。`C:\Photos\portrait.jpg` や `/Users/you/Photos/portrait.jpg` のような絶対パスを渡すと入力の隣に保存され、`output` で別の新規 `.png` パスも指定できます。

同じ画像で複数の強度を試すには、同じ MCP セッションの初回と再調整時に `remove_background` で `"reuse_mask": true` を指定します。モデルに渡す画素値と `flip_ensemble` が一致すれば、直前のマスクを使い、現在の入力画像から新しい PNG を保存します。既定値は `false` です。有効時に保持するデータは 1024px モデルで最大 16 MiB です。

## 数値一致検証

`tools/check_parity.py` による Rust エンジン (`selected-head` グラフ) と ComfyUI-BEN3 PyTorch FP32 CPU ベースラインの比較結果:

| 画像 | サイズ (px) | アルファ MAE (8bit) | 最大誤差 (8bit) | ComfyUI との IoU | GPU と CPU の IoU |
| --- | --- | --- | --- | --- | --- |
| `dog.jpg` | 1546x1213 | 0.0161 | 10 | 0.999809 | 1.000000 |
| `messi.jpg` | 548x342 | 0.0243 | 37 | 0.999244 | 1.000000 |
| `illustration.png` | 540x811 | 0.0130 | 12 | 0.999920 | 1.000000 |

IoU はアルファ 0.5 を閾値とした一致率です。GPU は Windows DirectML で測定し、全サンプルで DirectML と CPU の差は 8bit アルファ換算 1 段階以内でした。

## Flect 連携

[integrations/flect/README.md](integrations/flect/README.md) は `9caf61b33995360e9e7b790532f7ddd7ca408bbb` にピン留めした [Flect](https://github.com/Ko7ayuki/Flect/tree/9caf61b33995360e9e7b790532f7ddd7ca408bbb) へパッチを当て、AI 背景透過アクションから `alphacut flect --manifest <file>` (input/output ペアの JSON 配列を 1 セッションで処理し、ファイルごとに 1 行の JSON を返す) を呼び出します。エクスプローラー連携・進捗・キャンセル・出力名は Flect 側が担い、`FLECT_BEN3_EXE` で `alphacut.exe` を指定します。

## 上流プロジェクトとライセンス

- [PramaLLC/BEN3](https://github.com/PramaLLC/BEN3/tree/852e1a702beec9ab1d2fed2f09c9e36899f14c4e) 公開マルチ仮説ジェネレーター (商用の融合ネットワークはプロプライエタリ)。
- [ComfyUI-BEN3](https://github.com/yebisu0529-ship-it/ComfyUI-BEN3/tree/cfce04a13e61694af02745df5314a39ccf09498f) 参照実装と数値基準。
- [Studio Yebisu BEN3 safetensors](https://huggingface.co/StudioYebisu-ship-it/BEN3-safetensors-ComfyUI/tree/daa332318560b94800483f8670cbaf0c5dd1c4e9) 検証済みチェックポイント。
- [AlphaCut-maxxing-ONNX](https://huggingface.co/StudioYebisu-ship-it/AlphaCut-maxxing-ONNX) selected-head `ben3-1024.onnx` の自動ダウンロード配布先。
- [ben3-mlx](https://github.com/kikutadev/ben3-mlx/tree/6788e4467a33e3d2dd15512c48c124e13c886830) selected-mask-head グラフ最適化の着想元。
- [Flect](https://github.com/Ko7ayuki/Flect/tree/9caf61b33995360e9e7b790532f7ddd7ca408bbb) エクスプローラー連携の接点とバッチ契約。

再配布時に添えるライセンスと表記:

- **コードとパッチ** は本リポジトリが [MIT](LICENSE)、Flect パッチが [Apache 2.0](licenses/Flect-Apache-2.0.txt) です。
- **BEN3 / DINOv3 モデル** の配布物と ONNX 派生物には [licenses/BEN3-MIT.txt](licenses/BEN3-MIT.txt) と別個ライセンスの [licenses/DINOv3.md](licenses/DINOv3.md) を添えてください。
- **ランタイムと通知** は Microsoft の別個再頒布条件 (`tools/package-windows.ps1 -WithRuntime`) に基づく `Windows-ML-LICENSE.txt` / `Windows-ML-ThirdPartyNotices.txt`、macOS / Linux ランタイム導入スクリプトが配置する `ONNXRuntime-LICENSE.txt` / `ONNXRuntime-ThirdPartyNotices.txt`、および全リリースパッケージ同梱の [licenses/THIRD-PARTY-NOTICES.md](licenses/THIRD-PARTY-NOTICES.md) (埋め込みフォント・直接依存 Rust クレート・モデル / 連携 / ランタイム通知を集約) を保持してください。

## コントリビューター

- [@penta2himajin](https://github.com/penta2himajin) (Kenya Nara) さんには、Apple M3 Pro 実機での検証、CoreML 版 `selected-head` 重みランク修正 (#3 / #5)、および macOS CPU セッションの `PreferCPU` 指定 (#4 / #6) を提供いただきました。
- [@Tamanekokko](https://github.com/Tamanekokko) (TamaneKanna) さんには、`settings.rs` での `sync_all()` 呼び出し不足の指摘 (#7) と `build.rs` の Windows SDK バージョン数値ソート修正 (#8) の提案をいただきました。
- [@TKY-27](https://github.com/TKY-27) (Ana) さんには、RGB8・RGBA8 画像の前処理で元解像度の不要な RGB バッファ確保とコピーを省く高速化・省メモリ改善 (#9)、マスク縦拡大時の横方向補間行の再利用 (#10)、および MCP で切り抜き強度を再調整する際に推論を省く `reuse_mask` 対応 (#11) を提供いただきました。
