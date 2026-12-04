#!/usr/bin/env python3
r"""Standalone end-to-end verifier for the `alphacut mcp` stdio server.

This script launches `alphacut mcp` as a child process, speaks JSON-RPC
2.0 over newline-delimited stdio (the MCP stdio transport) and exercises the
complete tool contract:

  1. `initialize` handshake advertises the `tools` server capability.
  2. `tools/list` exposes `remove_background` and `get_engine_status`.
  3. `get_engine_status` reports model/runtime present and engine not yet
     loaded.
  4. `remove_background` rejects inputs that do not exist.
  5. A single-image run produces an RGBA cutout with the original
     dimensions and a non-trivial alpha channel.
  6. A `flip_ensemble` run produces the same kind of valid cutout.
  7. An out-of-range `strength` is rejected cleanly and an in-range
     `strength` produces a valid cutout whose transparent pixels carry
     zero RGB.
  8. A batched run (no explicit output) writes `<stem>_cutout.png` files
     next to each input.
  9. A final `get_engine_status` reports the engine loaded and an active
     device.

On success the last thing printed to stdout is a JSON summary with
`"ok": true` and the process exits 0. Any contract violation prints a JSON
summary with `"ok": false` and exits 1. Every failure message embeds the
child's captured stderr to make diagnosis easy.

Dependencies: the Python 3 standard library only, plus Pillow (`PIL.Image`)
and NumPy for PNG validation.

Example:
    python tools/test_mcp.py \
        --exe target/release/alphacut \
        --model dist/model/ben3-1024.onnx \
        --ort onnxruntime/lib/libonnxruntime.dylib \
        --backend auto \
        --output-dir artifacts/mcp-e2e \
        assets/sample01.png assets/sample02.png
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_TIMEOUT_S = 120.0
SHUTDOWN_TIMEOUT_S = 15.0

_EOF = object()  # sentinel the stdout pump enqueues once the pipe closes

_proc = None  # subprocess.Popen running `alphacut mcp`
_stdout_q = queue.Queue()  # every stdout line of the child, in arrival order
_stderr_lines = []  # captured child stderr, for failure diagnostics
_stderr_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Child process plumbing
# ---------------------------------------------------------------------------


def _stderr_text() -> str:
    with _stderr_lock:
        return "\n".join(_stderr_lines)


def _fail_suffix() -> str:
    return "\n--- alphacut stderr ---\n" + (_stderr_text() or "(empty)")


def _pump_stdout() -> None:
    """Daemon thread: forward each stdout line into _stdout_q, then EOF."""
    try:
        for raw in _proc.stdout:
            _stdout_q.put(raw.rstrip("\r\n"))
    except Exception:
        pass
    finally:
        _stdout_q.put(_EOF)


def _pump_stderr() -> None:
    """Daemon thread: capture stderr text for diagnostics."""
    try:
        for raw in _proc.stderr:
            with _stderr_lock:
                _stderr_lines.append(raw.rstrip("\r\n"))
    except Exception:
        pass


def launch(args) -> list:
    """Start `alphacut mcp` with global flags before the subcommand."""
    global _proc

    exe = args.exe.resolve()
    if not exe.is_file():
        raise SystemExit(f"--exe does not exist: {exe}")
    for flag, value in (("--model", args.model), ("--ort", args.ort)):
        if value is not None and not value.exists():
            raise SystemExit(f"{flag} path does not exist: {value}")

    command = [str(exe)]
    if args.model is not None:
        command += ["--model", str(args.model)]
    if args.ort is not None:
        command += ["--ort", str(args.ort)]
    command += ["--backend", args.backend, "mcp"]

    _proc = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )
    threading.Thread(target=_pump_stdout, daemon=True).start()
    threading.Thread(target=_pump_stderr, daemon=True).start()
    return command


def _kill() -> None:
    """Best-effort teardown so a failing test never leaves a stray child."""
    proc = _proc
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


def shutdown(timeout: float = SHUTDOWN_TIMEOUT_S) -> int:
    """Close stdin, require a clean exit within `timeout`, return the code."""
    proc = _proc
    if proc is None:
        raise AssertionError("alphacut mcp was never launched")
    try:
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise AssertionError(
            f"alphacut mcp did not exit within {timeout:.0f}s after stdin close; "
            f"killed (returncode={proc.returncode}){_fail_suffix()}"
        ) from exc
    check(
        proc.returncode == 0,
        f"alphacut mcp exited with returncode {proc.returncode}{_fail_suffix()}",
    )
    return proc.returncode


# ---------------------------------------------------------------------------
# JSON-RPC helpers
# ---------------------------------------------------------------------------


def rpc(method, params, req_id, timeout=DEFAULT_TIMEOUT_S):
    """Send one JSON-RPC request and return the response with a matching id.

    The MCP stdio transport keeps stdout strictly newline-delimited JSON, so
    any non-empty line that fails `json.loads` is a hard failure. Server
    messages without the requested id (notifications and unrelated traffic)
    are skipped. Raises TimeoutError / EOFError with the captured stderr when
    the child stalls or terminates.
    """
    proc = _proc
    if proc is None or proc.poll() is not None:
        state = "never started" if proc is None else f"returncode={proc.returncode}"
        raise RuntimeError(
            f"cannot call {method!r}: alphacut mcp is not running ({state}){_fail_suffix()}"
        )

    request = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
    try:
        proc.stdin.write(request + "\n")
        proc.stdin.flush()
    except (BrokenPipeError, OSError) as exc:
        raise RuntimeError(
            f"failed to send request {method!r} (id={req_id}): {exc}{_fail_suffix()}"
        ) from exc

    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"timed out after {timeout:.0f}s waiting for response id={req_id} "
                f"to {method!r}{_fail_suffix()}"
            )
        try:
            line = _stdout_q.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError(
                f"timed out after {timeout:.0f}s waiting for response id={req_id} "
                f"to {method!r}{_fail_suffix()}"
            ) from exc
        if line is _EOF:
            raise EOFError(
                f"alphacut mcp closed stdout before answering {method!r} (id={req_id}); "
                f"returncode={proc.poll()}{_fail_suffix()}"
            )
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"stray non-JSON line on stdout: {line!r}{_fail_suffix()}") from exc
        if not isinstance(message, dict) or message.get("id") != req_id:
            continue  # server notification or unrelated message: skip it
        return message


def notify(method, params) -> None:
    """Send a JSON-RPC notification (no id) to the child."""
    proc = _proc
    if proc is None or proc.poll() is not None:
        raise RuntimeError(
            f"cannot notify {method!r}: alphacut mcp is not running{_fail_suffix()}"
        )
    payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
    try:
        proc.stdin.write(payload + "\n")
        proc.stdin.flush()
    except (BrokenPipeError, OSError) as exc:
        raise RuntimeError(
            f"failed to send notification {method!r}: {exc}{_fail_suffix()}"
        ) from exc


def extract_structured(resp):
    """Return the structured payload of a tools/call response.

    Prefers `result.structuredContent` and falls back to parsing
    `result.content[0].text` as JSON.
    """
    if "result" not in resp:
        raise AssertionError(f"expected a result object, got: {json.dumps(resp)[:400]}")
    result = resp["result"]
    structured = result.get("structuredContent")
    if structured is not None:
        return structured
    content = result.get("content") or []
    if not content:
        raise AssertionError(
            f"tools/call response has neither structuredContent nor content: "
            f"{json.dumps(resp)[:400]}"
        )
    text = content[0].get("text", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise AssertionError(
            f"tools/call content[0].text is not JSON: {text[:200]!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def check(condition, message) -> None:
    if not condition:
        raise AssertionError(message)


def validate_cutout(path: Path, expected_size, label: str) -> None:
    """Assert `path` is an RGBA PNG of `expected_size` with a real alpha range."""
    if not path.is_file():
        raise AssertionError(f"{label}: expected cutout file was not written: {path}")
    with Image.open(path) as image:
        file_format = image.format
        mode = image.mode
        size = image.size
        alpha = np.asarray(image)[:, :, 3] if image.mode == "RGBA" else None
    check(file_format == "PNG", f"{label}: {path} is not a PNG (format={file_format!r})")
    check(mode == "RGBA", f"{label}: {path} is not RGBA (mode={mode!r})")
    check(
        size == tuple(expected_size),
        f"{label}: size {size} does not match original {tuple(expected_size)}",
    )
    if alpha is None:
        raise AssertionError(f"{label}: {path} has no alpha channel (mode={mode!r})")
    alpha_min, alpha_max = int(alpha.min()), int(alpha.max())
    check(
        alpha_min < 50 and alpha_max > 200,
        f"{label}: alpha channel is trivial (min={alpha_min}, max={alpha_max}) in {path}",
    )


def prepare_run_dir(output_dir: Path) -> Path:
    """Create a fresh timestamped subdir under --output-dir for this run.

    Every run gets its own unique directory, so concurrent or same-second
    invocations never delete or overwrite an existing run's artifacts.
    """
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("mcp-e2e-%Y%m%d-%H%M%S-"), dir=output_dir))


# ---------------------------------------------------------------------------
# Test sequence
# ---------------------------------------------------------------------------


def run_tests(args, first_abs: Path) -> Path:
    """Exercise the MCP tool contract end to end; returns the run directory."""
    run_dir = prepare_run_dir(args.output_dir)
    single_out = run_dir / "single_cutout.png"
    flip_out = run_dir / "flip_cutout.png"

    with Image.open(first_abs) as original_image:
        original_size = original_image.size

    # 1. initialize handshake
    resp = rpc(
        "initialize",
        {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "test_mcp", "version": "0.1"},
        },
        req_id=1,
    )
    check(
        "tools" in resp.get("result", {}).get("capabilities", {}),
        f"initialize response does not advertise the tools capability: "
        f"{json.dumps(resp)[:400]}",
    )

    # 2. initialized notification
    notify("notifications/initialized", {})

    # 3. tools/list
    resp = rpc("tools/list", {}, req_id=2)
    tool_names = {tool.get("name") for tool in resp.get("result", {}).get("tools", [])}
    check(
        {"remove_background", "get_engine_status"} <= tool_names,
        f"tools/list is missing expected tools; got {sorted(str(name) for name in tool_names)}",
    )

    # 4. get_engine_status before the first inference
    resp = rpc("tools/call", {"name": "get_engine_status", "arguments": {}}, req_id=3)
    check(
        not resp["result"].get("isError"),
        f"get_engine_status failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(
        data.get("model_exists") is True,
        f"get_engine_status: model_exists is not true: {data}",
    )
    check(
        data.get("runtime_exists") is True,
        f"get_engine_status: runtime_exists is not true: {data}",
    )
    check(
        data.get("engine_loaded") is False,
        f"get_engine_status: engine_loaded should be false before first use: {data}",
    )

    # 5. nonexistent inputs must be reported as error results, not crashes:
    #    a relative path and a nonexistent local absolute path are both rejected
    resp = rpc(
        "tools/call",
        {"name": "remove_background", "arguments": {"inputs": ["relative/path.png"]}},
        req_id=4,
    )
    check(
        resp["result"].get("isError") is True,
        f"remove_background should reject a nonexistent relative input: {json.dumps(resp)[:400]}",
    )
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {"inputs": [str((run_dir / "does-not-exist.png").resolve())]},
        },
        req_id=5,
    )
    check(
        resp["result"].get("isError") is True,
        f"remove_background should reject a nonexistent absolute input: {json.dumps(resp)[:400]}",
    )

    # 6. single image with an explicit output path
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {"inputs": [str(first_abs)], "output": str(single_out)},
        },
        req_id=6,
    )
    check(
        not resp["result"].get("isError"),
        f"single remove_background failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(data.get("succeeded") == 1, f"single remove_background: succeeded != 1: {data}")
    check(data.get("failed") == 0, f"single remove_background: failed != 0: {data}")
    items = data.get("results") or []
    check(
        len(items) == 1 and isinstance(items[0].get("result"), dict),
        f"single remove_background: missing per-item result: {data}",
    )
    item = items[0]["result"]
    check(
        "elapsed_ms" in item and item["elapsed_ms"] >= 0,
        f"single remove_background: elapsed_ms is missing or negative: {data}",
    )
    validate_cutout(single_out, original_size, "single output")

    # 7. single image with the flip ensemble enabled
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {
                "inputs": [str(first_abs)],
                "output": str(flip_out),
                "flip_ensemble": True,
            },
        },
        req_id=7,
    )
    check(
        not resp["result"].get("isError"),
        f"flip-ensemble remove_background failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(
        data.get("succeeded") == 1,
        f"flip-ensemble remove_background: succeeded != 1: {data}",
    )
    validate_cutout(flip_out, original_size, "flip-ensemble output")

    # 8. strength contract: an out-of-range value is rejected cleanly and an
    #    in-range value produces a valid cutout
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {"inputs": [str(first_abs)], "strength": 150},
        },
        req_id=8,
    )
    check(
        resp["result"].get("isError") is True,
        f"remove_background should reject out-of-range strength 150: {json.dumps(resp)[:400]}",
    )
    strength_out = run_dir / "strength_cutout.png"
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {
                "inputs": [str(first_abs)],
                "output": str(strength_out),
                "strength": 30,
                "reuse_mask": True,
            },
        },
        req_id=9,
    )
    check(
        not resp["result"].get("isError"),
        f"strength remove_background failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(
        data.get("succeeded") == 1,
        f"strength remove_background: succeeded != 1: {data}",
    )
    validate_cutout(strength_out, original_size, "strength output")
    with Image.open(strength_out) as strength_image:
        strength_rgba = np.asarray(strength_image)
    fully_transparent = strength_rgba[:, :, 3] == 0
    check(
        not fully_transparent.any() or not strength_rgba[fully_transparent][:, :3].any(),
        f"strength output: alpha == 0 pixels retain RGB: {strength_out}",
    )

    # 9. batch run without an explicit output: cutouts land next to the inputs
    batch_inputs = run_dir / "batch_inputs"
    batch_inputs.mkdir()
    sources = (
        list(args.images[:2]) if len(args.images) >= 2 else [args.images[0], args.images[0]]
    )
    batch_paths = []
    for index, source in enumerate(sources, start=1):
        source_abs = source.resolve()
        if not source_abs.is_file():
            raise AssertionError(f"batch input not found: {source_abs}")
        destination = batch_inputs / f"batch_{index:02d}{source_abs.suffix or '.png'}"
        shutil.copy2(source_abs, destination)
        batch_paths.append(destination)
    resp = rpc(
        "tools/call",
        {
            "name": "remove_background",
            "arguments": {"inputs": [str(path.resolve()) for path in batch_paths], "reuse_mask": True},
        },
        req_id=10,
    )
    check(
        not resp["result"].get("isError"),
        f"batch remove_background failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(
        data.get("succeeded") == len(batch_paths),
        f"batch remove_background: succeeded={data.get('succeeded')} "
        f"expected={len(batch_paths)}: {data}",
    )
    for batch_path in batch_paths:
        with Image.open(batch_path) as batch_source_image:
            batch_source_size = batch_source_image.size
        validate_cutout(
            batch_path.with_name(batch_path.stem + "_cutout.png"),
            batch_source_size,
            f"batch output for {batch_path.name}",
        )
    # The first batch image is a copy of the strength-adjusted input. Its saved
    # mask must also produce the original cutout when rendered at strength zero.
    if args.backend == "cpu":
        reused_out = batch_inputs / "batch_01_cutout.png"
        check(reused_out.read_bytes() == single_out.read_bytes(), "Reusing the mask changed the PNG")

    # 10. engine must now be loaded with an active device
    resp = rpc("tools/call", {"name": "get_engine_status", "arguments": {}}, req_id=11)
    check(
        not resp["result"].get("isError"),
        f"final get_engine_status failed: {json.dumps(resp)[:400]}",
    )
    data = extract_structured(resp)
    check(
        data.get("engine_loaded") is True,
        f"get_engine_status: engine_loaded should be true after inference: {data}",
    )
    active_device = data.get("active_device")
    check(
        isinstance(active_device, str) and active_device.strip() != "",
        f"get_engine_status: active_device is empty: {data}",
    )

    return run_dir


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="test_mcp.py",
        description="End-to-end JSON-RPC stdio verifier for the alphacut MCP server.",
    )
    parser.add_argument(
        "--exe",
        type=Path,
        required=True,
        help="path to the alphacut binary",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="optional --model value forwarded before the mcp subcommand",
    )
    parser.add_argument(
        "--ort",
        type=Path,
        default=None,
        help="optional --ort value forwarded before the mcp subcommand",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="inference backend forwarded to the binary (default: auto)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory receiving this run's cutout outputs",
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="one or more input images to process",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.monotonic()

    first_abs = args.images[0].resolve()
    if not first_abs.is_file():
        raise SystemExit(f"input image not found: {first_abs}")

    command = launch(args)
    summary = {
        "ok": False,
        "exe": str(args.exe),
        "backend": args.backend,
        "model": str(args.model) if args.model is not None else None,
        "ort": str(args.ort) if args.ort is not None else None,
        "images": [str(image) for image in args.images],
        "output_dir": str(args.output_dir),
        "command": command,
    }
    try:
        run_dir = run_tests(args, first_abs)
        returncode = shutdown()
    except (AssertionError, RuntimeError, TimeoutError, EOFError) as exc:
        _kill()
        summary["error"] = str(exc)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1
    except BaseException:
        _kill()
        raise

    summary["ok"] = True
    summary["returncode"] = returncode
    summary["run_dir"] = str(run_dir)
    summary["elapsed_s"] = round(time.monotonic() - started, 3)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
