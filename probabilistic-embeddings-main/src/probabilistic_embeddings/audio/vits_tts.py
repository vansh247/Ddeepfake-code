import json
import os
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch

from ..io import write_yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNNER = PROJECT_ROOT / "scripts" / "tts" / "run-coqui-vits.py"


def _available_cuda():
    return torch.cuda.is_available()


def resolve_vits_python(explicit_python=None):
    candidates = []
    if explicit_python:
        candidates.append(Path(explicit_python))
    env_python = os.environ.get("VITS_PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    candidates.append(PROJECT_ROOT / ".venv_vits" / "Scripts" / "python.exe")

    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate

    raise FileNotFoundError(
        "VITS Python environment not found. Set VITS_PYTHON or run "
        "scripts\\setup-vits-env.ps1 to create {}".format(
            PROJECT_ROOT / ".venv_vits" / "Scripts" / "python.exe"
        )
    )


def _normalize_devices(devices):
    if not devices:
        devices = ["cpu", "cuda"]
    result = []
    for device in devices:
        if device == "auto":
            result.extend(["cpu", "cuda"])
        else:
            result.append(device)
    deduped = []
    for device in result:
        if device == "cuda" and not _available_cuda():
            continue
        if device not in deduped:
            deduped.append(device)
    return deduped


def _build_vits_command(args, *, output_file, device):
    command = [
        str(resolve_vits_python(args.vits_python)),
        str(RUNNER),
        "--model",
        args.vits_model,
        "--output-file",
        str(output_file),
        "--device",
        device,
    ]
    if args.vits_text:
        command.extend(["--text", args.vits_text])
    if args.vits_file:
        command.extend(["--file", args.vits_file])
    if args.vits_speaker:
        command.extend(["--speaker", args.vits_speaker])
    if args.vits_language:
        command.extend(["--language", args.vits_language])
    return command


def _parse_json_line(stdout):
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {}


def run_vits_once(args, *, device, output_file=None):
    actual_output = Path(output_file) if output_file else Path(args.vits_output_file)
    actual_output = actual_output.resolve()
    actual_output.parent.mkdir(parents=True, exist_ok=True)
    command = _build_vits_command(args, output_file=actual_output, device=device)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = time.perf_counter() - start

    result = {
        "device": device,
        "command": command,
        "started_at": started_at,
        "elapsed_seconds": elapsed,
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
        "output_file": str(actual_output),
    }
    result.update(_parse_json_line(process.stdout))
    return result


def run_vits_with_speed_record(args):
    requested_device = "cuda" if args.device == "auto" and _available_cuda() else args.device
    if requested_device == "auto":
        requested_device = "cpu"

    main_result = run_vits_once(args, device=requested_device)
    if main_result["returncode"] != 0:
        raise RuntimeError(main_result["stderr"] or main_result["stdout"] or "VITS run failed.")

    records = []
    seen = set()
    for device in _normalize_devices(args.vits_record_devices):
        if device == requested_device:
            records.append(main_result)
            seen.add(device)
            continue
        with tempfile.TemporaryDirectory(prefix="vits-bench-") as tmpdir:
            result = run_vits_once(args, device=device, output_file=Path(tmpdir) / "vits.wav")
            records.append(result)
            seen.add(device)
    if requested_device not in seen:
        records.insert(0, main_result)

    report = {
        "task": "vits-infer",
        "requested_device": requested_device,
        "text": args.vits_text,
        "file": args.vits_file,
        "model": args.vits_model,
        "records": records,
    }
    report_path = Path(args.vits_speed_log) if args.vits_speed_log else (
        Path(args.vits_output_file).parent / ("vits-run-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".yaml")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, report_path)
    report["report_path"] = str(report_path.resolve())
    return main_result, report


def benchmark_vits(args):
    report = {
        "task": "vits-benchmark",
        "records": [],
        "model": args.vits_model,
        "text": args.vits_text,
        "file": args.vits_file,
    }
    for device in _normalize_devices(args.vits_record_devices):
        with tempfile.TemporaryDirectory(prefix="vits-bench-") as tmpdir:
            result = run_vits_once(args, device=device, output_file=Path(tmpdir) / "vits.wav")
            report["records"].append(result)

    report_path = Path(args.vits_speed_log) if args.vits_speed_log else (
        Path(args.vits_output_file).parent / ("vits-benchmark-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".yaml")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, report_path)
    report["report_path"] = str(report_path.resolve())
    return report
