import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch

from ..io import write_yaml


UPSTREAM_DIR = Path(__file__).resolve().parents[1] / "third_party" / "matcha_tts_upstream"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _available_cuda():
    return torch.cuda.is_available()


def resolve_matcha_python(explicit_python=None):
    candidates = []
    if explicit_python:
        candidates.append(Path(explicit_python))
    env_python = os.environ.get("MATCHA_PYTHON")
    if env_python:
        candidates.append(Path(env_python))
    candidates.extend([
        PROJECT_ROOT / ".venv_matcha" / "Scripts" / "python.exe",
        UPSTREAM_DIR / ".venv" / "Scripts" / "python.exe",
    ])

    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Matcha-TTS Python environment not found. Set MATCHA_PYTHON or create "
        "{}".format(PROJECT_ROOT / ".venv_matcha" / "Scripts" / "python.exe")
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


def _resolve_espeak_library():
    candidates = [
        Path(os.environ["PHONEMIZER_ESPEAK_LIBRARY"]) if "PHONEMIZER_ESPEAK_LIBRARY" in os.environ else None,
        Path(r"C:\Program Files\eSpeak NG\libespeak-ng.dll"),
        Path(r"C:\Program Files (x86)\eSpeak NG\libespeak-ng.dll"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return candidate
    return None


def _build_matcha_command(args, *, output_folder, device):
    command = [
        str(resolve_matcha_python(args.matcha_python)),
        "-m",
        "matcha.cli",
        "--output_folder",
        str(output_folder),
        "--steps",
        str(args.matcha_steps),
        "--temperature",
        str(args.matcha_temperature),
    ]

    if args.matcha_model:
        command.extend(["--model", args.matcha_model])
    if args.matcha_checkpoint:
        command.extend(["--checkpoint_path", args.matcha_checkpoint])
    if args.matcha_vocoder:
        command.extend(["--vocoder", args.matcha_vocoder])
    if args.matcha_text:
        command.extend(["--text", args.matcha_text])
    if args.matcha_file:
        command.extend(["--file", args.matcha_file])
    if args.matcha_speaking_rate is not None:
        command.extend(["--speaking_rate", str(args.matcha_speaking_rate)])
    if args.matcha_speaker is not None:
        command.extend(["--spk", str(args.matcha_speaker)])
    if args.matcha_denoiser_strength is not None:
        command.extend(["--denoiser_strength", str(args.matcha_denoiser_strength)])
    if args.matcha_batched:
        command.append("--batched")
        command.extend(["--batch_size", str(args.matcha_batch_size)])
    if device == "cpu":
        command.append("--cpu")
    return command


def _parse_matcha_output(stdout):
    stdout = stdout or ""
    patterns = {
        "average_matcha_rtf": r"Average Matcha-TTS RTF:\s*([0-9.]+)",
        "average_matcha_vocoder_rtf": r"Average Matcha-TTS \+ VOCODER RTF:\s*([0-9.]+)",
    }
    metrics = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, stdout)
        metrics[key] = float(match.group(1)) if match else None
    saved_wavs = re.findall(r"(?:Waveform saved:|\[\+\] Waveform saved:)\s*(.+\.wav)", stdout)
    metrics["saved_wavs"] = saved_wavs
    return metrics


def run_matcha_once(args, *, device, output_folder=None):
    actual_output_folder = (Path(output_folder) if output_folder is not None else Path(args.matcha_output_folder)).resolve()
    actual_output_folder.mkdir(parents=True, exist_ok=True)
    command = _build_matcha_command(args, output_folder=actual_output_folder, device=device)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(UPSTREAM_DIR) if not env.get("PYTHONPATH") else str(UPSTREAM_DIR) + os.pathsep + env["PYTHONPATH"]
    env["PYTHONIOENCODING"] = "utf-8"
    espeak_library = _resolve_espeak_library()
    if espeak_library is not None:
        env["PHONEMIZER_ESPEAK_LIBRARY"] = str(espeak_library)
        env["PATH"] = str(espeak_library.parent) + os.pathsep + env.get("PATH", "")

    started_at = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()
    process = subprocess.run(
        command,
        cwd=str(UPSTREAM_DIR),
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
        "output_folder": str(actual_output_folder.resolve()),
    }
    result.update(_parse_matcha_output(process.stdout))
    return result


def run_matcha_with_speed_record(args):
    requested_device = "cuda" if args.device == "auto" and _available_cuda() else args.device
    if requested_device == "auto":
        requested_device = "cpu"

    main_result = run_matcha_once(args, device=requested_device)
    if main_result["returncode"] != 0:
        raise RuntimeError(main_result["stderr"] or main_result["stdout"] or "Matcha-TTS run failed.")

    records = []
    seen = set()
    record_devices = _normalize_devices(args.matcha_record_devices)
    for device in record_devices:
        if device == requested_device:
            records.append(main_result)
            seen.add(device)
            continue
        with tempfile.TemporaryDirectory(prefix="matcha-bench-") as tmpdir:
            result = run_matcha_once(args, device=device, output_folder=tmpdir)
            records.append(result)
            seen.add(device)
    if requested_device not in seen:
        records.insert(0, main_result)

    report = {
        "task": "matcha-infer",
        "requested_device": requested_device,
        "text": args.matcha_text,
        "file": args.matcha_file,
        "model": args.matcha_model,
        "checkpoint": args.matcha_checkpoint,
        "vocoder": args.matcha_vocoder,
        "records": records,
    }

    report_path = Path(args.matcha_speed_log) if args.matcha_speed_log else (
        Path(args.matcha_output_folder) / ("matcha-run-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".yaml")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, report_path)
    report["report_path"] = str(report_path.resolve())
    return main_result, report


def benchmark_matcha(args):
    report = {
        "task": "matcha-benchmark",
        "records": [],
        "model": args.matcha_model,
        "checkpoint": args.matcha_checkpoint,
        "vocoder": args.matcha_vocoder,
        "text": args.matcha_text,
        "file": args.matcha_file,
    }
    for device in _normalize_devices(args.matcha_record_devices):
        with tempfile.TemporaryDirectory(prefix="matcha-bench-") as tmpdir:
            result = run_matcha_once(args, device=device, output_folder=tmpdir)
            report["records"].append(result)

    report_path = Path(args.matcha_speed_log) if args.matcha_speed_log else (
        Path(args.matcha_output_folder) / ("matcha-benchmark-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".yaml")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, report_path)
    report["report_path"] = str(report_path.resolve())
    return report
