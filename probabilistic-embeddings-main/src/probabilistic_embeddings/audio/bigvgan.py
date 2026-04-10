import contextlib
import importlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from ..io import write_yaml


UPSTREAM_DIR = Path(__file__).resolve().parents[1] / "third_party" / "bigvgan_upstream"


@contextlib.contextmanager
def _upstream_imports():
    path = str(UPSTREAM_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    try:
        yield
    finally:
        if path in sys.path:
            sys.path.remove(path)


def _load_upstream_modules():
    with _upstream_imports():
        bigvgan = importlib.import_module("bigvgan")
        env = importlib.import_module("env")
        meldataset = importlib.import_module("meldataset")
    return bigvgan, env, meldataset


def _default_config_path():
    return UPSTREAM_DIR / "configs" / "bigvgan_v2_24khz_100band_256x.json"


def _load_json_config(config_path=None):
    config_path = Path(config_path) if config_path is not None else _default_config_path()
    with open(config_path, encoding="utf-8") as fp:
        return json.load(fp), config_path


def _coerce_device(device):
    if device in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _load_mel_tensor(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        mel = torch.from_numpy(np.load(path))
    else:
        mel = torch.load(path, map_location="cpu")
        if isinstance(mel, dict):
            if "mel" in mel:
                mel = mel["mel"]
            else:
                raise ValueError("Expected a tensor or a dict containing key 'mel' in {}.".format(path))
    if mel.ndim == 2:
        mel = mel.unsqueeze(0)
    if mel.ndim != 3:
        raise ValueError("Expected mel tensor with shape (B, M, T) or (M, T), got {}.".format(tuple(mel.shape)))
    return mel.float()


class BigVGANVocoder:
    def __init__(self, generator, config, *, config_path=None, checkpoint_path=None, model_id=None, device=None):
        self.generator = generator
        self.config = config
        self.config_path = None if config_path is None else Path(config_path)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.model_id = model_id
        self.device = _coerce_device(device)
        self.generator.to(self.device)
        self.generator.eval()

    @classmethod
    def from_files(
        cls,
        checkpoint_path=None,
        *,
        config_path=None,
        model_id=None,
        device=None,
        use_cuda_kernel=False,
        remove_weight_norm=True,
    ):
        bigvgan_module, env, _ = _load_upstream_modules()
        if model_id:
            generator = bigvgan_module.BigVGAN.from_pretrained(
                model_id,
                map_location="cpu",
                use_cuda_kernel=use_cuda_kernel and _coerce_device(device).type == "cuda",
            )
            config = generator.h
            resolved_config_path = None
            resolved_checkpoint_path = None if not Path(str(model_id)).exists() else Path(model_id) / "bigvgan_generator.pt"
        else:
            config_dict, resolved_config_path = _load_json_config(config_path)
            config = env.AttrDict(config_dict)
            generator = bigvgan_module.BigVGAN(
                config,
                use_cuda_kernel=use_cuda_kernel and _coerce_device(device).type == "cuda",
            )

            if checkpoint_path is not None:
                checkpoint = torch.load(checkpoint_path, map_location="cpu")
                state_dict = checkpoint["generator"] if isinstance(checkpoint, dict) and "generator" in checkpoint else checkpoint
                generator.load_state_dict(state_dict)
            resolved_checkpoint_path = checkpoint_path

        if remove_weight_norm:
            generator.remove_weight_norm()
        return cls(
            generator,
            config,
            config_path=resolved_config_path,
            checkpoint_path=resolved_checkpoint_path,
            model_id=model_id,
            device=device,
        )

    @property
    def sample_rate(self):
        return int(self.config.sampling_rate)

    @property
    def hop_size(self):
        return int(self.config.hop_size)

    @property
    def num_mels(self):
        return int(self.config.num_mels)

    def waveform_to_mel(self, waveform, sample_rate):
        _, _, meldataset = _load_upstream_modules()
        waveform = waveform.float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)
        waveform = waveform.to(self.device)
        return meldataset.get_mel_spectrogram(waveform, self.generator.h)

    def infer_from_mel(self, mel):
        mel = mel.to(self.device)
        with torch.no_grad():
            audio = self.generator(mel)
        return audio

    def infer_from_waveform(self, waveform, sample_rate):
        mel = self.waveform_to_mel(waveform, sample_rate)
        return self.infer_from_mel(mel), mel

    def infer_from_wav_path(self, wav_path):
        waveform, sample_rate = torchaudio.load(wav_path)
        return self.infer_from_waveform(waveform, sample_rate)

    def save_audio(self, audio, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio = audio.detach().cpu().squeeze(0).squeeze(0).numpy()
        sf.write(str(output_path), audio, self.sample_rate)


def benchmark_bigvgan(
    checkpoint_path=None,
    *,
    config_path=None,
    model_id=None,
    devices=None,
    batch_size=1,
    mel_frames=64,
    warmup=5,
    steps=30,
    use_cuda_kernel=False,
):
    config_dict, resolved_config_path = _load_json_config(config_path)
    if devices is None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

    report = {
        "checkpoint_path": None if checkpoint_path is None else str(Path(checkpoint_path).resolve()),
        "config_path": str(Path(resolved_config_path).resolve()),
        "model_id": model_id,
        "batch_size": batch_size,
        "mel_frames": mel_frames,
        "warmup": warmup,
        "steps": steps,
        "results": [],
    }

    audio_seconds_per_batch = batch_size * mel_frames * config_dict["hop_size"] / config_dict["sampling_rate"]

    for device_name in devices:
        device = _coerce_device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            continue

        vocoder = BigVGANVocoder.from_files(
            checkpoint_path,
            config_path=resolved_config_path,
            model_id=model_id,
            device=device,
            use_cuda_kernel=use_cuda_kernel,
        )
        mel = torch.randn(batch_size, vocoder.num_mels, mel_frames, device=device)

        for _ in range(max(warmup, 0)):
            _ = vocoder.infer_from_mel(mel)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        timings = []
        for _ in range(max(steps, 1)):
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                _ = vocoder.infer_from_mel(mel)
                end_event.record()
                torch.cuda.synchronize(device)
                timings.append(start_event.elapsed_time(end_event) / 1000.0)
            else:
                start = time.perf_counter()
                _ = vocoder.infer_from_mel(mel)
                timings.append(time.perf_counter() - start)

        mean_seconds = float(np.mean(timings))
        std_seconds = float(np.std(timings))
        record = {
            "device": device.type,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "mean_latency_ms": mean_seconds * 1000.0,
            "std_latency_ms": std_seconds * 1000.0,
            "batches_per_second": 1.0 / mean_seconds if mean_seconds > 0 else None,
            "audio_seconds_per_second": audio_seconds_per_batch / mean_seconds if mean_seconds > 0 else None,
            "real_time_factor": mean_seconds / audio_seconds_per_batch if audio_seconds_per_batch > 0 else None,
        }
        if device.type == "cuda":
            record["max_memory_mb"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
        report["results"].append(record)

    return report


def run_bigvgan_with_speed_record(args):
    if not args.input_wav and not args.input_mel:
        raise RuntimeError("Need --input-wav or --input-mel for bigvgan-infer.")
    if not args.bigvgan_model and args.checkpoint is None:
        raise RuntimeError("Need --checkpoint or --bigvgan-model for bigvgan-infer.")

    vocoder = BigVGANVocoder.from_files(
        args.checkpoint,
        config_path=args.bigvgan_config,
        model_id=args.bigvgan_model,
        device=args.device,
        use_cuda_kernel=args.bigvgan_use_cuda_kernel,
    )

    if args.input_wav:
        audio, mel = vocoder.infer_from_wav_path(args.input_wav)
    else:
        mel = _load_mel_tensor(args.input_mel)
        audio = vocoder.infer_from_mel(mel)

    output_path = Path(args.output_file) if args.output_file else (
        Path(args.input_wav).with_name(Path(args.input_wav).stem + "_bigvgan.wav")
        if args.input_wav else
        Path(args.input_mel).with_name(Path(args.input_mel).stem + "_bigvgan.wav")
    )
    vocoder.save_audio(audio, output_path)

    report = {
        "task": "bigvgan-infer",
        "output_file": str(output_path.resolve()),
        "input_wav": args.input_wav,
        "input_mel": args.input_mel,
        "checkpoint_path": None if args.checkpoint is None else str(Path(args.checkpoint).resolve()),
        "config_path": None if args.bigvgan_config is None else str(Path(args.bigvgan_config).resolve()),
        "model_id": args.bigvgan_model,
        "requested_device": args.device,
        "use_cuda_kernel": bool(args.bigvgan_use_cuda_kernel),
    }
    benchmark = benchmark_bigvgan(
        args.checkpoint,
        config_path=args.bigvgan_config,
        model_id=args.bigvgan_model,
        devices=args.bigvgan_record_devices,
        batch_size=1,
        mel_frames=int(mel.shape[-1]),
        warmup=args.warmup,
        steps=args.steps,
        use_cuda_kernel=args.bigvgan_use_cuda_kernel,
    )
    report["results"] = benchmark["results"]

    report_path = Path(args.bigvgan_speed_log) if args.bigvgan_speed_log else (
        output_path.parent / ("bigvgan-run-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".yaml")
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml(report, report_path)
    return output_path, report_path, report
