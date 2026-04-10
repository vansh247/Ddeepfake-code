import contextlib
import importlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
import torchaudio


UPSTREAM_DIR = Path(__file__).resolve().parents[1] / "third_party" / "hifi_gan_upstream"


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
        env = importlib.import_module("env")
        models = importlib.import_module("models")
    return env, models


def _default_config_path():
    return UPSTREAM_DIR / "config_v1.json"


def _load_json_config(config_path=None):
    config_path = Path(config_path) if config_path is not None else _default_config_path()
    with open(config_path) as fp:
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


class HiFiGANVocoder:
    def __init__(self, generator, config, *, config_path, checkpoint_path=None, device=None):
        self.generator = generator
        self.config = config
        self.config_path = Path(config_path)
        self.checkpoint_path = None if checkpoint_path is None else Path(checkpoint_path)
        self.device = _coerce_device(device)
        self.generator.to(self.device)
        self.generator.eval()

    @classmethod
    def from_files(cls, checkpoint_path=None, *, config_path=None, device=None, remove_weight_norm=True):
        env, models = _load_upstream_modules()
        config_dict, resolved_config_path = _load_json_config(config_path)
        config = env.AttrDict(config_dict)
        generator = models.Generator(config)

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(checkpoint, dict) and "generator" in checkpoint:
                state_dict = checkpoint["generator"]
            else:
                state_dict = checkpoint
            generator.load_state_dict(state_dict)

        if remove_weight_norm:
            generator.remove_weight_norm()
        return cls(generator, config, config_path=resolved_config_path, checkpoint_path=checkpoint_path, device=device)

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
        waveform = waveform.float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.ndim == 2 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sample_rate, self.sample_rate)

        mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=int(self.config.n_fft),
            win_length=int(self.config.win_size),
            hop_length=int(self.config.hop_size),
            f_min=float(self.config.fmin),
            f_max=float(self.config.fmax),
            n_mels=int(self.config.num_mels),
            power=1.0,
            center=False,
        ).to(self.device)
        waveform = waveform.to(self.device)
        mel = mel_transform(waveform)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel

    def infer_from_mel(self, mel):
        mel = mel.to(self.device)
        with torch.no_grad():
            audio = self.generator(mel)
        return audio

    def infer_from_waveform(self, waveform, sample_rate):
        mel = self.waveform_to_mel(waveform, sample_rate)
        return self.infer_from_mel(mel)

    def infer_from_wav_path(self, wav_path):
        waveform, sample_rate = torchaudio.load(wav_path)
        return self.infer_from_waveform(waveform, sample_rate)

    def save_audio(self, audio, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audio = audio.detach().cpu().squeeze(0).squeeze(0).numpy()
        sf.write(str(output_path), audio, self.sample_rate)


def benchmark_vocoder(checkpoint_path=None, *, config_path=None, devices=None, batch_size=1, mel_frames=64, warmup=5, steps=30):
    config_dict, resolved_config_path = _load_json_config(config_path)
    if devices is None:
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")

    report = {
        "checkpoint_path": None if checkpoint_path is None else str(Path(checkpoint_path).resolve()),
        "config_path": str(Path(resolved_config_path).resolve()),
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

        vocoder = HiFiGANVocoder.from_files(checkpoint_path, config_path=resolved_config_path, device=device)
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
