import os
from collections import OrderedDict
from glob import glob

import numpy as np
import scipy.fftpack
import scipy.signal
import soundfile as sf
import torch
from PIL import Image

from .common import Dataset


class ASVSpoofDataset(Dataset):
    """ASVspoof dataset adapter.

    The dataset is exposed through the existing image pipeline by converting
    each waveform into a log-spectrogram RGB image on access.

    If the protocol file does not contain spoof/bonafide labels, each sample
    receives a unique label so the dataset can still be iterated for inference.
    """

    LABEL_MAP = {
        "bonafide": 0,
        "spoof": 1
    }

    @staticmethod
    def get_default_config(sample_rate=16000, n_fft=512, hop_length=160, win_length=400,
                           representation="spectrogram", target_num_samples=64000,
                           crop_strategy="energy_center"):
        return OrderedDict([
            ("sample_rate", sample_rate),
            ("n_fft", n_fft),
            ("hop_length", hop_length),
            ("win_length", win_length),
            ("representation", representation),
            ("target_num_samples", target_num_samples),
            ("crop_strategy", crop_strategy)
        ])

    def __init__(self, root, *, protocol=None, config=None):
        super().__init__()
        self._root = root
        self._config = self.get_default_config()
        if config is not None:
            self._config.update(config)
        self._flac_root = os.path.join(root, "flac")
        self._spectrogram_root = os.path.join(root, "spectrogram")
        if os.path.isdir(self._flac_root):
            self._data_root = self._flac_root
            self._data_extension = ".flac"
        elif os.path.isdir(self._spectrogram_root):
            self._data_root = self._spectrogram_root
            self._data_extension = ".png"
        else:
            raise FileNotFoundError("Can't find flac or spectrogram directory in {}.".format(root))

        self._protocol = protocol or self._find_protocol(root)
        self._items = self._read_protocol(self._protocol)
        self._labels = np.asarray([label for _, label in self._items], dtype=np.int64)

    @property
    def classification(self):
        return True

    @property
    def openset(self):
        # ASVspoof bonafide-vs-spoof is a closed-set classification task.
        # Returning False makes the runner report classifier accuracy metrics
        # instead of nearest-neighbour retrieval metrics during evaluation.
        return False

    @property
    def labels(self):
        return self._labels

    @property
    def sample_format(self):
        if self._config["representation"] == "waveform":
            return "waveform"
        return "image"

    def __getitem__(self, index):
        path, label = self._items[index]
        if path.lower().endswith((".png", ".jpg", ".jpeg")):
            return Image.open(path).convert("RGB"), int(label)
        waveform, sample_rate = sf.read(path, dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = self._prepare_waveform(waveform, sample_rate)
        if self._config["representation"] == "waveform":
            return torch.from_numpy(waveform.astype(np.float32)), int(label)
        image = self.waveform_to_image(waveform, self._config["sample_rate"])
        return image, int(label)

    def waveform_to_image(self, waveform, sample_rate):
        if self._config["representation"] == "forensic":
            return self._waveform_to_forensic_image(waveform, sample_rate)
        return self._waveform_to_spectrogram_image(waveform, sample_rate)

    def _find_protocol(self, root):
        candidates = sorted(glob(os.path.join(root, "*.txt")))
        protocol_candidates = [path for path in candidates if "ASVspoof" in os.path.basename(path)]
        if not protocol_candidates:
            raise FileNotFoundError("Can't find ASVspoof protocol file in {}.".format(root))
        return protocol_candidates[0]

    def _read_protocol(self, protocol):
        entries = []
        with open(protocol) as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                tokens = line.split()
                utterance_id = self._find_utterance_id(tokens)
                label = self._find_label(tokens)
                entries.append((os.path.join(self._data_root, utterance_id + self._data_extension), label))

        if not entries:
            raise RuntimeError("Protocol {} is empty.".format(protocol))

        if any(label is None for _, label in entries):
            entries = [(path, i) for i, (path, _) in enumerate(entries)]
        return entries

    def _find_utterance_id(self, tokens):
        for token in tokens:
            if os.path.isfile(os.path.join(self._data_root, token + self._data_extension)):
                return token
        raise FileNotFoundError("Can't match protocol line to a data file: {}.".format(" ".join(tokens)))

    def _find_label(self, tokens):
        for token in tokens:
            token = token.lower()
            if token in self.LABEL_MAP:
                return self.LABEL_MAP[token]
        return None

    def _prepare_waveform(self, waveform, sample_rate):
        if sample_rate != self._config["sample_rate"]:
            waveform = scipy.signal.resample_poly(waveform, self._config["sample_rate"], sample_rate).astype(np.float32)
        target_num_samples = self._config["target_num_samples"]
        if target_num_samples is not None:
            if len(waveform) > target_num_samples:
                start = self._select_crop_start(waveform, target_num_samples)
                waveform = waveform[start:start + target_num_samples]
            elif len(waveform) < target_num_samples:
                waveform = np.pad(waveform, (0, target_num_samples - len(waveform)))
        return waveform

    def _select_crop_start(self, waveform, target_num_samples):
        if self._config.get("crop_strategy", "energy_center") != "energy_center":
            return 0
        if len(waveform) <= target_num_samples:
            return 0

        energy = np.square(waveform.astype(np.float32))
        window = np.ones(target_num_samples, dtype=np.float32)
        summed_energy = np.convolve(energy, window, mode="valid")
        if len(summed_energy) == 0:
            return 0
        return int(np.argmax(summed_energy))

    def _spectrogram_array(self, waveform, sample_rate):
        win_length = min(self._config["win_length"], len(waveform))
        if win_length <= 0:
            raise ValueError("Empty waveform encountered.")
        noverlap = min(max(win_length - self._config["hop_length"], 0), max(win_length - 1, 0))
        _, _, spectrogram = scipy.signal.spectrogram(
            waveform,
            fs=sample_rate,
            window="hann",
            nperseg=win_length,
            noverlap=noverlap,
            nfft=max(self._config["n_fft"], win_length),
            mode="magnitude"
        )
        return spectrogram.astype(np.float32)

    @staticmethod
    def _normalize_image_channel(values):
        values = values.astype(np.float32)
        values -= values.min()
        max_value = values.max()
        if max_value > 0:
            values /= max_value
        return (values * 255).astype(np.uint8)

    def _waveform_to_spectrogram_image(self, waveform, sample_rate):
        spectrogram = np.log1p(self._spectrogram_array(waveform, sample_rate))
        image = self._normalize_image_channel(spectrogram)
        return Image.fromarray(image).convert("RGB")

    def _waveform_to_forensic_image(self, waveform, sample_rate):
        """Build a 3-channel forensic image from complementary audio cues.

        Channels:
        1. Log magnitude spectrogram.
        2. Cepstral-style coefficients from the log spectrum.
        3. Spectral edge map, highlighting abrupt artifacts.
        """
        spectrogram = np.log1p(self._spectrogram_array(waveform, sample_rate))
        cepstral = scipy.fftpack.dct(spectrogram, type=2, axis=0, norm="ortho")
        cepstral = cepstral[:min(64, cepstral.shape[0])]
        cepstral = scipy.signal.resample(cepstral, spectrogram.shape[0], axis=0)
        grad_freq = np.gradient(spectrogram, axis=0)
        grad_time = np.gradient(spectrogram, axis=1)
        edges = np.sqrt(grad_freq ** 2 + grad_time ** 2)
        image = np.stack([
            self._normalize_image_channel(spectrogram),
            self._normalize_image_channel(np.abs(cepstral)),
            self._normalize_image_channel(edges)
        ], axis=-1)
        return Image.fromarray(image, mode="RGB")
