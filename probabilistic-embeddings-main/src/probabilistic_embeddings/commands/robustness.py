import math
import os
from collections import OrderedDict

import numpy as np
import scipy.signal
import soundfile as sf
import torch
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss
from sklearn.metrics import confusion_matrix, f1_score, log_loss, matthews_corrcoef
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, roc_auc_score
from torchvision import transforms

from ..dataset import ASVSpoofDataset, ImageTestTransform, ImageTransform
from ..io import read_yaml, write_yaml
from ..model import Model
from .asvspoof_workflow import resolve_decision_threshold, resolve_preprocessing_config


def _safe_float(value):
    if value is None:
        return None
    return float(value)


def _safe_metric(fn, default=None):
    try:
        return _safe_float(fn())
    except ValueError:
        return default


def _safe_array_stat(values, reducer, default=None):
    values = np.asarray(values)
    if values.size == 0:
        return default
    return _safe_float(reducer(values))


def _accuracy_wilson_ci(y_true, y_pred, z=1.96):
    n = len(y_true)
    if n == 0:
        return [0.0, 0.0]
    p = float(np.mean(y_true == y_pred))
    denom = 1 + (z ** 2 / n)
    center = (p + (z ** 2 / (2 * n))) / denom
    margin = (z / denom) * math.sqrt((p * (1 - p) / n) + (z ** 2 / (4 * n ** 2)))
    return [_safe_float(max(0.0, center - margin)), _safe_float(min(1.0, center + margin))]


def _bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=1000, seed=42):
    if len(y_true) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        scores.append(metric_fn(y_true[indices], y_pred[indices]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return [_safe_float(low), _safe_float(high)]


def _expected_calibration_error(y_true, y_prob, n_bins=10):
    y_conf = np.maximum(y_prob, 1 - y_prob)
    y_hat = (y_prob >= 0.5).astype(int)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        left, right = bins[i], bins[i + 1]
        mask = (y_conf > left) & (y_conf <= right)
        if not np.any(mask):
            continue
        acc_bin = np.mean(y_hat[mask] == y_true[mask])
        conf_bin = np.mean(y_conf[mask])
        ece += np.abs(acc_bin - conf_bin) * np.mean(mask)
    return _safe_float(ece)


def _optimal_f1_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_values = (2 * precision * recall) / (precision + recall + 1e-8)
    if len(thresholds) == 0:
        return 0.5, _safe_float(np.nanmax(f1_values))
    best_idx = int(np.nanargmax(f1_values[:-1]))
    return _safe_float(thresholds[best_idx]), _safe_float(f1_values[:-1][best_idx])


def _pad_or_crop(waveform, length):
    if len(waveform) > length:
        return waveform[:length]
    if len(waveform) < length:
        return np.pad(waveform, (0, length - len(waveform)))
    return waveform


def _normalize(waveform):
    peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
    if peak > 1.0:
        waveform = waveform / peak
    return np.clip(waveform, -1.0, 1.0).astype(np.float32)


def _resample_to_length(waveform, length):
    if len(waveform) == length:
        return waveform
    resampled = scipy.signal.resample(waveform, length)
    return resampled.astype(np.float32)


def _butter_filter(waveform, sample_rate, cutoff, btype, order=6):
    nyquist = sample_rate / 2.0
    if isinstance(cutoff, (tuple, list)):
        normalized = [min(max(c / nyquist, 1e-5), 0.999) for c in cutoff]
    else:
        normalized = min(max(cutoff / nyquist, 1e-5), 0.999)
    b, a = scipy.signal.butter(order, normalized, btype=btype)
    return scipy.signal.lfilter(b, a, waveform).astype(np.float32)


def _attack_noise(waveform, sample_rate):
    rng = np.random.default_rng(42)
    signal_power = np.mean(waveform ** 2) + 1e-12
    noise_power = signal_power / (10 ** (15 / 10))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=len(waveform))
    return _normalize(waveform + noise)


def _attack_pitch_shift(waveform, sample_rate):
    # Resampling by a semitone ratio changes pitch; resize back so the model sees the same duration.
    ratio = 2 ** (2 / 12)
    shifted = scipy.signal.resample(waveform, max(1, int(len(waveform) / ratio)))
    return _normalize(_resample_to_length(shifted, len(waveform)))


def _attack_speed_change(waveform, sample_rate):
    sped = scipy.signal.resample(waveform, max(1, int(len(waveform) / 1.10)))
    return _normalize(_pad_or_crop(sped.astype(np.float32), len(waveform)))


def _attack_mp3_compression(waveform, sample_rate):
    # Codec-free approximation: bandwidth limiting plus 8-bit quantization.
    compressed = _butter_filter(waveform, sample_rate, 7200, "lowpass", order=5)
    compressed = np.round(compressed * 127.0) / 127.0
    return _normalize(compressed)


def _attack_reverb(waveform, sample_rate):
    decay_len = max(1, int(0.25 * sample_rate))
    impulse = np.zeros(decay_len, dtype=np.float32)
    impulse[0] = 1.0
    delays = [0.035, 0.071, 0.113, 0.173]
    gains = [0.45, 0.32, 0.22, 0.14]
    for delay, gain in zip(delays, gains):
        index = int(delay * sample_rate)
        if index < decay_len:
            impulse[index] = gain
    tail = np.exp(-np.linspace(0, 5, decay_len)).astype(np.float32) * 0.03
    impulse += tail
    wet = scipy.signal.fftconvolve(waveform, impulse, mode="full")[:len(waveform)]
    return _normalize(wet)


def _attack_low_pass(waveform, sample_rate):
    return _normalize(_butter_filter(waveform, sample_rate, 4000, "lowpass", order=6))


def _attack_voip_codec(waveform, sample_rate):
    # Approximate narrowband VoIP: 300-3400 Hz telephone band, 8 kHz hop, and mu-law companding.
    band = _butter_filter(waveform, sample_rate, (300, min(3400, sample_rate / 2 - 100)), "bandpass", order=5)
    down = scipy.signal.resample_poly(band, 8000, sample_rate).astype(np.float32)
    up = scipy.signal.resample_poly(down, sample_rate, 8000).astype(np.float32)
    up = _pad_or_crop(up, len(waveform))
    mu = 255.0
    companded = np.sign(up) * np.log1p(mu * np.abs(up)) / np.log1p(mu)
    quantized = np.round((companded + 1.0) * 127.5) / 127.5 - 1.0
    expanded = np.sign(quantized) * ((1.0 + mu) ** np.abs(quantized) - 1.0) / mu
    return _normalize(expanded)


ATTACKS = OrderedDict([
    ("noise", ("Noise", _attack_noise)),
    ("pitch_shift", ("Pitch shift", _attack_pitch_shift)),
    ("speed_change", ("Speed change", _attack_speed_change)),
    ("mp3_compression", ("MP3 compression", _attack_mp3_compression)),
    ("reverb", ("Reverb", _attack_reverb)),
    ("low_pass_filter", ("Low-pass filter", _attack_low_pass)),
    ("voip_codec", ("VoIP codec", _attack_voip_codec)),
])


def _load_model(config, checkpoint, num_classes, priors, device):
    model = Model(num_classes, priors=priors, config=config.get("model_params"))
    checkpoint_data = torch.load(checkpoint, map_location="cpu")
    state = checkpoint_data.get("model_model_state_dict", checkpoint_data)
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def _make_transform(config):
    dataset_config = config.get("dataset_params", {})
    image_transform = ImageTransform(config=dataset_config.get("transform_params"))
    image_test_transform = ImageTestTransform(image_transform.image_size, config=dataset_config.get("transform_test_params"))
    return transforms.Compose([transforms.ToTensor(), image_test_transform, image_transform])


def _predict_dataset(model, dataset, image_transform, attack, device, batch_size):
    y_true = []
    y_pred = []
    y_prob = []
    images = []
    labels = []

    for source_path, label in dataset._items:
        waveform, sample_rate = sf.read(source_path, dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        waveform = dataset._prepare_waveform(waveform, sample_rate)
        sample_rate = dataset._config["sample_rate"]
        if attack is not None:
            waveform = attack(waveform, sample_rate)
        image = dataset.waveform_to_image(waveform, sample_rate)
        images.append(image_transform(image))
        labels.append(int(label))

        if len(images) == batch_size:
            _predict_batch(model, images, labels, y_true, y_pred, y_prob, device)
            images, labels = [], []

    if images:
        _predict_batch(model, images, labels, y_true, y_pred, y_prob, device)

    return np.asarray(y_true), np.asarray(y_pred), np.asarray(y_prob)


def _predict_batch(model, images, labels, y_true, y_pred, y_prob, device):
    batch = torch.stack(images).to(device)
    with torch.no_grad():
        logits = model(batch)["logits"]
        probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
    y_true.extend(labels)
    y_pred.extend(np.argmax(probabilities, axis=1).tolist())
    y_prob.extend(probabilities[:, 1].tolist())


def _classification_metrics(y_true, y_pred, y_prob, decision_threshold=0.5):
    del y_pred
    decision_threshold = float(decision_threshold)
    y_pred = (y_prob >= decision_threshold).astype(int)
    threshold_opt, best_f1_opt = _optimal_f1_threshold(y_true, y_prob)
    y_pred_opt = (y_prob >= threshold_opt).astype(int)
    probabilities = np.stack([1.0 - y_prob, y_prob], axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    bonafide_mask = y_true == 0
    spoof_mask = y_true == 1
    result = OrderedDict([
        ("n_samples", int(len(y_true))),
        ("accuracy", _safe_float(accuracy_score(y_true, y_pred))),
        ("balanced_accuracy", _safe_float(balanced_accuracy_score(y_true, y_pred))),
        ("precision", _safe_float(precision_score(y_true, y_pred, zero_division=0))),
        ("recall", _safe_float(recall_score(y_true, y_pred, zero_division=0))),
        ("f1", _safe_float(f1_score(y_true, y_pred, zero_division=0))),
        ("pr_auc", _safe_metric(lambda: average_precision_score(y_true, y_prob))),
        ("mcc", _safe_float(matthews_corrcoef(y_true, y_pred))),
        ("brier_score", _safe_metric(lambda: brier_score_loss(y_true, y_prob))),
        ("log_loss", _safe_metric(lambda: log_loss(y_true, probabilities, labels=[0, 1]))),
        ("ece", _expected_calibration_error(y_true, y_prob)),
        ("spoof_probability_mean", _safe_array_stat(y_prob, np.mean)),
        ("spoof_probability_std", _safe_array_stat(y_prob, np.std)),
        ("bonafide_probability_mean", _safe_array_stat(y_prob[bonafide_mask], np.mean)),
        ("bonafide_probability_std", _safe_array_stat(y_prob[bonafide_mask], np.std)),
        ("spoof_class_probability_mean", _safe_array_stat(y_prob[spoof_mask], np.mean)),
        ("spoof_class_probability_std", _safe_array_stat(y_prob[spoof_mask], np.std)),
        ("accuracy_ci_95", _accuracy_wilson_ci(y_true, y_pred)),
        ("f1_ci_95_bootstrap", _bootstrap_ci(y_true, y_pred, lambda yt, yp: f1_score(yt, yp, zero_division=0))),
        ("threshold_default", 0.5),
        ("threshold_used", decision_threshold),
        ("threshold_optimal_f1", threshold_opt),
        ("f1_at_optimal_threshold", best_f1_opt),
        ("f1_optimal_threshold_ci_95_bootstrap",
         _bootstrap_ci(y_true, y_pred_opt, lambda yt, yp: f1_score(yt, yp, zero_division=0))),
        ("confusion_matrix", cm.astype(int).tolist()),
    ])
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = _safe_float(roc_auc_score(y_true, y_prob))
    else:
        result["roc_auc"] = None
    return result


def robustness_asvspoof(args):
    if not args.data:
        raise RuntimeError("Need raw ASVspoof dataset root for robustness evaluation.")
    if not args.config:
        raise RuntimeError("Need --config.")
    if not args.checkpoint:
        raise RuntimeError("Need --checkpoint.")

    config = read_yaml(args.config)
    preprocessing_config = resolve_preprocessing_config(args)
    decision_threshold = resolve_decision_threshold(args)
    dataset = ASVSpoofDataset(args.data, config=preprocessing_config)
    device = torch.device("cuda" if args.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    batch_size = max(1, int(args.batch_size))
    image_transform = _make_transform(config)
    model = _load_model(config, args.checkpoint, dataset.num_classes, dataset.priors, device)

    clean_true, clean_pred, clean_prob = _predict_dataset(model, dataset, image_transform, None, device, batch_size)
    clean_metrics = _classification_metrics(clean_true, clean_pred, clean_prob, decision_threshold=decision_threshold)
    clean_f1 = clean_metrics["f1"]

    report = OrderedDict([
        ("dataset", os.path.abspath(args.data)),
        ("checkpoint", os.path.abspath(args.checkpoint)),
        ("num_samples", int(len(dataset))),
        ("device", str(device)),
        ("decision_threshold", _safe_float(decision_threshold)),
        ("preprocessing", OrderedDict(preprocessing_config)),
        ("clean", clean_metrics),
        ("attacks", OrderedDict()),
    ])

    print("Attack / Transform        Clean F1     Attacked F1     Drop")
    print("------------------------  ---------    -----------     ----")
    for attack_key, (display_name, attack_fn) in ATTACKS.items():
        y_true, y_pred, y_prob = _predict_dataset(model, dataset, image_transform, attack_fn, device, batch_size)
        metrics = _classification_metrics(y_true, y_pred, y_prob, decision_threshold=decision_threshold)
        attacked_f1 = metrics["f1"]
        drop = clean_f1 - attacked_f1
        report["attacks"][attack_key] = OrderedDict([
            ("name", display_name),
            ("clean_f1", _safe_float(clean_f1)),
            ("attacked_f1", _safe_float(attacked_f1)),
            ("drop", _safe_float(drop)),
            ("metrics", metrics),
        ])
        print("{:<24}  {:>9.4f}    {:>11.4f}     {:>4.4f}".format(
            display_name, clean_f1, attacked_f1, drop
        ))

    if args.robustness_output:
        write_yaml(report, args.robustness_output)
        print("Saved robustness report to {}".format(os.path.abspath(args.robustness_output)))
    return report
