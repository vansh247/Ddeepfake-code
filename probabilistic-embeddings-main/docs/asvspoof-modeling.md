# ASVspoof Modeling

This project supports a stronger ASVspoof deep-modeling workflow built around spectrogram-based deep neural networks and robustness evaluation.

## Modeling techniques

Baseline model:

- `resnet18_attention`: ResNet18 backbone with spatial self-attention over spectrogram features.

Additional backbones:

- `resnet34_attention`: deeper residual CNN with spatial attention
- `resnet50_attention`: deeper bottleneck residual CNN with spatial attention
- `efficientnet_v2_s`: efficient compound-scaled CNN backbone

The project also includes a forensic feature representation adapted into the existing ASVspoof dataset:

- channel 1: log magnitude spectrogram
- channel 2: cepstral-style coefficients
- channel 3: spectral edge or artifact map

Forensic configs:

- `configs/asvspoof-forensic-resnet18-attention.yaml`
- `configs/asvspoof-forensic-resnet34-attention.yaml`

All ASVspoof configs use:

- spectrogram-style image inputs
- 16 kHz audio normalization
- fixed 64000-sample input length
- 128-dimensional deterministic embedding
- linear bonafide/spoof classifier

## Evaluation techniques

Standard evaluation includes:

- `recall@1`
- `mapr`
- `mapr-ms`
- pair `auc`
- pair `eer`
- pair `max_accuracy`

Robustness evaluation adds:

- clean F1
- attacked F1
- F1 drop
- accuracy
- precision
- recall
- ROC-AUC
- PR-AUC
- balanced accuracy
- Matthews correlation coefficient
- Brier score
- log loss
- expected calibration error
- accuracy Wilson 95% confidence interval
- F1 bootstrap 95% confidence interval
- best-F1 threshold
- confusion matrix

Supported transforms:

- noise
- pitch shift
- speed change
- MP3-like compression
- reverb
- low-pass filter
- VoIP-like codec degradation

## Robustness command

Run this on a raw ASVspoof root that contains `flac/` and the protocol `.txt` file:

```powershell
.\run.ps1 robustness-asvspoof --config "configs\asvspoof-train.yaml" --checkpoint "runs\checkpoints\best.pth" --robustness-output "runs\asvspoof-robustness.yaml" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

The command prints attack-by-attack metrics and writes the full YAML report to disk.
