# ASVspoof Workflow

## Pipeline

The recommended detection path is:

```text
Audio input
  -> preprocessing
  -> feature extraction
  -> model training
  -> evaluation
  -> robustness analysis
```

This keeps synthesis, benchmarking, and detection work separate. The ASVspoof commands below use the shared `asvspoof_workflow` section inside each config so preprocessing and evaluation stay consistent.

## Project root

```powershell
cd E:\RESEARCH\probabilistic-embeddings-main\probabilistic-embeddings-main
```

## Use GPU 0

```powershell
$env:CUDA_VISIBLE_DEVICES="0"
```

## Centralized workflow config

Each ASVspoof config now includes:

```yaml
asvspoof_workflow:
  preprocessing:
    sample_rate: 16000
    n_fft: 512
    hop_length: 160
    win_length: 400
    target_num_samples: 64000
    representation: spectrogram
  evaluation:
    decision_threshold: 0.5
```

`preprocess-asvspoof` and `robustness-asvspoof` read those values automatically when you pass `--config`.

## 100-sample workflow

Create a 100-sample subset:

```powershell
.\scripts\data\make-asvspoof-subset.ps1 -SourceRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train" -ProtocolPath "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt" -DestinationRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100" -Count 100 -Seed 42
```

Preprocess the subset with the shared config:

```powershell
.\run.ps1 preprocess-asvspoof --config "configs\asvspoof-train.yaml" --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

Train on the preprocessed subset:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\asvspoof-subset100-25epochs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed"
```

Optional raw-audio baseline:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\asvspoof-subset100-raw-25epochs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

## 1000-sample workflow

Create a 1000-sample subset:

```powershell
.\scripts\data\make-asvspoof-subset.ps1 -SourceRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train" -ProtocolPath "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt" -DestinationRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000" -Count 1000 -Seed 42
```

Preprocess the subset:

```powershell
.\run.ps1 preprocess-asvspoof --config "configs\asvspoof-train.yaml" --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

Train on the preprocessed subset:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\asvspoof-subset1000-25epochs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed"
```

## Feature extraction variants

Forensic preprocessing for the 1000-sample subset:

```powershell
.\run.ps1 preprocess-asvspoof --config "configs\asvspoof-forensic-resnet34-attention.yaml" --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_forensic_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

If you need a one-off override, CLI flags still win over config values:

```powershell
.\run.ps1 preprocess-asvspoof --config "configs\asvspoof-train.yaml" --preprocess-representation forensic --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_forensic_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

Overwrite an existing preprocessing run:

```powershell
.\run.ps1 preprocess-asvspoof --config "configs\asvspoof-train.yaml" --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed" --preprocess-overwrite "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

`--preprocess-overwrite` is a boolean switch. The final positional argument is still the source dataset root.

## Evaluation

Set a checkpoint path:

```powershell
$checkpoint="runs\asvspoof-subset1000-25epochs\checkpoints\best.pth"
```

Evaluate on the preprocessed subset:

```powershell
.\run.ps1 test --config "configs\asvspoof-train.yaml" --checkpoint $checkpoint "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed"
```

## Robustness analysis

Run robustness evaluation with the config-defined decision threshold:

```powershell
.\run.ps1 robustness-asvspoof --config "configs\asvspoof-train.yaml" --checkpoint $checkpoint --robustness-output "runs\asvspoof-robustness.yaml" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

Use an explicit threshold override when needed:

```powershell
.\run.ps1 robustness-asvspoof --config "configs\asvspoof-train.yaml" --decision-threshold 0.6 --checkpoint $checkpoint --robustness-output "runs\asvspoof-robustness-threshold-06.yaml" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

The robustness report now records both the preprocessing settings and the decision threshold used for classification.

## Outputs and troubleshooting

Expected output paths:

```text
runs\asvspoof-subset1000-25epochs\checkpoints\best.pth
runs\asvspoof-subset1000-25epochs\checkpoints\last.pth
runs\asvspoof-subset1000-25epochs\metrics.yaml
runs\asvspoof-robustness.yaml
```

Inspect outputs:

```powershell
Get-ChildItem .\runs
Get-ChildItem .\runs -Recurse -Filter *.pth
Get-ChildItem .\runs -Recurse -Filter *.yaml
```

If you see:

```text
FileNotFoundError: Can't find flac or spectrogram directory in E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed
```

the preprocessing step has not produced the dataset root yet. Re-run subset creation, then preprocessing, then training.

## Configs

Baseline attention model:

```text
configs\asvspoof-train.yaml
```

Deeper ResNet34 attention model:

```text
configs\asvspoof-resnet34-attention.yaml
```

Deeper ResNet50 attention model:

```text
configs\asvspoof-resnet50-attention.yaml
```

EfficientNetV2-S model:

```text
configs\asvspoof-efficientnet-v2-s.yaml
```

Forensic ResNet18 attention model:

```text
configs\asvspoof-forensic-resnet18-attention.yaml
```

Forensic ResNet34 attention model:

```text
configs\asvspoof-forensic-resnet34-attention.yaml
```
