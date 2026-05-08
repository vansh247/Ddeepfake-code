# ASVspoof Workflow

## Project root

```powershell
cd E:\RESEARCH\probabilistic-embeddings-main\probabilistic-embeddings-main
```

## Use GPU 0

```powershell
$env:CUDA_VISIBLE_DEVICES="0"
```

## 100-sample workflow

Create a 100-sample subset:

```powershell
.\scripts\data\make-asvspoof-subset.ps1 -SourceRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train" -ProtocolPath "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt" -DestinationRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100" -Count 100 -Seed 42
```

Preprocess the 100-sample subset:

```powershell
.\run.ps1 preprocess-asvspoof --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

Preprocess the 100-sample subset with forensic features:

```powershell
.\run.ps1 preprocess-asvspoof --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-representation forensic --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_forensic_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

Train on the preprocessed 100-sample subset for 25 epochs:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\asvspoof-subset100-25epochs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed"
```

Train on the raw 100-sample subset for 25 epochs:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\asvspoof-subset100-raw-25epochs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100"
```

Troubleshooting:

If you get

```text
FileNotFoundError: Can't find flac or spectrogram directory in E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset100_preprocessed
```

then the preprocessed folder was not created yet. Run the subset creation command, then the preprocess command, and retry training.

Expected output paths for the 25-epoch run:

```text
runs\asvspoof-subset100-25epochs\checkpoints\best.pth
runs\asvspoof-subset100-25epochs\checkpoints\last.pth
runs\asvspoof-subset100-25epochs\metrics.yaml
```

## 1000-sample workflow

Create a 1000-sample subset:

```powershell
.\scripts\data\make-asvspoof-subset.ps1 -SourceRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train" -ProtocolPath "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt" -DestinationRoot "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000" -Count 1000 -Seed 42
```

Preprocess the 1000-sample subset:

```powershell
.\run.ps1 preprocess-asvspoof --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

Preprocess the 1000-sample subset with forensic features:

```powershell
.\run.ps1 preprocess-asvspoof --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-representation forensic --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_forensic_preprocessed" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

Preprocess again and overwrite existing files:

```powershell
.\run.ps1 preprocess-asvspoof --protocol "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000\ASVspoof2019.LA.cm.train.trn.txt" --preprocess-output "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed" --preprocess-overwrite "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

Train on the preprocessed 1000-sample subset:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed"
```

Train on the raw 1000-sample subset:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

## Evaluation

Set a checkpoint path:

```powershell
$checkpoint="runs\checkpoints\last.pth"
```

Evaluate on the preprocessed 1000-sample subset:

```powershell
.\run.ps1 test --config "configs\asvspoof-train.yaml" --checkpoint $checkpoint "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed"
```

Evaluate on the raw 1000-sample subset:

```powershell
.\run.ps1 test --config "configs\asvspoof-train.yaml" --checkpoint $checkpoint "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```

## Outputs and process control

Inspect outputs:

```powershell
Get-ChildItem .\runs
Get-ChildItem .\runs -Recurse -Filter *.pth
Get-ChildItem .\runs -Recurse -Filter *.yaml
```

Stop training with `Ctrl + C`.

Find Python processes:

```powershell
Get-Process python*
```

Stop all Python processes:

```powershell
Stop-Process -Name python
```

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

Example deeper model training:

```powershell
.\run.ps1 train --config "configs\asvspoof-resnet34-attention.yaml" --train-root "runs\asvspoof-resnet34-attention" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_preprocessed"
```

Example forensic model training:

```powershell
.\run.ps1 train --config "configs\asvspoof-forensic-resnet34-attention.yaml" --train-root "runs\asvspoof-forensic-resnet34-attention" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000_forensic_preprocessed"
```

## Robustness evaluation

This evaluates the trained checkpoint on raw audio after these transforms:
noise, pitch shift, speed change, MP3-like compression, reverb, low-pass filter, and VoIP-like codec degradation.

Set a checkpoint path:

```powershell
$checkpoint="runs\asvspoof-smoke20-run2\checkpoints\best.pth"
```

Run robustness evaluation on the raw 20-file smoke test:

```powershell
.\run.ps1 robustness-asvspoof --config "configs\asvspoof-smoke20.yaml" --checkpoint $checkpoint --robustness-output "runs\asvspoof-smoke20-run2\robustness-test.yaml" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_smoke20\test"
```

Run robustness evaluation on the raw 1000-sample subset:

```powershell
.\run.ps1 robustness-asvspoof --config "configs\asvspoof-train.yaml" --checkpoint $checkpoint --robustness-output "runs\asvspoof-robustness.yaml" "E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_subset1000"
```
