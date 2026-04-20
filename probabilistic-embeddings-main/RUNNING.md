# Running

Run commands from the repository root:

```text
E:\RESEARCH\probabilistic-embeddings-main\probabilistic-embeddings-main
```

This repo was originally set up for a local Python 3.8 environment in `.venv38`.
For newer NVIDIA GPUs, the helper script now prefers `.venv311`, then falls back to `.venv38` and `.venv`.

## Quick commands

Run the full test suite:

```powershell
.\run.ps1 tests -q
```

Run one test file:

```powershell
.\run.ps1 tests tests\criterion\test_criterion.py -q
```

Train:

```powershell
.\run.ps1 train --config <config.yaml> --train-root <train-root> <data-root>
```

Preprocess ASVspoof FLAC files into cached spectrogram PNG files:

```powershell
.\run.ps1 preprocess-asvspoof --protocol <protocol.txt> --preprocess-output <output-root> <data-root>
```

Evaluate a checkpoint:

```powershell
.\run.ps1 test --config <config.yaml> --checkpoint <checkpoint.pth> <data-root>
```

Hyperparameter search:

```powershell
.\run.ps1 hopt --config <config.yaml> --train-root <train-root> <data-root>
```

Trace embedder:

```powershell
.\run.ps1 trace-embedder --config <config.yaml> --checkpoint <checkpoint.pth> --trace-output <traced.pth> <data-root>
```

HiFi-GAN inference:

```powershell
.\run.ps1 hifigan-infer --checkpoint <g_XXXXXX> --input-wav <input.wav> --output-file <output.wav>
```

HiFi-GAN CPU/GPU benchmark with a saved YAML report:

```powershell
.\run.ps1 hifigan-benchmark --checkpoint <g_XXXXXX> --benchmark-output runs\hifigan-speed.yaml
```

Prepare a dedicated Matcha-TTS environment:

```powershell
.\scripts\setup-matcha-env.ps1
```

Run Matcha-TTS and save CPU/GPU speed records for the same text:

```powershell
.\run.ps1 matcha-infer --matcha-text "Hello from Matcha" --matcha-output-folder runs\matcha
```

Run Matcha-TTS benchmark only and save a YAML report:

```powershell
.\run.ps1 matcha-benchmark --matcha-text "Hello from Matcha" --matcha-speed-log runs\matcha-benchmark.yaml
```

Prepare a dedicated VITS/Coqui-TTS environment:

```powershell
.\scripts\setup-vits-env.ps1
```

Run VITS and save CPU/GPU speed records for the same text:

```powershell
.\run.ps1 vits-infer --vits-text "Hello from VITS" --vits-output-file runs\vits\utterance_001.wav
```

Run VITS benchmark only and save a YAML report:

```powershell
.\run.ps1 vits-benchmark --vits-text "Hello from VITS" --vits-speed-log runs\vits-benchmark.yaml
```

Run BigVGAN inference and automatically save CPU/GPU speed records for the same run:

```powershell
.\run.ps1 bigvgan-infer --checkpoint <bigvgan_generator.pt> --bigvgan-config <config.json> --input-wav <input.wav> --output-file runs\bigvgan-output.wav
```

Run BigVGAN benchmark only and save a YAML report:

```powershell
.\run.ps1 bigvgan-benchmark --checkpoint <bigvgan_generator.pt> --bigvgan-config <config.json> --benchmark-output runs\bigvgan-benchmark.yaml
```

## Notes

- The helper script prefers `.venv311\Scripts\python.exe`, then `.venv38\Scripts\python.exe`, and finally `.venv\Scripts\python.exe`.
- The helper script sets `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` to keep legacy Catalyst and tensorboardX dependencies working on modern Python.
- The helper script injects `src` into `PYTHONPATH`, so `pytest` and `python -m probabilistic_embeddings ...` work without an editable install.
- `faiss` falls back to the built-in `torch` or `numpy` KNN backends if the native Windows backend is unavailable.
- Warnings from old dependencies may still appear, but the repo test suite passes in this setup.

## ASVspoof

The repo now includes an `ASVSpoofDataset` that converts `.flac` clips into spectrogram RGB images on load.

The dataset name for the evaluation folder you shared is:

```text
asvspoof2021-df-eval
```

Example root:

```text
E:\RESEARCH\ASVspoof2021_DF_eval_part00\ASVspoof2021_DF_eval
```

It expects:

- a `flac\` directory with audio files
- an `ASVspoof...txt` protocol file in the dataset root

For faster repeat training, preprocess the FLAC files once:

```powershell
.\run.ps1 preprocess-asvspoof --protocol E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt --preprocess-output E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train_preprocessed E:\RESEARCH\ASVSPOOF2019\LA\ASVspoof2019_LA_train
```

The preprocessed root contains:

- `spectrogram\*.png`
- a copied ASVspoof protocol file
- `preprocess-manifest.json`

You can pass the preprocessed root to the normal training command.

## HiFi-GAN

The repo now vendors the upstream HiFi-GAN implementation under `src/probabilistic_embeddings/third_party/hifi_gan_upstream`.

Use `hifigan-infer` to synthesize audio from:

- `--input-wav` for waveform-to-mel-to-waveform reconstruction
- `--input-mel` for direct mel-to-waveform synthesis

Use `hifigan-benchmark` to record:

- CPU latency
- GPU latency when CUDA is available
- real-time factor
- GPU peak memory

## Matcha-TTS

The repo now vendors Matcha-TTS under `src/probabilistic_embeddings/third_party/matcha_tts_upstream`.

Because Matcha-TTS depends on a newer speech stack than the main classifier environment, it should run from a separate Python environment such as `.venv_matcha`.

`matcha-infer`:

- synthesizes speech from `--matcha-text` or `--matcha-file`
- saves audio into `--matcha-output-folder`
- writes a timestamped YAML report with CPU and GPU speed records by default

`matcha-benchmark`:

- runs temporary synthesis passes on requested devices
- writes a YAML benchmark report without keeping benchmark audio files

## VITS

The repo can run VITS through a separate Coqui-TTS environment, so it stays isolated from the main classifier dependencies.

Use `scripts\setup-vits-env.ps1` to create `.venv_vits` and install Coqui-TTS.

`vits-infer`:

- synthesizes speech from `--vits-text` or `--vits-file`
- defaults to `tts_models/en/ljspeech/vits`
- saves audio to `--vits-output-file`
- writes a timestamped YAML report with CPU and GPU speed records by default

`vits-benchmark`:

- runs temporary synthesis passes on requested devices
- writes a YAML benchmark report without keeping benchmark audio files

## BigVGAN

The repo now vendors BigVGAN under `src/probabilistic_embeddings/third_party/bigvgan_upstream`.

`bigvgan-infer`:

- synthesizes waveform output from `--input-wav` or `--input-mel`
- supports `--checkpoint` plus `--bigvgan-config`, or `--bigvgan-model`
- writes a timestamped YAML report with CPU and GPU speed records by default

`bigvgan-benchmark`:

- runs pure vocoder latency measurements on requested devices
- writes a YAML benchmark report when `--benchmark-output` is provided
