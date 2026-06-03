# Deepfake Detection Architecture

## Research Workflow

```text
Dataset
  -> Preprocessing
  -> Feature Extraction
  -> Data Augmentation
  -> Deepfake Detection Model
  -> Cross Validation
  -> Robustness Testing
  -> Performance Metrics
  -> Deployment
```

## Repository System Layout

```text
Deepfake Detection System
|
|-- Data Collection
|-- Audio Preprocessing
|-- Feature Engineering
|-- Model Training
|-- Model Evaluation
|-- Robustness Analysis
|-- Inference Engine
`-- Deployment
```

## Package Scaffold

The repo now exposes a dedicated package at `src/probabilistic_embeddings/deepfake_detection/` with one folder for each system block:

- `data_collection/`
- `audio_preprocessing/`
- `feature_engineering/`
- `model_training/`
- `model_evaluation/`
- `robustness_analysis/`
- `inference_engine/`
- `deployment/`

This is a structure layer, not a destructive rewrite. Existing code stays where it is, and each new module documents which current files already implement part of that responsibility.

## Current Mapping

### Data Collection

- dataset adapters already live in `src/probabilistic_embeddings/dataset/`
- subset tooling already lives in `scripts/data/`

### Audio Preprocessing

- ASVspoof preprocessing commands live in `src/probabilistic_embeddings/commands/asvspoof.py`
- centralized preprocessing defaults live in `src/probabilistic_embeddings/commands/asvspoof_workflow.py`

### Feature Engineering

- spectrogram and forensic feature generation live in `src/probabilistic_embeddings/dataset/asvspoof.py`
- representation selection lives in `configs/asvspoof-*.yaml`

### Model Training

- training orchestration lives in `src/probabilistic_embeddings/runner.py`
- CLI training entrypoints live in `src/probabilistic_embeddings/commands/basic.py`
- optimizer and scheduling code live in `src/probabilistic_embeddings/trainer/`

### Model Evaluation

- evaluation and multi-seed execution live in `src/probabilistic_embeddings/commands/evaluate.py`
- cross-validation orchestration lives in `src/probabilistic_embeddings/commands/cval.py`
- metrics code lives in `src/probabilistic_embeddings/metrics/`

### Robustness Analysis

- robustness evaluation lives in `src/probabilistic_embeddings/commands/robustness.py`
- robustness metric regression tests live in `tests/test_asvspoof_robustness_metrics.py`

### Inference Engine

- model construction lives in `src/probabilistic_embeddings/model.py`
- checkpoint-backed test execution lives in `src/probabilistic_embeddings/commands/basic.py`

### Deployment

- CLI entry and environment wrapper live in `src/probabilistic_embeddings/__main__.py` and `run.ps1`

## Recommended Next Steps

1. Move future deepfake-specific code into the new `deepfake_detection/` package instead of broad top-level folders.
2. Keep synthesis-related code separate from this package unless it directly supports detector evaluation.
3. Add explicit inference and deployment commands when the serving format is decided.
