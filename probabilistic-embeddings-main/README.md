# Probabilistic Embeddings

This repository is a working research fork of `probabilistic-embeddings` with:

- the original probabilistic metric learning codebase,
- local Windows-friendly run helpers,
- ASVspoof preprocessing and training workflows,
- a dedicated deepfake-detection architecture scaffold,
- robustness evaluation utilities,
- additional experiment configs and notes for day-to-day research use.

## What Is Here

The core library implements probabilistic and deterministic metric learning models, including:

- HIB
- PFE
- DUL-reg
- DUL-cls
- SCF
- vMF-FL
- vMF-loss
- SPE
- DSML
- ArcFace
- CosFace
- Proxy-Anchor
- Multi-Similarity
- Proxy-NCA

## Repository Layout

- `src/probabilistic_embeddings/`: main library code.
- `src/probabilistic_embeddings/deepfake_detection/`: deepfake-detection system scaffold organized by workflow responsibility.
- `configs/`: training and evaluation configs.
- `scripts/`: helper scripts for subsets, preprocessing, prediction, performance, and config generation.
- `docs/`: workflow notes and local project documentation.
- `tests/`: unit and regression tests.
- `run.ps1`: Windows entrypoint for training, testing, preprocessing, and robustness commands.
- `ASVSPOOF_COMMANDS.txt`: short copy-paste command sheet for common ASVspoof runs.

Local environments, run outputs, caches, and temporary build artifacts are intentionally not part of the tracked project state.

## Quick Start

### Windows workflow

From the repo root:

```powershell
cd "E:\RESEARCH\probabilistic-embeddings-main\probabilistic-embeddings-main"
```

Run training:

```powershell
.\run.ps1 train --config "configs\asvspoof-train.yaml" --train-root "runs\example-run" "<path-to-dataset-root>"
```

Run evaluation:

```powershell
.\run.ps1 test --config "configs\asvspoof-train.yaml" --checkpoint "runs\example-run\checkpoints\best.pth" "<path-to-dataset-root>"
```

### Python workflow

```bash
pip install -e .
python -m probabilistic_embeddings train --config <config> --train-root <run-root> <data-root>
```

## ASVspoof Workflow

This fork includes a full ASVspoof pipeline:

- subset creation,
- spectrogram preprocessing,
- forensic-feature preprocessing,
- training on raw or preprocessed data,
- robustness evaluation under multiple degradations.

Best starting points:

- `ASVSPOOF_COMMANDS.txt`
- `docs/asvspoof-workflow.md`
- `docs/asvspoof-modeling.md`
- `docs/deepfake-detection-architecture.md`

## Main Commands

Supported top-level commands include:

- `train`
- `test`
- `cval`
- `evaluate`
- `evaluate-cval`
- `hopt`
- `hopt-cval`
- `trace-embedder`
- `preprocess-asvspoof`
- `robustness-asvspoof`
- `hifigan-infer`
- `hifigan-benchmark`
- `matcha-infer`
- `matcha-benchmark`
- `bigvgan-infer`
- `bigvgan-benchmark`
- `vits-infer`
- `vits-benchmark`

On Windows, use `run.ps1` so the repo-local environment and `PYTHONPATH` are handled consistently.

## Documentation

The local docs are organized by purpose:

- `docs/README.md`: documentation index.
- `docs/windows-usage.md`: Windows environment and command usage.
- `docs/asvspoof-workflow.md`: end-to-end ASVspoof commands.
- `docs/asvspoof-modeling.md`: ASVspoof modeling notes and robustness context.
- `docs/deepfake-detection-architecture.md`: repo-level deepfake detection workflow and package layout.
- `docs/modeling-overview.md`: broader modeling overview.
- `docs/architecture-change-log.md`: local fork-specific changes.

## Installation Notes

Base package installation:

```bash
pip install -e .
```

Windows helper notes:

- `run.ps1` prefers `.venv311`, then `.venv38`, then `.venv`.
- it injects `src` into `PYTHONPATH`,
- it sets `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` for older dependency compatibility.

## Testing

Run the full test suite:

```powershell
.\run.ps1 tests
```

Or with Python directly:

```bash
pytest
```

Some local environments may need missing dependencies installed before the suite can collect fully.

## Datasets

The codebase supports multiple metric learning and classification datasets, including:

- MS1MV2
- MS1MV3
- LFW
- CASIA
- Cars196
- CUB200
- InShop
- SOP
- CIFAR
- MNIST
- SVHN
- ImageNet-family variants
- ASVspoof via the local fork additions

Dataset-specific adapters live under `src/probabilistic_embeddings/dataset/`.

## Reproducing Larger Experiment Sets

Reality-style config generation remains available:

```bash
mkdir -p configs/reality/generated
python scripts/configs/generate-reality.py configs/reality/templates/ configs/reality/generated/ --best configs/reality/best/
```

## Citation

If you use the original project in research, cite:

```bibtex
@inproceedings{pml2022,
  title={Probabilistic Embeddings Revisited},
  author={Ivan Karpukhin and Stanislav Dereka and Sergey Kolesnikov},
  year={2022},
  url={https://arxiv.org/pdf/2202.06768.pdf}
}
```
