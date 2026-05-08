# Architecture Change Log

## 2026-04-06: Attention model update

Summary:

- added attention-based ResNet backbones for embedding extraction
- switched the ASVspoof training config to the attention model

Files changed:

- `src/probabilistic_embeddings/layers/embedder/cnn.py`
- `src/probabilistic_embeddings/layers/embedder/embedder.py`
- `configs/asvspoof-train.yaml`

Notes:

- the attention model operates on 2D feature maps, so image or spectrogram input is used
- the existing wav2vec2 pathway remains available in code

## 2026-04-06: PReLU update

Summary:

- replaced the custom ReLU replacement with `torch.nn.PReLU` in the ResNet backbone wiring

Files changed:

- `src/probabilistic_embeddings/layers/embedder/cnn.py`

Notes:

- this affects torchvision ResNet backbones created via `ResNetModel`
- wav2vec2 models are not affected by this activation replacement
