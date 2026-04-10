# Attention Model Change Record

Date: 2026-04-06

## Summary
- Added attention-based ResNet backbones for embedding extraction.
- Switched ASVspoof training config to use the new attention model.

## Files Changed
- `src/probabilistic_embeddings/layers/embedder/cnn.py`
  - Added `SpatialSelfAttention2d`:
    - flattens `(B, C, H, W)` to spatial tokens `(B, H*W, C)`
    - applies `LayerNorm + MultiheadAttention + residual`
    - applies `LayerNorm + MLP + residual`
    - reshapes back to `(B, C, H, W)`
  - Added `AttentionResNetModel(ResNetModel)`:
    - reuses standard ResNet feature extraction
    - applies one spatial self-attention block on top of `layer4` features

- `src/probabilistic_embeddings/layers/embedder/embedder.py`
  - Imported `AttentionResNetModel`.
  - Added model types:
    - `resnet18_attention`
    - `resnet34_attention`
    - `resnet50_attention`
  - Updated model-type docs in `get_default_config`.

- `configs/asvspoof-train.yaml`
  - Changed dataset representation to `spectrogram` for CNN-style attention model input.
  - Switched embedder model:
    - from `wav2vec2_base`
    - to `resnet18_attention`
  - Set `pretrained: false` for this configuration.

## Notes
- The new attention model operates on 2D feature maps, so image/spectrogram input is used.
- Existing wav2vec2 pathway remains available and unchanged in code.
