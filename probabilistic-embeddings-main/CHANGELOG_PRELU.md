# PReLU Change Record

Date: 2026-04-06

## Summary
- Replaced the custom ReLU replacement (`ModReLU`) with `torch.nn.PReLU` in the ResNet backbone wiring.

## Files Changed
- `src/probabilistic_embeddings/layers/embedder/cnn.py`
  - Removed `ModReLU` usage in activation replacement flow.
  - Renamed helper behavior from ReLU->ModReLU to ReLU->PReLU.
  - Updated `ResNetModel.__init__` to call the new ReLU->PReLU replacement helper.
  - PReLU config used:
    - `num_parameters=1` (shared learnable slope per layer)
    - `init=0.25`

## Notes
- This affects torchvision ResNet backbones created via `ResNetModel` (e.g., `resnet18`, `resnet34`, `resnet50`, `resnet101`, and wide ResNets that use this wrapper).
- Wav2Vec2 models are not affected by this activation replacement.
