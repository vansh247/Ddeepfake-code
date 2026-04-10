import numpy as np

import pretrainedmodels
import torch
import torchvision

from ...third_party import efficientnet, ModelM3
from ...third_party import PyramidNet as PyramidNetImpl
from ...third_party.cotraining.model import resnet as cotraining
from . import cgd
from . import bn_inception_simple


def _replace_relu_with_prelu(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.ReLU):
            setattr(module, name, torch.nn.PReLU(num_parameters=1, init=0.25))
        else:
            _replace_relu_with_prelu(child)


class SpatialSelfAttention2d(torch.nn.Module):
    """Self-attention block over spatial tokens of a CNN feature map."""

    def __init__(self, channels, num_heads=8, mlp_ratio=0.5, dropout=0.0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels ({}) must be divisible by num_heads ({})".format(channels, num_heads))
        hidden_channels = max(int(channels * mlp_ratio), 64)
        self.norm1 = torch.nn.LayerNorm(channels)
        self.attn = torch.nn.MultiheadAttention(channels, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = torch.nn.LayerNorm(channels)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(channels, hidden_channels),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_channels, channels)
        )

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)

        attn_input = self.norm1(tokens)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        tokens = tokens + attn_output

        ffn_input = self.norm2(tokens)
        tokens = tokens + self.ffn(ffn_input)

        return tokens.transpose(1, 2).reshape(b, c, h, w)


class Wav2Vec2Model(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        try:
            import torchaudio
        except ImportError as e:
            raise ImportError("Wav2Vec2 model requires `torchaudio`. Please install torchaudio first.") from e

        bundles = {
            "wav2vec2_base": "WAV2VEC2_BASE",
            "wav2vec2_large": "WAV2VEC2_LARGE"
        }
        if name not in bundles:
            raise ValueError("Unknown wav2vec2 model {}.".format(name))
        if not pretrained:
            raise ValueError("Wav2Vec2 is available only with pretrained=True in this repository.")

        bundle = getattr(torchaudio.pipelines, bundles[name])
        self._model = bundle.get_model()
        with torch.no_grad():
            sample = torch.zeros(1, 16000)
            features, _ = self._model.extract_features(sample)
            if isinstance(features, (list, tuple)):
                self._channels = features[-1].shape[-1]
            else:
                self._channels = features.shape[-1]

    @property
    def input_size(self):
        return 16000

    @property
    def channels(self):
        return self._channels

    @property
    def mean(self):
        return [0.0]

    @property
    def std(self):
        return [1.0]

    def forward(self, input):
        if input.ndim == 4:
            # Compatibility path: convert spectrogram-like tensors to a 1-D temporal signal.
            input = input.mean(dim=1).mean(dim=1)
        elif input.ndim == 3:
            input = input.squeeze(1)
        elif input.ndim != 2:
            raise ValueError("Expected waveform tensor with shape (B, T), got {}.".format(tuple(input.shape)))
        features, _ = self._model.extract_features(input)
        if isinstance(features, (list, tuple)):
            features = features[-1]
        return features.transpose(1, 2).unsqueeze(-2)


class ResNetModel(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        self._model = getattr(torchvision.models, name)(pretrained=pretrained)
        _replace_relu_with_prelu(self._model)
        self._channels = self._model.fc.in_features
        self._model.avgpool = torch.nn.Identity()
        self._model.fc = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 224

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.485, 0.456, 0.406]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [0.229, 0.224, 0.225]

    def forward(self, input):
        x = input
        x = self._model.conv1(x)
        x = self._model.bn1(x)
        x = self._model.relu(x)
        x = self._model.maxpool(x)

        x = self._model.layer1(x)
        x = self._model.layer2(x)
        x = self._model.layer3(x)
        x = self._model.layer4(x)
        return x


class AttentionResNetModel(ResNetModel):
    """ResNet backbone with a spatial self-attention block on top of layer4 features."""

    def __init__(self, name, pretrained=False, num_heads=8):
        super().__init__(name, pretrained=pretrained)
        self._attention = SpatialSelfAttention2d(self._channels, num_heads=num_heads)

    def forward(self, input):
        x = super().forward(input)
        return self._attention(x)


class TorchVGGModel(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        self._model = getattr(torchvision.models, name)(pretrained=pretrained)
        self._channels = self._model.features[-3].out_channels
        self._model.avgpool = torch.nn.Identity()
        self._model.classifier = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 224

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.485, 0.456, 0.406]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [0.229, 0.224, 0.225]

    def forward(self, input):
        x = input
        x = self._model.features(x)

        return x


class CotrainingModel(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        if pretrained:
            raise ValueError("Pretrained co-training models are not available.")
        super().__init__()
        self._model = getattr(cotraining, name)()
        self._channels = self._model.fc.in_features
        self._model.avgpool = torch.nn.Identity()
        self._model.fc = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 224

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.485, 0.456, 0.406]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [0.229, 0.224, 0.225]

    def forward(self, input):
        x = input
        x = self._model.layer0(x)
        x = self._model.layer1(x)
        x = self._model.layer2(x)
        x = self._model.layer3(x)
        if self._model.layer4 is not None:
            x = self._model.layer4(x)
        return x


class EfficientNet(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        self._model = getattr(efficientnet, name)(pretrained=pretrained)
        self._channels = self._model.classifier[-1].in_features
        self._model.avgpool = torch.nn.Identity()
        self._model.classifier = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 224

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.485, 0.456, 0.406]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [0.229, 0.224, 0.225]

    def forward(self, input):
        return self._model.features(input)


class PyramidNet(PyramidNetImpl):
    def __init__(self, dataset, depth, alpha, pretrained=False):
        if pretrained:
            raise NotImplementedError("No pretrained PyramidNet available.")
        super().__init__(dataset, depth=depth, alpha=alpha, num_classes=1)
        self._channels = self.fc.in_features
        self.avgpool = torch.nn.Identity()
        self.fc = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 224

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.485, 0.456, 0.406]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [0.229, 0.224, 0.225]

    def forward(self, input):
        return super().features(input)


class PMModel(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        pretrained = "imagenet" if pretrained else None
        self._model = self._get_model(name, pretrained=pretrained)
        self._channels = self._model.last_linear.in_features
        self._model.global_pool = torch.nn.Identity()
        self._model.last_linear = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        try:
            return self._model.input_size[1]
        except AttributeError:
            raise RuntimeError("Input size is available only for pretrained models.")

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        scale = self._model.input_range[1]
        result = np.array(self._model.mean) / scale
        result = self._adjust_colorspace(result[None])[0]
        return result

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        scale = self._model.input_range[1]
        result = np.array(self._model.std) / scale
        result = self._adjust_colorspace(result[None])[0]
        return result

    def forward(self, input):
        x = self._adjust_colorspace(input)
        x = self._model.features(x)
        return x

    def _get_model(self, name, pretrained):
        return getattr(pretrainedmodels, name)(num_classes=1000, pretrained=pretrained)

    def _adjust_colorspace(self, input):
        if input.shape[1] != 3:
            raise ValueError("Bad input shape")
        if self._model.input_space == "RGB":
            return input
        assert self._model.input_space == "BGR"
        return input.flip(1)


class VGG(torch.nn.Module):
    def __init__(self, name, pretrained=False):
        super(VGG, self).__init__()
        if pretrained:
            raise ValueError("Pretrained weights are not available for VGG model.")
        if name == "M3":
            self._model = ModelM3()
        else:
            raise ValueError(f"Model name {name} is not available for VGG models.")
        self._channels = self._model.conv10.out_channels
        self._model.global_pool = torch.nn.Identity()
        self._model.last_linear = torch.nn.Identity()

    @property
    def input_size(self):
        """Pretrained model input image size."""
        return 28

    @property
    def channels(self):
        """Number of output channels."""
        return self._channels

    @property
    def mean(self):
        """Pretrained model input normalization mean."""
        return [0.5, 0.5, 0.5]

    @property
    def std(self):
        """Pretrained model input normalization STD."""
        return [1.0, 1.0, 1.0]

    def forward(self, input):
        return self._model.get_embedding(input)


class CGDModel(PMModel):
    def _get_model(self, name, pretrained):
        return getattr(cgd, name)(num_classes=1000, pretrained=pretrained)


class PAModel(PMModel):
    def _get_model(self, name, pretrained):
        if name != "bn_inception_simple":
            raise ValueError("Unknown model {}.".format(name))
        return getattr(bn_inception_simple, name)(pretrained=bool(pretrained))
