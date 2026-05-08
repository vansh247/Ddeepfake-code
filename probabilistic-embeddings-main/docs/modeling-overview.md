# Modeling Overview

This file summarizes the modeling techniques implemented in this repository using Mermaid diagrams.

## Overall modeling technique map

```mermaid
flowchart TD
    A[Project Modeling Techniques]

    A --> B[Input Representation]
    A --> C[Embedding Backbone]
    A --> D[Embedding Distribution]
    A --> E[Similarity Scoring]
    A --> F[Classification Head]
    A --> G[Training Objectives]

    B --> B1[Image input]
    B --> B2[Audio waveform input]
    B --> B3[Spectrogram image]
    B --> B4[Forensic 3-channel audio image]

    C --> C1[ResNet18]
    C --> C2[ResNet34]
    C --> C3[ResNet50]
    C --> C4[ResNet101]
    C --> C5[Attention ResNet18]
    C --> C6[Attention ResNet34]
    C --> C7[Attention ResNet50]
    C --> C8[EfficientNet V2 S/M/L]
    C --> C9[Wav2Vec2 Base/Large]
    C --> C10[Wide ResNet variants]
    C --> C11[PyramidNet]
    C --> C12[BNInception]
    C --> C13[SE-ResNet50]
    C --> C14[CGD SE-ResNet50]
    C --> C15[VGG M3 / VGG19]

    D --> D1[Dirac distribution]
    D --> D2[Normal or GMM distribution]
    D --> D3[vMF distribution]

    E --> E1[Dot product]
    E --> E2[Cosine similarity]
    E --> E3[Expected cosine similarity]
    E --> E4[Negative L2]
    E --> E5[Mutual likelihood score]
    E --> E6[HIB scorer]

    F --> F1[Linear classifier]
    F --> F2[ArcFace]
    F --> F3[CosFace]
    F --> F4[Log-likelihood classifier]
    F --> F5[vMF-loss classifier]
    F --> F6[SPE classifier]
    F --> F7[Scorer classifier]

    G --> G1[Cross-entropy]
    G --> G2[Hinge loss]
    G --> G3[Proxy-Anchor loss]
    G --> G4[Proxy-NCA loss]
    G --> G5[Multi-Similarity loss]
    G --> G6[Prior KLD regularization]
    G --> G7[PFE loss]
    G --> G8[HIB loss]
```

## Core model assembly pipeline

```mermaid
flowchart LR
    A[Input sample] --> B[Embedder]
    B --> C[Pooling]
    C --> D[Projection head]
    D --> E[Embedding distribution parameters]
    E --> F[Distribution layer]
    F --> G[Sampling or mean embedding]
    G --> H[Similarity scorer]
    G --> I[Classifier head]
    H --> J[Verification or retrieval metrics]
    I --> K[Classification logits]
    K --> L[Training losses]
```

## ASVspoof modeling pipeline

```mermaid
flowchart TD
    A[ASVspoof audio] --> B[16 kHz normalization]
    B --> C[Trim or pad to 64000 samples]

    C --> D1[Spectrogram representation]
    C --> D2[Forensic representation]

    D2 --> D21[Channel 1: log magnitude spectrogram]
    D2 --> D22[Channel 2: cepstral-style coefficients]
    D2 --> D23[Channel 3: spectral edge or artifact map]

    D1 --> E[Backbone]
    D2 --> E

    E --> E1[ResNet18 with spatial self-attention]
    E --> E2[ResNet34 with spatial self-attention]
    E --> E3[ResNet50 with spatial self-attention]
    E --> E4[EfficientNet V2 S]

    E1 --> F[128D deterministic embedding]
    E2 --> F
    E3 --> F
    E4 --> F

    F --> G[Linear bonafide or spoof classifier]
    G --> H[Cross-entropy training]
    G --> I[Prediction and robustness evaluation]
```

## Probabilistic metric learning families in the repo

```mermaid
flowchart TD
    A[Implemented Technique Families]

    A --> B[Probabilistic Metric Learning]
    A --> C[Deterministic Metric Learning]
    A --> D[Audio deep modeling extensions]

    B --> B1[HIB]
    B --> B2[PFE]
    B --> B3[DUL-reg]
    B --> B4[DUL-cls]
    B --> B5[SCF]
    B --> B6[vMF-FL]
    B --> B7[vMF-loss]
    B --> B8[SPE]
    B --> B9[DSML]

    C --> C1[ArcFace]
    C --> C2[CosFace]
    C --> C3[Proxy-Anchor]
    C --> C4[Multi-Similarity]
    C --> C5[Proxy-NCA]

    D --> D1[Spectrogram CNN modeling]
    D --> D2[Attention-augmented ResNets]
    D --> D3[EfficientNet-based spoof detection]
    D --> D4[Forensic multi-channel audio features]
```
