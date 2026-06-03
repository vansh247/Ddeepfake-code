from dataclasses import dataclass


@dataclass(frozen=True)
class DeepfakeDetectionStage:
    name: str
    package: str
    purpose: str


PIPELINE_STAGES = (
    DeepfakeDetectionStage("Dataset", "data_collection", "Collect, catalog, and split audio datasets."),
    DeepfakeDetectionStage("Preprocessing", "audio_preprocessing", "Normalize, resample, and prepare audio inputs."),
    DeepfakeDetectionStage("Feature Extraction", "feature_engineering", "Build spectrogram, forensic, or other derived representations."),
    DeepfakeDetectionStage("Data Augmentation", "feature_engineering", "Apply train-time perturbations and feature-space variants."),
    DeepfakeDetectionStage("Deepfake Detection Model", "model_training", "Train detection architectures on the prepared features."),
    DeepfakeDetectionStage("Cross Validation", "model_evaluation", "Run fold-based evaluation and experiment comparison."),
    DeepfakeDetectionStage("Robustness Testing", "robustness_analysis", "Measure degradation under attacks and channel shifts."),
    DeepfakeDetectionStage("Performance Metrics", "model_evaluation", "Report accuracy, F1, EER, calibration, and related metrics."),
    DeepfakeDetectionStage("Deployment", "deployment", "Package models and inference settings for downstream use."),
)


SYSTEM_COMPONENTS = (
    DeepfakeDetectionStage("Data Collection", "data_collection", "Dataset acquisition, manifests, and split metadata."),
    DeepfakeDetectionStage("Audio Preprocessing", "audio_preprocessing", "Waveform standardization and cache generation."),
    DeepfakeDetectionStage("Feature Engineering", "feature_engineering", "Signal-derived features for detector input."),
    DeepfakeDetectionStage("Model Training", "model_training", "Optimization, checkpoints, and training configs."),
    DeepfakeDetectionStage("Model Evaluation", "model_evaluation", "Validation, test-time reports, and threshold analysis."),
    DeepfakeDetectionStage("Robustness Analysis", "robustness_analysis", "Attack sweeps and stress-test reporting."),
    DeepfakeDetectionStage("Inference Engine", "inference_engine", "Prediction-time loading and decision logic."),
    DeepfakeDetectionStage("Deployment", "deployment", "Operational packaging and serving handoff."),
)


class DeepfakeDetectionSystem:
    """Small architecture registry for the repo's deepfake detection workflow."""

    def __init__(self):
        self.pipeline = PIPELINE_STAGES
        self.components = SYSTEM_COMPONENTS

    def as_markdown_lines(self):
        lines = ["Dataset", "-> Preprocessing", "-> Feature Extraction", "-> Data Augmentation",
                 "-> Deepfake Detection Model", "-> Cross Validation", "-> Robustness Testing",
                 "-> Performance Metrics", "-> Deployment"]
        return lines
