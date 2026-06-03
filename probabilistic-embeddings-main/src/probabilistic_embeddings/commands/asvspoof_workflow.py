from collections import OrderedDict

from ..dataset import ASVSpoofDataset
from ..io import read_yaml


def load_asvspoof_workflow_config(config_path=None):
    defaults = ASVSpoofDataset.get_default_config()
    workflow = OrderedDict([
        ("preprocessing", OrderedDict(defaults)),
        ("evaluation", OrderedDict([("decision_threshold", 0.5)])),
    ])
    if not config_path:
        return workflow

    config = read_yaml(config_path) or {}
    dataset_params = ((config.get("dataset_params") or {}).get("dataset_instance_params") or {})
    workflow_config = config.get("asvspoof_workflow") or {}
    workflow_preprocessing = workflow_config.get("preprocessing") or {}
    workflow_evaluation = workflow_config.get("evaluation") or {}

    for key in defaults:
        if key in dataset_params:
            workflow["preprocessing"][key] = dataset_params[key]
        if key in workflow_preprocessing:
            workflow["preprocessing"][key] = workflow_preprocessing[key]
    if "decision_threshold" in workflow_evaluation:
        workflow["evaluation"]["decision_threshold"] = workflow_evaluation["decision_threshold"]
    return workflow


def resolve_preprocessing_config(args):
    workflow = load_asvspoof_workflow_config(getattr(args, "config", None))
    preprocessing = OrderedDict(workflow["preprocessing"])
    overrides = {
        "sample_rate": getattr(args, "preprocess_sample_rate", None),
        "n_fft": getattr(args, "preprocess_n_fft", None),
        "hop_length": getattr(args, "preprocess_hop_length", None),
        "win_length": getattr(args, "preprocess_win_length", None),
        "representation": getattr(args, "preprocess_representation", None),
        "target_num_samples": getattr(args, "preprocess_target_num_samples", None),
    }
    for key, value in overrides.items():
        if value is not None:
            preprocessing[key] = value
    return preprocessing


def resolve_decision_threshold(args, workflow_config=None):
    if getattr(args, "decision_threshold", None) is not None:
        return float(args.decision_threshold)
    workflow = workflow_config or load_asvspoof_workflow_config(getattr(args, "config", None))
    return float(workflow["evaluation"]["decision_threshold"])
