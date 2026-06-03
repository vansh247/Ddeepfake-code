import importlib


__all__ = [
    "commands",
    "criterion",
    "dataset",
    "deepfake_detection",
    "layers",
    "metrics",
    "model",
    "runner",
    "trainer",
]


def __getattr__(name):
    if name in __all__:
        module = importlib.import_module("." + name, __name__)
        globals()[name] = module
        return module
    raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
