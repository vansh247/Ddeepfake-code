def get_commands():
    from ..commands.asvspoof import preprocess_asvspoof
    from ..commands.basic import train, test
    from ..commands.bigvgan import bigvgan_benchmark, bigvgan_infer
    from ..commands.cval import cval
    from ..commands.evaluate import evaluate
    from ..commands.hifigan import hifigan_benchmark, hifigan_infer
    from ..commands.matcha import matcha_benchmark, matcha_infer
    from ..commands.robustness import robustness_asvspoof
    from ..commands.trace import trace_embedder
    from ..commands.vits import vits_benchmark, vits_infer

    return {
        "train": train,
        "test": test,
        "cval": cval,
        "evaluate": lambda args: evaluate(args, run_cval=False),
        "evaluate-cval": lambda args: evaluate(args, run_cval=True),
        "hopt": lambda args: __import__("probabilistic_embeddings.commands.hopt", fromlist=["hopt"]).hopt(args, run_cval=False),
        "hopt-cval": lambda args: __import__("probabilistic_embeddings.commands.hopt", fromlist=["hopt"]).hopt(args, run_cval=True),
        "trace-embedder": trace_embedder,
        "hifigan-infer": hifigan_infer,
        "hifigan-benchmark": hifigan_benchmark,
        "matcha-infer": matcha_infer,
        "matcha-benchmark": matcha_benchmark,
        "bigvgan-infer": bigvgan_infer,
        "bigvgan-benchmark": bigvgan_benchmark,
        "vits-infer": vits_infer,
        "vits-benchmark": vits_benchmark,
        "preprocess-asvspoof": preprocess_asvspoof,
        "robustness-asvspoof": robustness_asvspoof
    }
