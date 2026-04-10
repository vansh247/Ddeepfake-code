import argparse


def parse_arguments():
    parser = argparse.ArgumentParser("Train classification model")
    parser.add_argument("cmd", help="Command to run",
                        choices=["train", "test", "cval", "evaluate", "evaluate-cval", "hopt", "hopt-cval",
                                 "trace-embedder", "hifigan-infer", "hifigan-benchmark"])
    parser.add_argument("data", nargs="?", help="Path to dataset root")
    parser.add_argument("--logger", help="Logger to use. Default is tensorboard. "
                                         "To use wandb, type 'wandb:<project-name>:<experiment-name>[:<group-name>]'")
    parser.add_argument("--config", help="Path to training config")
    parser.add_argument("--train-root", help="Training directory")
    parser.add_argument("--checkpoint", help="Path to initial checkpoint. Can contain mask with '{seed}' and '{fold}'.")
    parser.add_argument("--no-strict-init", help="Skip checkpoint mismatch errors", action="store_true")
    parser.add_argument("--trace-output", help="Path to traced model (for trace-embedder command).")
    parser.add_argument("--sweep-id", help="Connect to existing sweep id when hopt is called")
    parser.add_argument("--from-stage", help="Start training from specified stage. Use -1 to skip training.", type=int)
    parser.add_argument("--from-seed", help="Resume evaluation from given seed", type=int, default=0)
    parser.add_argument("--clean", help="Clean working directory after training (produce WandB logs only)",
                        action="store_true")
    parser.add_argument("--hifigan-config", help="Path to HiFi-GAN JSON config. Defaults to vendored config_v1.json.")
    parser.add_argument("--input-wav", help="Path to input WAV/FLAC file for hifigan-infer.")
    parser.add_argument("--input-mel", help="Path to mel tensor (.pt or .npy) for hifigan-infer.")
    parser.add_argument("--output-file", help="Path to synthesized WAV file for hifigan-infer.")
    parser.add_argument("--benchmark-output", help="Path to YAML benchmark report for hifigan-benchmark.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="Execution device for hifigan-infer.")
    parser.add_argument("--benchmark-devices", nargs="+", choices=["cpu", "cuda"],
                        help="Device list for hifigan-benchmark. Defaults to CPU and CUDA if available.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations for hifigan-benchmark.")
    parser.add_argument("--steps", type=int, default=30, help="Measured iterations for hifigan-benchmark.")
    parser.add_argument("--mel-frames", type=int, default=64, help="Mel frames per sample for hifigan-benchmark.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for hifigan-benchmark.")
    if hasattr(parser, "parse_intermixed_args"):
        return parser.parse_intermixed_args()
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    from .commands.basic import train, test
    from .commands.cval import cval
    from .commands.evaluate import evaluate
    from .commands.hifigan import hifigan_benchmark, hifigan_infer
    from .commands.trace import trace_embedder

    commands = {
        "train": train,
        "test": test,
        "cval": cval,
        "evaluate": lambda args: evaluate(args, run_cval=False),
        "evaluate-cval": lambda args: evaluate(args, run_cval=True),
        "hopt": lambda args: __import__("probabilistic_embeddings.commands.hopt", fromlist=["hopt"]).hopt(args, run_cval=False),
        "hopt-cval": lambda args: __import__("probabilistic_embeddings.commands.hopt", fromlist=["hopt"]).hopt(args, run_cval=True),
        "trace-embedder": trace_embedder,
        "hifigan-infer": hifigan_infer,
        "hifigan-benchmark": hifigan_benchmark
    }
    commands[args.cmd](args)
