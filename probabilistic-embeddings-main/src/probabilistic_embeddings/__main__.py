import argparse


def parse_arguments():
    parser = argparse.ArgumentParser("Train classification model")
    parser.add_argument("cmd", help="Command to run",
                        choices=["train", "test", "cval", "evaluate", "evaluate-cval", "hopt", "hopt-cval",
                                 "trace-embedder", "hifigan-infer", "hifigan-benchmark",
                                 "matcha-infer", "matcha-benchmark", "bigvgan-infer", "bigvgan-benchmark",
                                 "vits-infer", "vits-benchmark", "preprocess-asvspoof",
                                 "robustness-asvspoof"])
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
    parser.add_argument("--matcha-python", help="Path to Python executable for the separate Matcha-TTS environment.")
    parser.add_argument("--matcha-model", default="matcha_ljspeech", help="Matcha pretrained model name.")
    parser.add_argument("--matcha-checkpoint", help="Path to Matcha checkpoint for custom synthesis.")
    parser.add_argument("--matcha-vocoder", help="Matcha vocoder name, for example hifigan_T2_v1.")
    parser.add_argument("--matcha-text", help="Text to synthesize with Matcha-TTS.")
    parser.add_argument("--matcha-file", help="Text file to synthesize with Matcha-TTS.")
    parser.add_argument("--matcha-speaker", type=int, help="Speaker id for multispeaker Matcha models.")
    parser.add_argument("--matcha-temperature", type=float, default=0.667, help="Matcha sampling temperature.")
    parser.add_argument("--matcha-speaking-rate", type=float, help="Matcha speaking rate.")
    parser.add_argument("--matcha-steps", type=int, default=10, help="Matcha ODE steps.")
    parser.add_argument("--matcha-denoiser-strength", type=float, default=0.00025, help="Matcha vocoder denoiser strength.")
    parser.add_argument("--matcha-output-folder", default="runs/matcha", help="Output folder for Matcha synthesis.")
    parser.add_argument("--matcha-batched", action="store_true", help="Enable batched Matcha synthesis.")
    parser.add_argument("--matcha-batch-size", type=int, default=32, help="Batch size for batched Matcha synthesis.")
    parser.add_argument("--matcha-speed-log", help="YAML path for Matcha speed records.")
    parser.add_argument("--matcha-record-devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"],
                        help="Devices to record for Matcha runs.")
    parser.add_argument("--bigvgan-config", help="Path to BigVGAN config JSON. Defaults to vendored bigvgan_v2_24khz_100band_256x.json.")
    parser.add_argument("--bigvgan-model", help="BigVGAN local directory or Hugging Face model id.")
    parser.add_argument("--bigvgan-use-cuda-kernel", action="store_true", help="Enable BigVGAN fused CUDA kernel for CUDA inference.")
    parser.add_argument("--bigvgan-speed-log", help="YAML path for BigVGAN speed records written after bigvgan-infer.")
    parser.add_argument("--bigvgan-record-devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"],
                        help="Devices to record for BigVGAN runs.")
    parser.add_argument("--vits-python", help="Path to Python executable for the separate VITS/Coqui-TTS environment.")
    parser.add_argument("--vits-model", default="tts_models/en/ljspeech/vits", help="Coqui-TTS VITS model name.")
    parser.add_argument("--vits-text", help="Text to synthesize with VITS.")
    parser.add_argument("--vits-file", help="Text file to synthesize with VITS.")
    parser.add_argument("--vits-output-file", default="runs/vits/utterance_001.wav", help="Output WAV path for VITS synthesis.")
    parser.add_argument("--vits-speaker", help="Speaker name/id for multispeaker VITS models.")
    parser.add_argument("--vits-language", help="Language id for multilingual VITS models.")
    parser.add_argument("--vits-speed-log", help="YAML path for VITS speed records.")
    parser.add_argument("--vits-record-devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"],
                        help="Devices to record for VITS runs.")
    parser.add_argument("--protocol", help="Path to an ASVspoof protocol file.")
    parser.add_argument("--preprocess-output", help="Output root for preprocessed ASVspoof spectrogram dataset.")
    parser.add_argument("--preprocess-overwrite", action="store_true", help="Overwrite existing preprocessed spectrogram PNG files.")
    parser.add_argument("--preprocess-sample-rate", type=int, default=16000, help="Target sample rate for ASVspoof preprocessing.")
    parser.add_argument("--preprocess-n-fft", type=int, default=512, help="FFT size for ASVspoof spectrogram preprocessing.")
    parser.add_argument("--preprocess-hop-length", type=int, default=160, help="Hop length for ASVspoof spectrogram preprocessing.")
    parser.add_argument("--preprocess-win-length", type=int, default=400, help="Window length for ASVspoof spectrogram preprocessing.")
    parser.add_argument("--preprocess-representation", default="spectrogram", choices=["spectrogram", "forensic"],
                        help="ASVspoof image representation to save during preprocessing.")
    parser.add_argument("--preprocess-target-num-samples", type=int, default=64000, help="Pad or crop each ASVspoof waveform to this many samples.")
    parser.add_argument("--preprocess-progress", type=int, default=250, help="Print ASVspoof preprocessing progress every N samples. Use 0 to disable.")
    parser.add_argument("--robustness-output", help="YAML path for ASVspoof robustness metrics.")
    if hasattr(parser, "parse_intermixed_args"):
        return parser.parse_intermixed_args()
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    from .commands.asvspoof import preprocess_asvspoof
    from .commands.basic import train, test
    from .commands.cval import cval
    from .commands.evaluate import evaluate
    from .commands.robustness import robustness_asvspoof
    from .commands.bigvgan import bigvgan_benchmark, bigvgan_infer
    from .commands.hifigan import hifigan_benchmark, hifigan_infer
    from .commands.matcha import matcha_benchmark, matcha_infer
    from .commands.trace import trace_embedder
    from .commands.vits import vits_benchmark, vits_infer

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
    commands[args.cmd](args)
