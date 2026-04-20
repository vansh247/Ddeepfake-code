import argparse
import json
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser("Run a Coqui-TTS VITS model")
    parser.add_argument("--model", default="tts_models/en/ljspeech/vits")
    parser.add_argument("--text")
    parser.add_argument("--file")
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--speaker")
    parser.add_argument("--language")
    return parser.parse_args()


def read_text(args):
    if args.text:
        return args.text
    if args.file:
        return Path(args.file).read_text(encoding="utf-8").strip()
    raise ValueError("Pass --text or --file.")


def main():
    args = parse_args()
    text = read_text(args)
    output_file = Path(args.output_file).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    from TTS.api import TTS

    start = time.perf_counter()
    try:
        tts = TTS(model_name=args.model, progress_bar=False, gpu=args.device == "cuda")
    except TypeError:
        tts = TTS(model_name=args.model, progress_bar=False)
        if hasattr(tts, "to"):
            tts.to(args.device)
    load_seconds = time.perf_counter() - start

    synth_start = time.perf_counter()
    kwargs = {
        "text": text,
        "file_path": str(output_file),
    }
    if args.speaker:
        kwargs["speaker"] = args.speaker
    if args.language:
        kwargs["language"] = args.language
    tts.tts_to_file(**kwargs)
    synth_seconds = time.perf_counter() - synth_start

    print(
        json.dumps(
            {
                "model": args.model,
                "device": args.device,
                "text_length": len(text),
                "output_file": str(output_file),
                "load_seconds": load_seconds,
                "synthesis_seconds": synth_seconds,
                "elapsed_seconds": load_seconds + synth_seconds,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
