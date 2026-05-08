import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from ..dataset import ASVSpoofDataset


def preprocess_asvspoof(args):
    if not args.data:
        raise RuntimeError("Need ASVspoof source dataset root.")
    if not args.preprocess_output:
        raise RuntimeError("Need --preprocess-output.")

    config = {
        "sample_rate": args.preprocess_sample_rate,
        "n_fft": args.preprocess_n_fft,
        "hop_length": args.preprocess_hop_length,
        "win_length": args.preprocess_win_length,
        "target_num_samples": args.preprocess_target_num_samples,
        "representation": args.preprocess_representation,
    }
    dataset = ASVSpoofDataset(args.data, protocol=args.protocol, config=config)

    output_root = Path(args.preprocess_output)
    output_spectrogram = output_root / "spectrogram"
    output_spectrogram.mkdir(parents=True, exist_ok=True)

    protocol_path = Path(dataset._protocol)
    output_protocol = output_root / protocol_path.name
    shutil.copyfile(str(protocol_path), str(output_protocol))

    written = 0
    skipped = 0
    for index, (source_path, label) in enumerate(dataset._items):
        stem = Path(source_path).stem
        output_path = output_spectrogram / (stem + ".png")
        if output_path.exists() and not args.preprocess_overwrite:
            skipped += 1
            continue
        image, _ = dataset[index]
        image.save(str(output_path))
        written += 1
        if args.preprocess_progress and (written + skipped) % args.preprocess_progress == 0:
            print("Processed {} / {} samples".format(written + skipped, len(dataset)))

    manifest = {
        "task": "preprocess-asvspoof",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": os.path.abspath(args.data),
        "source_protocol": str(protocol_path.resolve()),
        "output_root": str(output_root.resolve()),
        "output_protocol": str(output_protocol.resolve()),
        "num_samples": len(dataset),
        "written": written,
        "skipped": skipped,
        "config": config,
    }
    manifest_path = output_root / "preprocess-manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, sort_keys=True)

    print("Preprocessed ASVspoof data to {}".format(output_root.resolve()))
    print("Wrote {} spectrograms, skipped {} existing files.".format(written, skipped))
    print("Copied protocol to {}".format(output_protocol.resolve()))
    print("Saved manifest to {}".format(manifest_path.resolve()))
