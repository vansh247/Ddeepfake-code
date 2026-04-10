from pathlib import Path

from ..audio import HiFiGANVocoder, benchmark_vocoder
from ..io import write_yaml


def _resolve_output_path(args):
    if args.output_file:
        return Path(args.output_file)
    if args.input_wav:
        return Path(args.input_wav).with_name(Path(args.input_wav).stem + "_hifigan.wav")
    if args.input_mel:
        return Path(args.input_mel).with_name(Path(args.input_mel).stem + "_hifigan.wav")
    return Path("hifigan_output.wav")


def hifigan_infer(args):
    if args.checkpoint is None:
        raise RuntimeError("Need --checkpoint for hifigan-infer.")
    if not args.input_wav and not args.input_mel:
        raise RuntimeError("Need --input-wav or --input-mel for hifigan-infer.")

    vocoder = HiFiGANVocoder.from_files(
        args.checkpoint,
        config_path=args.hifigan_config,
        device=args.device
    )

    if args.input_wav:
        audio = vocoder.infer_from_wav_path(args.input_wav)
    else:
        from ..audio.hifi_gan import _load_mel_tensor
        mel = _load_mel_tensor(args.input_mel)
        audio = vocoder.infer_from_mel(mel)

    output_path = _resolve_output_path(args)
    vocoder.save_audio(audio, output_path)
    print("Saved HiFi-GAN output to {}".format(output_path))


def hifigan_benchmark(args):
    report = benchmark_vocoder(
        args.checkpoint,
        config_path=args.hifigan_config,
        devices=args.benchmark_devices,
        batch_size=args.batch_size,
        mel_frames=args.mel_frames,
        warmup=args.warmup,
        steps=args.steps,
    )

    for result in report["results"]:
        print(
            "{device} ({device_name}): {mean_latency_ms:.2f} ms +- {std_latency_ms:.2f} ms, "
            "RTF={real_time_factor:.4f}, audio_sec/s={audio_seconds_per_second:.2f}".format(**result)
        )
        if "max_memory_mb" in result:
            print("  max_memory_mb={:.2f}".format(result["max_memory_mb"]))

    if args.benchmark_output:
        write_yaml(report, args.benchmark_output)
        print("Saved benchmark report to {}".format(args.benchmark_output))
