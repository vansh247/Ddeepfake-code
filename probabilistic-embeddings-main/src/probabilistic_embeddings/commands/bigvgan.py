from pathlib import Path

from ..audio import benchmark_bigvgan, run_bigvgan_with_speed_record
from ..io import write_yaml


def bigvgan_infer(args):
    output_path, report_path, report = run_bigvgan_with_speed_record(args)
    print("Saved BigVGAN output to {}".format(output_path))
    print("Saved BigVGAN speed report to {}".format(report_path))
    for result in report["results"]:
        print(
            "{device} ({device_name}): {mean_latency_ms:.2f} ms +- {std_latency_ms:.2f} ms, "
            "RTF={real_time_factor:.4f}, audio_sec/s={audio_seconds_per_second:.2f}".format(**result)
        )
        if "max_memory_mb" in result:
            print("  max_memory_mb={:.2f}".format(result["max_memory_mb"]))


def bigvgan_benchmark(args):
    report = benchmark_bigvgan(
        args.checkpoint,
        config_path=args.bigvgan_config,
        model_id=args.bigvgan_model,
        devices=args.benchmark_devices,
        batch_size=args.batch_size,
        mel_frames=args.mel_frames,
        warmup=args.warmup,
        steps=args.steps,
        use_cuda_kernel=args.bigvgan_use_cuda_kernel,
    )

    for result in report["results"]:
        print(
            "{device} ({device_name}): {mean_latency_ms:.2f} ms +- {std_latency_ms:.2f} ms, "
            "RTF={real_time_factor:.4f}, audio_sec/s={audio_seconds_per_second:.2f}".format(**result)
        )
        if "max_memory_mb" in result:
            print("  max_memory_mb={:.2f}".format(result["max_memory_mb"]))

    if args.benchmark_output:
        benchmark_output = Path(args.benchmark_output)
        benchmark_output.parent.mkdir(parents=True, exist_ok=True)
        write_yaml(report, benchmark_output)
        print("Saved benchmark report to {}".format(benchmark_output))
