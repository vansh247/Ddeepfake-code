from ..audio import benchmark_matcha, run_matcha_with_speed_record


def matcha_infer(args):
    main_result, report = run_matcha_with_speed_record(args)
    print("Matcha-TTS run completed on {} in {:.2f} s".format(main_result["device"], main_result["elapsed_seconds"]))
    print("Saved Matcha-TTS speed report to {}".format(report["report_path"]))
    for record in report["records"]:
        if record["returncode"] != 0:
            print("{} run failed".format(record["device"]))
            continue
        print(
            "{}: elapsed={:.2f}s, matcha_rtf={}, matcha_plus_vocoder_rtf={}".format(
                record["device"],
                record["elapsed_seconds"],
                record["average_matcha_rtf"],
                record["average_matcha_vocoder_rtf"],
            )
        )


def matcha_benchmark(args):
    report = benchmark_matcha(args)
    print("Saved Matcha-TTS benchmark report to {}".format(report["report_path"]))
    for record in report["records"]:
        print(
            "{}: returncode={}, elapsed={:.2f}s, matcha_rtf={}, matcha_plus_vocoder_rtf={}".format(
                record["device"],
                record["returncode"],
                record["elapsed_seconds"],
                record["average_matcha_rtf"],
                record["average_matcha_vocoder_rtf"],
            )
        )
