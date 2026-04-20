from ..audio import benchmark_vits, run_vits_with_speed_record


def vits_infer(args):
    main_result, report = run_vits_with_speed_record(args)
    print("VITS run completed on {} in {:.2f} s".format(main_result["device"], main_result["elapsed_seconds"]))
    print("Saved VITS output to {}".format(main_result["output_file"]))
    print("Saved VITS speed report to {}".format(report["report_path"]))
    for record in report["records"]:
        if record["returncode"] != 0:
            print("{} run failed".format(record["device"]))
            continue
        print(
            "{}: elapsed={:.2f}s, synthesis={}".format(
                record["device"],
                record["elapsed_seconds"],
                record.get("synthesis_seconds"),
            )
        )


def vits_benchmark(args):
    report = benchmark_vits(args)
    print("Saved VITS benchmark report to {}".format(report["report_path"]))
    for record in report["records"]:
        print(
            "{}: returncode={}, elapsed={:.2f}s, synthesis={}".format(
                record["device"],
                record["returncode"],
                record["elapsed_seconds"],
                record.get("synthesis_seconds"),
            )
        )
