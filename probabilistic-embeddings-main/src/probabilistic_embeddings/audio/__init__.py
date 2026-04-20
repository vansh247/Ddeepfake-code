from .bigvgan import BigVGANVocoder, benchmark_bigvgan, run_bigvgan_with_speed_record
from .hifi_gan import HiFiGANVocoder, benchmark_vocoder
from .matcha_tts import benchmark_matcha, run_matcha_with_speed_record
from .vits_tts import benchmark_vits, run_vits_with_speed_record

__all__ = [
    "BigVGANVocoder",
    "benchmark_bigvgan",
    "run_bigvgan_with_speed_record",
    "HiFiGANVocoder",
    "benchmark_vocoder",
    "run_matcha_with_speed_record",
    "benchmark_matcha",
    "run_vits_with_speed_record",
    "benchmark_vits",
]
