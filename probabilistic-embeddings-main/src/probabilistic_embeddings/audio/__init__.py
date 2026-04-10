from .hifi_gan import HiFiGANVocoder, benchmark_vocoder
from .matcha_tts import benchmark_matcha, run_matcha_with_speed_record

__all__ = [
    "HiFiGANVocoder",
    "benchmark_vocoder",
    "run_matcha_with_speed_record",
    "benchmark_matcha",
]
