from unittest import TestCase, main

import numpy as np

from probabilistic_embeddings.dataset.asvspoof import ASVSpoofDataset


class TestAsvspoofDataset(TestCase):
    def test_energy_center_crop_prefers_high_energy_region(self):
        dataset = ASVSpoofDataset.__new__(ASVSpoofDataset)
        dataset._config = ASVSpoofDataset.get_default_config(target_num_samples=4, crop_strategy="energy_center")

        waveform = np.asarray([0.0, 0.0, 0.1, 0.2, 3.0, 3.0, 3.0, 3.0], dtype=np.float32)

        prepared = dataset._prepare_waveform(waveform, sample_rate=16000)

        np.testing.assert_allclose(prepared, np.asarray([3.0, 3.0, 3.0, 3.0], dtype=np.float32))

    def test_legacy_head_crop_can_be_requested(self):
        dataset = ASVSpoofDataset.__new__(ASVSpoofDataset)
        dataset._config = ASVSpoofDataset.get_default_config(target_num_samples=4, crop_strategy="head")

        waveform = np.asarray([0.0, 0.0, 0.1, 0.2, 3.0, 3.0, 3.0, 3.0], dtype=np.float32)

        prepared = dataset._prepare_waveform(waveform, sample_rate=16000)

        np.testing.assert_allclose(prepared, np.asarray([0.0, 0.0, 0.1, 0.2], dtype=np.float32))


if __name__ == "__main__":
    main()
