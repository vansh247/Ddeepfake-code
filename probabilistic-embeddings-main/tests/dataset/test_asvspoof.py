import os
import tempfile
from unittest import TestCase, main

import numpy as np
import soundfile as sf
from PIL import Image

from probabilistic_embeddings.dataset import ASVSpoofDataset


class TestASVSpoofDataset(TestCase):
    def _write_flac(self, root, stem, frequency):
        sample_rate = 16000
        times = np.arange(sample_rate // 4, dtype=np.float32) / sample_rate
        waveform = 0.1 * np.sin(2 * np.pi * frequency * times)
        sf.write(os.path.join(root, "flac", stem + ".flac"), waveform, sample_rate)

    def test_unlabeled_protocol(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "flac"))
            self._write_flac(root, "DF_E_0001", 220)
            self._write_flac(root, "DF_E_0002", 440)
            protocol = os.path.join(root, "ASVspoof2021.DF.cm.eval.trl.txt")
            with open(protocol, "w") as fp:
                fp.write("DF_E_0001\nDF_E_0002\n")

            dataset = ASVSpoofDataset(root)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset.num_classes, 2)
            image, label = dataset[0]
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(label, 0)

    def test_labeled_protocol(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "flac"))
            self._write_flac(root, "DF_T_0001", 330)
            self._write_flac(root, "DF_T_0002", 550)
            protocol = os.path.join(root, "ASVspoof2021.DF.cm.train.trn.txt")
            with open(protocol, "w") as fp:
                fp.write("spk1 DF_T_0001 - - bonafide\n")
                fp.write("spk2 DF_T_0002 - - spoof\n")

            dataset = ASVSpoofDataset(root)
            self.assertEqual(dataset.labels.tolist(), [0, 1])
            image, label = dataset[1]
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(label, 1)

    def test_preprocessed_spectrogram_protocol(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "spectrogram"))
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(os.path.join(root, "spectrogram", "DF_P_0001.png"))
            Image.new("RGB", (8, 8), color=(30, 20, 10)).save(os.path.join(root, "spectrogram", "DF_P_0002.png"))
            protocol = os.path.join(root, "ASVspoof2021.DF.cm.train.trn.txt")
            with open(protocol, "w") as fp:
                fp.write("spk1 DF_P_0001 - - bonafide\n")
                fp.write("spk2 DF_P_0002 - - spoof\n")

            dataset = ASVSpoofDataset(root)
            self.assertEqual(dataset.labels.tolist(), [0, 1])
            image, label = dataset[0]
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (8, 8))
            self.assertEqual(label, 0)


if __name__ == "__main__":
    main()
