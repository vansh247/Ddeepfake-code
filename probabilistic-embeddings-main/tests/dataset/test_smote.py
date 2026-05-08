from collections import Counter
from unittest import TestCase, main

import torch

from probabilistic_embeddings.dataset.transform import SmoteDataset


class ToyClassificationDataset(torch.utils.data.Dataset):
    classification = True
    openset = True
    sample_format = "image"
    has_quality = False

    def __init__(self):
        self._labels = [0, 0, 0, 1]

    @property
    def labels(self):
        return self._labels

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, index):
        value = float(index)
        return torch.full((1, 2, 2), value), self._labels[index]


class TestSmoteDataset(TestCase):
    def test_balances_minority_class(self):
        dataset = SmoteDataset(ToyClassificationDataset())
        counts = Counter(dataset.labels)
        self.assertEqual(counts[0], counts[1])
        self.assertEqual(len(dataset), 6)

    def test_synthetic_item_keeps_class_label(self):
        dataset = SmoteDataset(ToyClassificationDataset())
        sample, label = dataset[4]
        self.assertEqual(label, 1)
        self.assertTrue(torch.is_tensor(sample))
        self.assertEqual(tuple(sample.shape), (1, 2, 2))


if __name__ == "__main__":
    main()
