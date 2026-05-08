from collections import defaultdict

import numpy as np
import torch

from ..common import DatasetWrapper


class SmoteDataset(DatasetWrapper):
    """Training-only dataset wrapper with SMOTE-style minority oversampling.

    New samples are created on-the-fly by interpolating two samples from the
    same minority class. The wrapper expands each class to the majority-class
    count while keeping original samples intact.
    """

    def __init__(self, dataset):
        super().__init__(dataset)
        if not dataset.classification:
            raise ValueError("SMOTE requires a classification dataset.")
        self._labels = np.asarray(dataset.labels, dtype=np.int64)
        self._by_label = defaultdict(list)
        for index, label in enumerate(self._labels.tolist()):
            self._by_label[label].append(index)

        counts = {label: len(indices) for label, indices in self._by_label.items()}
        self._base_length = len(dataset)
        self._synthetic = []
        if counts:
            target_count = max(counts.values())
            for label, indices in self._by_label.items():
                num_to_add = target_count - len(indices)
                for offset in range(num_to_add):
                    anchor = indices[offset % len(indices)]
                    partner = indices[(offset + 1) % len(indices)] if len(indices) > 1 else indices[0]
                    self._synthetic.append((label, anchor, partner))

        self._resampled_labels = np.concatenate([
            self._labels,
            np.asarray([label for label, _, _ in self._synthetic], dtype=np.int64)
        ])

    @property
    def labels(self):
        return self._resampled_labels

    def __len__(self):
        return self._base_length + len(self._synthetic)

    def __getitem__(self, index):
        if index < self._base_length:
            return self.dataset[index]

        label, anchor_index, partner_index = self._synthetic[index - self._base_length]
        anchor = self.dataset[anchor_index]
        partner = self.dataset[partner_index]
        mixed_sample = self._mix(anchor[0], partner[0])
        return (mixed_sample, int(label)) + anchor[2:]

    def _mix(self, anchor, partner):
        if not torch.is_tensor(anchor) or not torch.is_tensor(partner):
            raise TypeError("SMOTE wrapper expects transformed tensor samples.")
        weight = torch.rand(1, device=anchor.device, dtype=anchor.dtype).item()
        return anchor * weight + partner * (1 - weight)
