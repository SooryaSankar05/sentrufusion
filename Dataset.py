"""Dataset loader for PixWise anti-spoofing training."""

import numpy as np
import pandas as pd
from PIL import Image


class PixWiseDataset:
    """Load image, mask, and label tuples from a CSV manifest."""

    def __init__(self, csvfile, map_size=14, smoothing=True, transform=None):
        self.data = pd.read_csv(csvfile)
        self.transform = transform
        self.map_size = map_size
        self.label_weight = 0.99 if smoothing else 1.0

    def dataset(self):
        """Build a list of [image, mask, label] samples."""
        images = []
        labels = []
        masks = []

        for index in self.data.index:
            img_name = self.data.iloc[index]["name"]
            try:
                img = Image.open(img_name)
            except OSError as exc:
                raise OSError(f"Could not open image: {img_name}") from exc

            label = self.data.iloc[index]["label"]
            if label == 0:
                mask = (
                    np.ones((1, self.map_size, self.map_size), dtype=np.float32)
                    * (1 - self.label_weight)
                )
            else:
                mask = (
                    np.ones((1, self.map_size, self.map_size), dtype=np.float32)
                    * self.label_weight
                )

            if self.transform:
                img = self.transform(img)

            images.append(img)
            labels.append(label)
            masks.append(mask)

        labels = np.array(labels, dtype=np.float32)
        return [[images[i], masks[i], labels[i]] for i in range(len(images))]
