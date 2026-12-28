
import os
from os import listdir
from os.path import isdir, isfile, join

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


def _prepare_uint8_image(raw: np.ndarray, image_path: str) -> np.ndarray:
    """Validate shape and rescale an image array safely into [0, 255] uint8."""
    array = np.asarray(raw, dtype=np.float32)
    if array.ndim == 3:
        if array.shape[0] == 1:
            array = array[0]
        elif array.shape[-1] == 1:
            array = array[:, :, 0]
        elif array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
            array = np.transpose(array[:3], (1, 2, 0))
        elif array.shape[-1] >= 3:
            array = array[:, :, :3]
        else:
            array = array[0]
    elif array.ndim != 2:
        raise ValueError(
            f"Expected a 2D or 3D image array at {image_path}, got shape {array.shape}."
        )

    img_min = float(array.min())
    img_max = float(array.max())
    if img_min < 0.0:
        span = img_max - img_min
        scaled = ((array - img_min) / span) * 255.0 if span > 0.0 else np.zeros_like(array)
    elif img_max > 0.0:
        scaled = (array / img_max) * 255.0
    else:
        scaled = np.zeros_like(array)

    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


class CustomDataset(Dataset):

    def __init__(self, root_dir, mode, transform=None):
        if mode not in ("train", "test"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'train' or 'test'.")

        split_name = "train" if mode == "train" else "val"
        self.root_dir = join(os.fspath(root_dir), split_name)
        if not isdir(self.root_dir):
            raise FileNotFoundError(f"Split directory not found: {self.root_dir}")

        self.transform = transform
        classes = sorted(
            entry for entry in listdir(self.root_dir) if isdir(join(self.root_dir, entry))
        )
        if not classes:
            raise ValueError(f"No class subdirectories found in {self.root_dir}")

        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        self.imagefilename = []
        self.labels = []

        for cls_name in classes:
            cls_dir = join(self.root_dir, cls_name)
            for filename in sorted(listdir(cls_dir)):
                file_path = join(cls_dir, filename)
                if isfile(file_path):
                    self.imagefilename.append(file_path)
                    self.labels.append(self.class_to_idx[cls_name])

        if not self.imagefilename:
            raise ValueError(f"No image files found in {self.root_dir}")

    def __getitem__(self, index):
        image_path, label = self.imagefilename[index], self.labels[index]

        image = np.load(image_path, allow_pickle=True)
        if isinstance(image, np.ndarray) and image.dtype == object:
            image = image[0]

        uint8_image = _prepare_uint8_image(image, image_path)
        pil_image = Image.fromarray(uint8_image).convert("RGB")
        if self.transform is not None:
            pil_image = self.transform(pil_image)
        return pil_image, label

    def __len__(self):
        return len(self.labels)