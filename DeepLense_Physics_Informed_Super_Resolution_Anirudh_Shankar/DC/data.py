import os

import numpy as np
import torch


def _minmax_normalize(image: torch.Tensor) -> torch.Tensor:
    """Normalize tensor values to [0, 1], returning zeros if constant."""
    image_min = torch.min(image)
    image_range = torch.max(image) - image_min
    if image_range > 0:
        return (image - image_min) / image_range
    return torch.zeros_like(image)


class LensingDataset(torch.utils.data.Dataset):
    def __init__(self, directory, classes, num_samples, aux='_sim_'):
        """
        The dataset class

        :param directory: Path to the dataset directory
        :param classes: List of lensing image classes
        :param num_samples: Number of images in the dataset
        :param aux: Used to indicate whether the dataset contains image sumulations ('_sim_') or deflection angles ('_alpha_')
        """
        super(LensingDataset, self).__init__()
        if not classes:
            raise ValueError("classes must be a non-empty sequence of class names.")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self.directory = directory
        self.classes = list(classes)
        self.num_samples = num_samples
        self.aux = aux
        self.class_labels = {'no_sub':0, 'axion':1, 'cdm':2, 'no_sub_HR':0, 'axion_HR':1, 'cdm_HR':2}
        unknown_classes = [cls for cls in self.classes if cls not in self.class_labels]
        if unknown_classes:
            raise ValueError(f"Unknown classes: {unknown_classes}")
    def __len__(self):
        """
        :return: Returns the length of the dataset
        """
        return self.num_samples*len(self.classes)
    
    def __getitem__(self, index):
        """
        Supplies LR images

        :param index: Index in the dataset to look for
        :return: LR image, min-max normalized
        """
        if index < 0 or index >= len(self):
            raise IndexError(f"Index {index} out of range for dataset of length {len(self)}")
        selected_class = self.classes[index//self.num_samples]
        class_index = index%self.num_samples
        sample_path = os.path.join(
            self.directory, selected_class, f"{selected_class}{self.aux}{class_index}.npy"
        )
        image = torch.tensor(np.array([np.load(sample_path)]))
        image = _minmax_normalize(image)
        return image, self.class_labels[selected_class]