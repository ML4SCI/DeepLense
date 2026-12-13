"""Small helpers for device-independent checkpoint loading and class labels."""

import os

import numpy as np
import torch


def load_model_checkpoint(model, log_dir, current_time, device):
    """Load the saved model weights, mapping tensors to the requested device."""
    checkpoint_path = os.path.join(log_dir, current_time, 'best-model-parameters.pt')
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)


def labels_to_one_hot(labels, num_classes):
    """Convert integer class labels to a one-hot matrix."""
    labels = np.asarray(labels)
    one_hot = np.zeros((labels.shape[0], num_classes), dtype=int)
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot


def class_indices(num_classes):
    """Return the class indices in the order expected by evaluation metrics."""
    return list(range(num_classes))
