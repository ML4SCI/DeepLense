from fastai.data.core import Datasets
import torch
import numpy as np

class RegressionNumpyArrayDataset(Datasets):
  def __init__(self,x,y,indexes=None,x_transforms_func = None):

    if indexes is None:
      self.x = x
      self.y = y
    else:
      self.x = x[indexes]
      self.y = y[indexes]

    self.x_transforms = x_transforms_func


  def __len__(self):
    return self.x.shape[0]

  def __getitem__(self, idx):
    image, label = self.x[idx], self.y[idx]

    image_array = np.asarray(image, dtype=np.float32)
    img_min = float(image_array.min())
    img_range = float(image_array.max()) - img_min
    if img_range > 0.0:
      image = torch.tensor((image_array - img_min) / img_range, dtype=torch.float32)
    else:
      image = torch.zeros_like(torch.from_numpy(image_array), dtype=torch.float32)

    label_array = np.asarray(label, dtype=np.float32)
    if np.any(label_array <= 0):
      raise ValueError(f"Expected strictly positive regression labels for log10 scaling, got {label_array}.")
    label = torch.tensor(np.log10(label_array), dtype=torch.float32)

    if self.x_transforms is not None:
      image = self.x_transforms(image)


    return image, label
