"""Image-reconstruction methods under test.

A method maps a batch of observations (N, H, W) to a batch of images it will be judged on.
`input_grid` says which observation it consumes:
    "lr" -> noisy LR images (native, bicubic, any SR network)
    "hr" -> noisy HR images of the same exposure (oracle upper bound, not a real method)
`output_grid` says which grid the output lives on ("lr" or "hr"); the detector uses the
matching arc mask and coordinates.

Plugging in a trained SR model (fGAN, diffusion, ...): write a small python file exposing
`build_method() -> Method` (see examples/torch_sr_adapter.py) and pass it with
`--method path/to/file.py`.
"""
from __future__ import annotations

import importlib.util
from typing import Callable

import numpy as np
from skimage.transform import resize


class Method:
    name: str = "method"
    input_grid: str = "lr"
    output_grid: str = "hr"

    def __call__(self, batch: np.ndarray) -> np.ndarray:  # (N,H,W) -> (N,H',W')
        raise NotImplementedError


class Native(Method):
    """No reconstruction: detect directly on the LR pixels."""
    name, input_grid, output_grid = "native_lr", "lr", "lr"

    def __call__(self, batch):
        return batch


class Bicubic(Method):
    name, input_grid, output_grid = "bicubic", "lr", "hr"

    def __init__(self, factor: int):
        self.factor = factor

    def __call__(self, batch):
        n, h, w = batch.shape
        out = (h * self.factor, w * self.factor)
        return np.stack([resize(b, out, order=3, mode="reflect", anti_aliasing=False, preserve_range=True)
                         for b in batch])


class HROracle(Method):
    """Same exposure taken with HR pixels. Upper bound for what any SR method could reach."""
    name, input_grid, output_grid = "hr_oracle", "hr", "hr"

    def __call__(self, batch):
        return batch


class CallableSR(Method):
    """Wrap any function f(lr_batch: (N,h,w) float array) -> (N,H,W) on the HR grid."""

    def __init__(self, fn: Callable[[np.ndarray], np.ndarray], name: str, batch_size: int = 64):
        self.fn, self.name, self.batch_size = fn, name, batch_size
        self.input_grid, self.output_grid = "lr", "hr"

    def __call__(self, batch):
        outs = [np.asarray(self.fn(batch[i:i + self.batch_size])) for i in range(0, len(batch), self.batch_size)]
        return np.concatenate(outs, axis=0)


def load_method_file(path: str) -> Method:
    spec = importlib.util.spec_from_file_location("user_method", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.build_method()
    if not isinstance(m, Method):
        raise TypeError(f"{path}: build_method() must return a subhalo_bench.methods.Method")
    return m
