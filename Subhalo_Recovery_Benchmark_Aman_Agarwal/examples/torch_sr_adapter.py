"""Template: benchmark a trained PyTorch super-resolution model (fGAN, diffusion, RCAN, ...).

Usage:
    python run_benchmark.py --method examples/torch_sr_adapter.py --out results/

Edit the three marked spots. Everything else (null calibration, fixed FPR, maps) is handled
by the benchmark. Requirements on your model:
  * input  (N, 1, h, w) LR image, output (N, 1, h*factor, w*factor) on the HR grid
  * use the SAME normalisation the model was trained with (below: per-image min-max, as in
    most DeepLense SR notebooks). The benchmark works in physical flux units, so the output
    is mapped back with the input's scale; a model that changes total flux is fine — the
    null calibration absorbs any systematic bias.
  * stochastic samplers (diffusion): fix the seed inside `sr` or average several samples;
    sampling noise counts as noise and is (correctly) penalised at fixed FPR.
"""
import numpy as np

from subhalo_bench.methods import CallableSR

CHECKPOINT = "path/to/model.pt"     # <-- 1. your weights
NAME = "my_sr_model"                # <-- 2. label used in plots
DEVICE = "cuda"


def build_model():                  # <-- 3. construct your architecture
    raise NotImplementedError("import and instantiate your SR network here")


def build_method():
    import torch

    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.to(DEVICE).eval()

    @torch.no_grad()
    def sr(lr: np.ndarray) -> np.ndarray:
        lo = lr.min(axis=(1, 2), keepdims=True)
        hi = lr.max(axis=(1, 2), keepdims=True)
        x = (lr - lo) / (hi - lo + 1e-12)
        y = model(torch.from_numpy(x[:, None].astype(np.float32)).to(DEVICE))
        return y[:, 0].float().cpu().numpy() * (hi - lo) + lo

    return CallableSR(sr, name=NAME, batch_size=64)
