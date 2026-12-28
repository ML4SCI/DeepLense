import torch
import numpy as np
import torchvision
import sys
import argparse
from pathlib import Path

# The model module lives in a sibling folder, so make it importable
# no matter which directory the script is launched from.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODELS_DIR = str(_PROJECT_ROOT / "models")
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

from model import NanoDiT
from ema_pytorch import EMA
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchmetrics.image import FrechetInceptionDistance

torch.manual_seed(666)
torch.cuda.manual_seed(666)
torch.cuda.manual_seed_all(666)
torch.set_float32_matmul_precision('high')

NUM_CLASSES = 3
IMG_SIZE = 64
IMG_CHANNELS = 1
LATENT_DIM = 512
PATCH_SIZE = 2
MODEL_DEPTH = 6
MODEL_HEADS = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model(checkpoint_path, compile=False):
    model = NanoDiT(
        input_size=IMG_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=IMG_CHANNELS,
        hidden_size=LATENT_DIM,
        depth=MODEL_DEPTH,
        num_heads=MODEL_HEADS,
        num_classes=NUM_CLASSES,
        timestep_freq_scale=1000,
    ).to(DEVICE)
    
    ema = EMA(model, include_online_model=False)
    
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    ema.load_state_dict(checkpoint['ema_state_dict'])
    
    ema.copy_params_from_ema_to_model()
    model.eval()
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(f"Device: {DEVICE}")
    # if compile:
    #     print("Compiling model for performance...")
    # model = torch.compile(mode='max-autotune')
    
    return model

@torch.inference_mode()
def generate_image(model, target_class, ode_steps=100, cfg_scale=3.0, num_samples=1, save_path=None):
    model.eval()
    null_token_id = NUM_CLASSES
    
    z = torch.randn((num_samples, IMG_CHANNELS, IMG_SIZE, IMG_SIZE), device=DEVICE)
    
    conditional_labels = torch.tensor([target_class] * num_samples, device=DEVICE).long()
    
    using_cfg = cfg_scale >= 1.0
    y = conditional_labels
    if using_cfg:
        y_null = torch.tensor([null_token_id] * num_samples, device=DEVICE)
        y = torch.cat([y, y_null], 0)
    
    dt = 1.0 / ode_steps
    dt = torch.tensor([dt] * num_samples).to(z.device).view([num_samples, *([1] * len(z.shape[1:]))])
    
    for i in range(ode_steps, 0, -1):
        z_final = torch.cat([z, z], 0) if using_cfg else z
        t = i / ode_steps
        t = torch.tensor([t] * z_final.shape[0]).to(z_final.device, dtype=z_final.dtype)
        predicted_velocity = model(z_final, t, y)
        if using_cfg:
            pred_cond, pred_uncond = predicted_velocity.chunk(2, dim=0)
            predicted_velocity = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
        z = (z - dt * predicted_velocity).to(z.dtype)
    
    images = (z + 1) / 2.0
    images = torch.clamp(images, 0.0, 1.0)
    
    return images


def prepare_fid_image(img, source=""):
    """Convert a loaded .npy array to a float (3, H, W) tensor with values in [0, 1].

    Accepts (H, W), (1, H, W), (H, W, 1), (1, 1, H, W) and 3-channel variants, and
    maps pixels stored in [-1, 1] or [0, 255] to [0, 1].
    """
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.integer):
        img = img.astype(np.float32)
    img = torch.from_numpy(np.ascontiguousarray(img)).float()

    # Drop leading singleton axes (e.g. a batch axis) until the image is 2-D or 3-D.
    while img.ndim > 3 and img.shape[0] == 1:
        img = img[0]
    if img.ndim == 2:  # (H, W)
        img = img.unsqueeze(0)
    elif img.ndim == 3:
        if img.shape[0] in (1, 3):  # (C, H, W)
            pass
        elif img.shape[-1] in (1, 3):  # (H, W, C)
            img = img.permute(2, 0, 1)
        else:
            raise ValueError(f"{source}: cannot interpret array of shape {tuple(img.shape)} as an image")
    else:
        raise ValueError(f"{source}: cannot interpret array of shape {tuple(img.shape)} as an image")

    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)

    if not torch.isfinite(img).all():
        raise ValueError(f"{source}: image contains NaN or infinite values")

    # Normalize the pixel range to [0, 1].
    lo, hi = img.min().item(), img.max().item()
    if lo >= 0.0 and hi <= 1.0:
        pass
    elif lo >= -1.0 and hi <= 1.0:
        img = (img + 1.0) / 2.0
    elif lo >= 0.0 and hi <= 255.0:
        img = img / 255.0
    else:
        raise ValueError(f"{source}: pixel values in [{lo:.4f}, {hi:.4f}] are outside the supported ranges [0, 1], [-1, 1] and [0, 255]")
    return img.clamp(0.0, 1.0)


def calculate_fid_from_npy_dirs(real_dir, generated_dir, device="cuda"):
    fid = FrechetInceptionDistance().to(device)
    
    for d in (real_dir, generated_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Directory not found: {d}")
    real_files = sorted(f for f in os.listdir(real_dir) if f.endswith('.npy'))
    generated_files = sorted(f for f in os.listdir(generated_dir) if f.endswith('.npy'))
    
    print(f"Found {len(real_files)} real images and {len(generated_files)} generated images")
    if len(real_files) < 2 or len(generated_files) < 2:
        raise ValueError(
            f"FID needs at least 2 .npy files in each directory, found {len(real_files)} in {real_dir} "
            f"and {len(generated_files)} in {generated_dir}"
        )
    
    def process_npy_batch(file_paths, base_dir):
        images = []
        for file_path in file_paths:
            path = os.path.join(base_dir, file_path)
            img = prepare_fid_image(np.load(path), source=path)  # (3, 64, 64), values in [0, 1]
            images.append(img)
            
        return torch.stack(images)
    
    batch_size = 50
    
    # Process real images
    print("Processing real images...")
    for i in tqdm(range(0, len(real_files), batch_size)):
        batch_files = real_files[i:i+batch_size]
        real_batch = process_npy_batch(batch_files, real_dir).to(device)
        # Convert to uint8 [0, 255] as expected by FID
        real_batch = (real_batch * 255).to(torch.uint8)
        fid.update(real_batch, real=True)
    
    # Process generated images
    print("Processing generated images...")
    for i in tqdm(range(0, len(generated_files), batch_size)):
        batch_files = generated_files[i:i+batch_size]
        generated_batch = process_npy_batch(batch_files, generated_dir).to(device)
        generated_batch = (generated_batch * 255).to(torch.uint8)
        fid.update(generated_batch, real=False)
    
    # Compute FID
    fid_score = fid.compute()
    
    return fid_score


def parse_args():
    parser = argparse.ArgumentParser(description="Generate samples from a trained NanoDiT checkpoint and compute FID.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to the diffusion checkpoint (.pt) saved by train/train_diffusion.py.",
    )
    parser.add_argument(
        "--real-dir",
        default="real_npy",
        help="Directory with per-class subfolders of real .npy images (default: %(default)s).",
    )
    parser.add_argument(
        "--real-stacked-dir",
        default="real_npy_stacked",
        help="Directory with the real .npy images of all classes stacked together (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default="fid_runs",
        help="Parent directory for generated samples; each run writes to a new subdirectory (default: %(default)s).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=400,
        help="Number of samples to generate per class (default: %(default)s).",
    )
    parser.add_argument(
        "--ode-steps",
        type=int,
        default=100,
        help="Number of ODE steps used for sampling (default: %(default)s).",
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=3.0,
        help="Classifier-free guidance scale used for sampling (default: %(default)s).",
    )
    parser.add_argument(
        "--device",
        default=DEVICE,
        help='Torch device such as "cpu", "cuda" or "cuda:1" (default: %(default)s).',
    )
    return parser.parse_args()


def make_run_dir(output_dir):
    """Create a fresh subdirectory for this run so samples from earlier runs are never mixed in."""
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)
    index = 1
    while True:
        run_dir = base / f"run_{index:03d}"
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            index += 1


if __name__ == "__main__":
    args = parse_args()
    DEVICE = args.device

    real_dir = args.real_stacked_dir
    classes = ['axion', 'cdm', 'no_sub']
    for d in [real_dir] + [os.path.join(args.real_dir, c) for c in classes]:
        if not os.path.isdir(d):
            raise SystemExit(f"Real image directory not found: {d}")
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    model = load_model(args.checkpoint, compile=True)

    # Every run writes into its own directory, so stale samples from previous runs
    # (or from a run with a different --num-samples) cannot skew the FID score.
    run_dir = make_run_dir(args.output_dir)
    generated_dir = str(run_dir / "generated_npy_stacked")
    generated_class_dirs = {c: str(run_dir / "generated_npy" / c) for c in classes}
    os.makedirs(generated_dir, exist_ok=True)
    for c in classes:
        os.makedirs(generated_class_dirs[c], exist_ok=True)
    print(f"Saving generated samples to {run_dir}")

    for class_idx, class_name in enumerate(classes):
        for i in tqdm(range(args.num_samples), desc=f"Generating samples for {class_name}"):
            sample = generate_image(model, class_idx, ode_steps=args.ode_steps, cfg_scale=args.cfg_scale)
            # Keep the channel axis: (1, 1, H, W) -> (1, H, W)
            sample = sample[0].cpu().numpy()
            np.save(os.path.join(generated_class_dirs[class_name], f"{i}.npy"), sample)
            np.save(os.path.join(generated_dir, f"{class_idx * args.num_samples + i}.npy"), sample)

    fid_score = calculate_fid_from_npy_dirs(real_dir, generated_dir, device=DEVICE)
    print(f"Overall FID Score: {fid_score:.4f}")
    for class_name in classes:
        class_fid = calculate_fid_from_npy_dirs(
            os.path.join(args.real_dir, class_name), generated_class_dirs[class_name], device=DEVICE
        )
        print(f"FID Score for {class_name}: {class_fid:.4f}")
