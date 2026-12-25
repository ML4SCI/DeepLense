import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import experiments.classification.random_features as rf
from ssl_components.model import LensModel


def test_load_frozen_encoder_loads_standard_patch16_pretrained_checkpoint(tmp_path):
    """Pretraining saves LensModel(64, 16, 1); random_features must load it without size mismatch."""
    pretrained = LensModel(64, 16, 1)
    ckpt_path = tmp_path / "lens_model_i_ssl.pt"
    torch.save(pretrained.state_dict(), ckpt_path)

    encoder = rf.load_frozen_encoder(ckpt_path, torch.device("cpu"))

    assert encoder.patch_embed.patch_size == 16
    assert encoder.pos_embed.shape == (1, 16, 768)
    tokens, projected = encoder(torch.randn(2, 1, 64, 64))
    assert tokens.shape == (2, 16, 768)
    assert projected.shape == (2, 16, 768)


def test_load_frozen_encoder_fallback_uses_patch16_when_checkpoint_missing(tmp_path):
    """When no checkpoint exists, fallback encoder should match pretraining's (1, 16, 768) layout."""
    missing_ckpt = tmp_path / "missing.pt"
    encoder = rf.load_frozen_encoder(missing_ckpt, torch.device("cpu"))

    assert encoder.patch_embed.patch_size == 16
    assert encoder.pos_embed.shape == (1, 16, 768)


def test_dataset_resizes_non_64x64_images_to_model_input_shape(tmp_path):
    """Non-64x64 Model_III images must be resized to (1, 64, 64) like sibling baselines."""
    class_dir = tmp_path / "Model_III" / "train" / "cdm"
    class_dir.mkdir(parents=True)
    np.save(class_dir / "sample_150.npy", np.random.rand(150, 150).astype(np.float32) + 0.1)

    dataset = rf.LensClassificationDataset(root=str(tmp_path), split="train")
    image, label = dataset[0]

    assert image.shape == (1, 64, 64)
    assert label.dtype == torch.long

    encoder = rf.load_frozen_encoder(tmp_path / "missing.pt", torch.device("cpu"))
    classifier = rf.RandomEncoderClassifier(encoder=encoder, embed_dim=768, num_classes=3)
    logits = classifier(image.unsqueeze(0))
    assert logits.shape == (1, 3)


def test_preprocess_lens_image_matches_input_device(monkeypatch):
    """Preprocess Sobel kernels must be created on log_contrast.device."""
    captured_devices = []
    orig_tensor = torch.tensor

    def spy_tensor(data, *args, **kwargs):
        captured_devices.append(kwargs.get("device"))
        return orig_tensor(data, *args, **kwargs)

    monkeypatch.setattr(rf.torch, "tensor", spy_tensor)

    x = torch.rand(1, 16, 16, dtype=torch.float32)
    out = rf.preprocess_lens_image(x)

    assert out.shape == x.shape
    assert len(captured_devices) == 2
    assert all(dev == x.device for dev in captured_devices)


def test_load_frozen_encoder_preserves_legacy_patch4_and_wrapped_checkpoints(tmp_path):
    """Legacy patch_size=4 or wrapped {'model_state_dict': ...} checkpoints still load."""
    legacy = LensModel(64, 4, 1)
    ckpt_path = tmp_path / "legacy_patch4.pt"
    torch.save({"model_state_dict": legacy.state_dict()}, ckpt_path)

    encoder = rf.load_frozen_encoder(ckpt_path, torch.device("cpu"))
    assert encoder.patch_embed.patch_size == 4
    assert encoder.pos_embed.shape == (1, 256, 768)


def test_load_frozen_encoder_rejects_invalid_patch_size(tmp_path):
    with pytest.raises(ValueError, match="patch_size"):
        rf.load_frozen_encoder(tmp_path / "missing.pt", torch.device("cpu"), patch_size=12)
    with pytest.raises(ValueError, match="patch_size"):
        rf.load_frozen_encoder(tmp_path / "missing.pt", torch.device("cpu"), patch_size=0)


def test_dataset_handles_multichannel_object_arrays_and_rejects_1d(tmp_path):
    class_dir = tmp_path / "Model_III" / "train" / "axion"
    class_dir.mkdir(parents=True)
    # 3-channel non-64x64 sample
    np.save(class_dir / "multi.npy", np.random.rand(3, 80, 80).astype(np.float32) + 0.1)
    # 1D malformed sample
    bad_dir = tmp_path / "Model_III" / "val" / "axion"
    bad_dir.mkdir(parents=True)
    np.save(bad_dir / "bad.npy", np.array([1.0, 2.0, 3.0], dtype=np.float32))

    train_ds = rf.LensClassificationDataset(root=str(tmp_path), split="train")
    img, _ = train_ds[0]
    assert img.shape == (1, 64, 64)

    val_ds = rf.LensClassificationDataset(
        root=str(tmp_path), split="val", class_to_idx=train_ds.class_to_idx
    )
    with pytest.raises(ValueError, match="2D image"):
        _ = val_ds[0]


def test_end_to_end_random_features_train_and_validate_step(tmp_path):
    """Verify full build_dataloaders -> RandomEncoderClassifier -> train/validate on synthetic data."""
    pretrained = LensModel(64, 16, 1)
    ckpt_path = tmp_path / "lens_model_i_ssl.pt"
    torch.save(pretrained.state_dict(), ckpt_path)

    for split in ("train", "val"):
        for cls_name in ("axion", "cdm"):
            d = tmp_path / "Model_III" / split / cls_name
            d.mkdir(parents=True)
            for idx in range(2):
                np.save(d / f"{idx}.npy", np.random.rand(96, 96).astype(np.float32) + 0.1)

    train_loader, val_loader, class_to_idx = rf.build_dataloaders(
        root=str(tmp_path), batch_size=2, num_workers=0
    )
    encoder = rf.load_frozen_encoder(ckpt_path, torch.device("cpu"))
    embed_dim = rf.infer_encoder_embed_dim(encoder)
    model = rf.RandomEncoderClassifier(encoder=encoder, embed_dim=embed_dim, num_classes=len(class_to_idx))

    criterion = torch.nn.CrossEntropyLoss()
    optimiser = torch.optim.AdamW(model.classifier.parameters(), lr=1e-3)

    tr_loss, tr_acc = rf.train_one_epoch(model, train_loader, criterion, optimiser, torch.device("cpu"))
    va_loss, va_acc = rf.validate(model, val_loader, criterion, torch.device("cpu"))

    assert np.isfinite(tr_loss)
    assert np.isfinite(va_loss)
    assert 0.0 <= tr_acc <= 1.0
    assert 0.0 <= va_acc <= 1.0

