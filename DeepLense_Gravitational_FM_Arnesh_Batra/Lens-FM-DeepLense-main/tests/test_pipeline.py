"""End-to-end CPU runs of every command on a tiny synthetic dataset."""

import csv
import importlib
import json
from collections import deque

import numpy as np
import pytest
import torch

from lens_lejepa.config import FinetuneConfig, PretrainConfig, load_config
from lens_lejepa.engine import evaluate, finetune, pretrain
from lens_lejepa.ssl import LensLeJEPAObjective, ObjectiveConfig, SIGReg
from lens_lejepa.models import LeJEPAProjector, build_vit


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("method: lejepa\nobjective:\n  d4_weight: 0.3\n")
    config = load_config(PretrainConfig, path, ["epochs=3", "objective.rings=4"])
    assert config.epochs == 3 and config.objective.rings == 4 and config.objective.d4_weight == 0.3
    assert config.objective.use_lens_priors is False  # the control never uses the priors
    assert load_config(FinetuneConfig, None, ["shots=null", "rank_schedule=[8,16]"]).rank_schedule == [8, 16]
    with pytest.raises(ValueError):
        load_config(FinetuneConfig, None, ["not_a_field=1"])


def test_sigreg_is_reproducible_and_detects_non_gaussian():
    torch.manual_seed(0)
    gaussian = torch.randn(512, 32)
    a, b = SIGReg(64), SIGReg(64)
    assert torch.equal(a(gaussian), b(gaussian))
    assert SIGReg(64)(torch.zeros(512, 32) + 3.0) > 10 * SIGReg(64)(gaussian)


@pytest.mark.parametrize("use_priors", [True, False])
def test_objective_backpropagates(use_priors):
    vit = build_vit("vit_tiny", 32, 16)
    projector = LeJEPAProjector(vit.embed_dim, 16)
    objective = LensLeJEPAObjective(ObjectiveConfig(use_lens_priors=use_priors, sigreg_slices=16), patch_size=16)
    loss, parts = objective(vit, projector, torch.rand(8, 1, 32, 32))
    loss.backward()
    assert torch.isfinite(loss)
    assert (parts["d4"] > 0) == use_priors
    assert vit.patch_embed.proj.weight.grad is not None


def _pretrain_config(root, out, method="lens_lejepa", encoder="vit_tiny"):
    return PretrainConfig(
        method=method, data_root=str(root.parent), dataset=root.name, image_size=32, encoder=encoder,
        projector_dim=16, epochs=2, batch_size=12, warmup_epochs=1, workers=0, device="cpu",
        output_dir=str(out), run_name="t", collapse_patience=100,
        objective={"sigreg_slices": 16}, masked={"predictor_dim": 48, "predictor_depth": 1, "npred": 1, "pred_scale": [0.25, 0.25]},
    )


@pytest.mark.parametrize("method,encoder", [("ijepa", "vit_tiny"), ("lens_jepa", "lens_jepa"), ("lens_jepa_sym", "lens_jepa"), ("lens_jepa_focus", "lens_jepa")])
def test_masked_reference_pretraining(fake_root, tmp_path, method, encoder):
    run = pretrain(_pretrain_config(fake_root, tmp_path, method, encoder))
    state = torch.load(run / "last_pretrain.pt", weights_only=False)
    assert state["epoch"] == 2 and "teacher" in state
    config = _pretrain_config(fake_root, tmp_path, method, encoder)
    config.epochs = 3
    assert torch.load(pretrain(config, resume=run / "last_pretrain.pt") / "last_pretrain.pt", weights_only=False)["epoch"] == 3


def test_pretrain_and_resume(fake_root, tmp_path):
    run = pretrain(_pretrain_config(fake_root, tmp_path))
    state = torch.load(run / "last_pretrain.pt", weights_only=False)
    assert state["epoch"] == 2
    config = _pretrain_config(fake_root, tmp_path)
    config.epochs = 3
    run = pretrain(config, resume=run / "last_pretrain.pt")
    assert torch.load(run / "last_pretrain.pt", weights_only=False)["epoch"] == 3
    assert (run / "pretrain_metrics.csv").read_text().count("\n") == 4


def _make_dataset(root, count: int):
    rng = np.random.RandomState(0)
    data = root / "synth"
    for idx, name in enumerate(("axion", "cdm", "no_sub")):
        (data / name).mkdir(parents=True, exist_ok=True)
        n_cls = count // 3 + (1 if idx < count % 3 else 0)
        for i in range(n_cls):
            np.save(data / name / f"{i}.npy", rng.rand(64, 64).astype(np.float32))
    return data


def _default_threshold_config(data_dir, out_dir, batch_size: int, epochs: int = 3, method: str = "lens_lejepa", max_steps: int | None = None):
    return PretrainConfig(
        method=method, data_root=str(data_dir.parent), dataset=data_dir.name, image_size=32,
        encoder="vit_tiny", projector_dim=16, epochs=epochs, batch_size=batch_size,
        warmup_epochs=1, workers=0, device="cpu", output_dir=str(out_dir), run_name="t",
        max_steps_per_epoch=max_steps, objective={"sigreg_slices": 16},
        masked={"predictor_dim": 48, "predictor_depth": 1, "npred": 1, "pred_scale": [0.25, 0.25]},
    )


@pytest.mark.parametrize("batch_size,last_batch", [(115, 5), (114, 6), (119, 1)])
def test_small_final_batch_does_not_falsely_reject(tmp_path, batch_size, last_batch):
    data_dir = _make_dataset(tmp_path, 120)
    run = pretrain(_default_threshold_config(data_dir, tmp_path / "out", batch_size=batch_size, epochs=3))
    assert (run / "last_pretrain.pt").exists()
    with (run / "pretrain_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    for row in rows:
        assert float(row["feature_std"]) > 0.02
        assert float(row["effective_rank_fraction"]) > 0.04


def test_full_final_batch_diagnostics_match_single_batch():
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    from lens_lejepa.ssl import pretraining_diagnostics

    g = torch.Generator().manual_seed(0)
    first = torch.randn(64, 4, 192, generator=g)
    last = torch.randn(128, 4, 192, generator=g)
    window: deque[torch.Tensor] = deque()
    count = pretrain_mod._push_recent(window, first, 0)
    count = pretrain_mod._push_recent(window, last, count)
    assert count == 128 and len(window) == 1
    assert pretrain_mod._window_diagnostics(window) == pretraining_diagnostics(last)


@pytest.mark.parametrize("batch_size", [8, 16, 32])
def test_multiple_small_batches_combine_recent_window(batch_size):
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    from lens_lejepa.ssl import pretraining_diagnostics

    g = torch.Generator().manual_seed(1)
    batches = [torch.randn(batch_size, 4, 192, generator=g) for _ in range((160 // batch_size) + 1)]
    batches.append(torch.randn(5, 4, 192, generator=g))
    window: deque[torch.Tensor] = deque()
    count = 0
    for batch in batches:
        count = pretrain_mod._push_recent(window, batch, count)
    assert count == 128
    expected = pretraining_diagnostics(torch.cat(batches, dim=0)[-128:])
    actual = pretrain_mod._window_diagnostics(window)
    for key in expected:
        assert actual[key] == pytest.approx(expected[key], rel=1e-6, abs=1e-7)
    assert actual["effective_rank_fraction"] > 0.04


def test_genuine_collapse_still_rejected(tmp_path, monkeypatch):
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    orig_step = pretrain_mod._Setup.step

    def constant_step(self, batch, device):
        loss, parts = orig_step(self, batch, device)
        parts["canonical_tokens"] = torch.ones_like(parts["canonical_tokens"])
        return loss, parts

    monkeypatch.setattr(pretrain_mod._Setup, "step", constant_step)
    data_dir = _make_dataset(tmp_path, 120)
    with pytest.raises(RuntimeError, match="Representation collapsed for 3 epochs"):
        pretrain(_default_threshold_config(data_dir, tmp_path / "out", batch_size=115, epochs=4))


def test_collapse_counter_resets_after_recovery(tmp_path, monkeypatch):
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    orig_step = pretrain_mod._Setup.step
    call = 0

    def flaky_step(self, batch, device):
        nonlocal call
        call += 1
        epoch = (call - 1) // 2 + 1  # 2 batches per epoch (bs=115 on 120 images)
        loss, parts = orig_step(self, batch, device)
        if epoch in (1, 2, 4, 5):
            parts["canonical_tokens"] = torch.ones_like(parts["canonical_tokens"])
        return loss, parts

    monkeypatch.setattr(pretrain_mod._Setup, "step", flaky_step)
    data_dir = _make_dataset(tmp_path, 120)
    run = pretrain(_default_threshold_config(data_dir, tmp_path / "out", batch_size=115, epochs=5))
    state = torch.load(run / "last_pretrain.pt", weights_only=False)
    assert state["epoch"] == 5
    assert state["collapse_epochs"] == 2


def test_diagnostic_window_resets_between_epochs(tmp_path, monkeypatch):
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    orig_step = pretrain_mod._Setup.step
    call = 0

    def epoch_step(self, batch, device):
        nonlocal call
        call += 1
        epoch = (call - 1) // 2 + 1  # 2 batches per epoch (bs=115 on 120 images)
        loss, parts = orig_step(self, batch, device)
        if epoch == 2:
            parts["canonical_tokens"] = torch.ones_like(parts["canonical_tokens"])
        return loss, parts

    monkeypatch.setattr(pretrain_mod._Setup, "step", epoch_step)
    data_dir = _make_dataset(tmp_path, 120)
    run = pretrain(_default_threshold_config(data_dir, tmp_path / "out", batch_size=115, epochs=2))
    with (run / "pretrain_metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert float(rows[0]["feature_std"]) > 0.02
    assert float(rows[1]["feature_std"]) == 0.0


def test_small_dataset_fewer_than_128_images_safe(fake_root, tmp_path):
    cfg = PretrainConfig(
        data_root=str(fake_root.parent), dataset=fake_root.name, image_size=32, encoder="vit_tiny",
        projector_dim=16, epochs=2, batch_size=12, warmup_epochs=1, workers=0, device="cpu",
        output_dir=str(tmp_path), run_name="t", objective={"sigreg_slices": 16},
    )
    run = pretrain(cfg)
    state = torch.load(run / "last_pretrain.pt", weights_only=False)
    assert state["epoch"] == 2
    assert state["collapse_epochs"] == 0


def test_diagnostic_window_detaches_and_bounds_storage():
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    window: deque[torch.Tensor] = deque()
    first = torch.randn(256, 4, 32, requires_grad=True)
    last = torch.randn(5, 4, 32, requires_grad=True)
    count = pretrain_mod._push_recent(window, first, 0)
    count = pretrain_mod._push_recent(window, last, count)
    assert count == 128
    assert all(not t.requires_grad and t.grad_fn is None for t in window)
    assert window[0].shape[0] == 123
    assert window[0].untyped_storage().nbytes() == 123 * 4 * 32 * first.element_size()
    assert window[1].untyped_storage().nbytes() == 5 * 4 * 32 * last.element_size()


def test_masked_jepa_variable_context_lengths_supported():
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    from lens_lejepa.ssl import representation_stats

    g = torch.Generator().manual_seed(2)
    b1 = torch.randn(100, 14, 64, generator=g)
    b2 = torch.randn(30, 12, 64, generator=g)
    b3 = torch.randn(5, 10, 64, generator=g)
    window: deque[torch.Tensor] = deque()
    count = 0
    for batch in (b1, b2, b3):
        count = pretrain_mod._push_recent(window, batch, count)
    assert count == 128
    actual = pretrain_mod._window_diagnostics(window)
    kept = [b1[7:], b2, b3]
    expected_pooled = representation_stats(torch.cat([b.mean(dim=1) for b in kept], dim=0))
    expected_patch = representation_stats(torch.cat([b.reshape(-1, 64) for b in kept], dim=0))
    assert actual["feature_std"] == pytest.approx(expected_pooled["feature_std"], rel=1e-6)
    assert actual["effective_rank_fraction"] == pytest.approx(expected_pooled["effective_rank_fraction"], rel=1e-6)
    assert actual["patch_feature_std"] == pytest.approx(expected_patch["feature_std"], rel=1e-6)
    assert actual["patch_effective_rank_fraction"] == pytest.approx(expected_patch["effective_rank_fraction"], rel=1e-6)


def test_limited_steps_uses_only_processed_batches(tmp_path, monkeypatch):
    pretrain_mod = importlib.import_module("lens_lejepa.engine.pretrain")
    orig_window_diag = pretrain_mod._window_diagnostics
    seen_counts = []

    def spy_window_diag(window):
        seen_counts.append(sum(batch.shape[0] for batch in window))
        return orig_window_diag(window)

    monkeypatch.setattr(pretrain_mod, "_window_diagnostics", spy_window_diag)
    data_dir = _make_dataset(tmp_path, 120)
    run = pretrain(_default_threshold_config(data_dir, tmp_path / "out", batch_size=32, epochs=2, max_steps=2))
    state = torch.load(run / "last_pretrain.pt", weights_only=False)
    assert state["step"] == 4
    assert seen_counts == [64, 64]
    expected_keys = {
        "method", "epoch", "step", "encoder", "head", "projector",
        "sigreg_step", "optimizer", "collapse_epochs", "config", "diagnostics",
    }
    assert expected_keys.issubset(state.keys())


@pytest.mark.parametrize(
    "task,backbone,adaptation",
    [
        ("classification", "vit_tiny", "rslora"),
        ("classification", "vit_tiny", "full"),
        ("classification", "resnet18", "rslora"),
        ("classification", "vit", "rslora"),
        ("classification", "vitsd", "rslora"),
        ("classification", "lensiformer", "rslora"),
        ("classification", "lenspinn", "rslora"),
        ("regression", "lenspinn", "rslora"),
        ("classification", "lens_jepa", "lora"),
        ("regression", "vit_tiny", "loraplus"),
        ("super_resolution", "vit_tiny", "lora"),
        ("super_resolution", "rcan", "lora"),
        ("super_resolution", "edsr", "lora"),
        ("super_resolution", "srresnet", "lora"),
        ("super_resolution", "fsrcnn", "lora"),
        ("super_resolution", "rdn", "lora"),
        ("super_resolution", "bicubic", "lora"),
    ],
)
def test_finetune_and_evaluate(fake_root, tmp_path, task, backbone, adaptation):
    from lens_lejepa.models import is_encoder

    method = "lens_jepa" if backbone == "lens_jepa" else "lens_lejepa"
    ssl_run = pretrain(_pretrain_config(fake_root, tmp_path / "ssl", method, backbone if backbone == "lens_jepa" else "vit_tiny"))
    config = FinetuneConfig(
        task=task, data_root=str(fake_root.parent), train_dataset=fake_root.name, test_dataset=fake_root.name,
        image_size=32, backbone=backbone, adaptation=adaptation, rank=4, alpha=8,
        pretrained=str(ssl_run / "last_pretrain.pt") if is_encoder(backbone) else None,
        epochs=2, batch_size=8, val_interval=1, workers=0, device="cpu", output_dir=str(tmp_path), run_name="t",
    )
    run = finetune(config)
    summary = json.loads((run / "summary.json").read_text())
    reloaded = evaluate(run / "best.pt", str(fake_root), "cpu", workers=0)
    for key, value in summary["test"].items():
        if isinstance(value, float):
            assert reloaded[key] == pytest.approx(value, rel=1e-5, abs=1e-6), key
