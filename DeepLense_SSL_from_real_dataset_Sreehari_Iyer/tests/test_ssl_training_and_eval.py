import importlib
import importlib.util
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _ensure_optional_test_stubs():
    """Provide minimal stubs only when optional external runtime packages are absent."""
    if importlib.util.find_spec("timm") is None and "timm" not in sys.modules:
        timm_mod = types.ModuleType("timm")
        timm_models = types.ModuleType("timm.models")
        timm_resnet = types.ModuleType("timm.models.resnet")
        timm_resnet.resnet50 = lambda **kwargs: nn.Identity()
        timm_resnet.resnet18 = lambda **kwargs: nn.Identity()
        timm_mod.models = timm_models
        timm_models.resnet = timm_resnet
        sys.modules["timm"] = timm_mod
        sys.modules["timm.models"] = timm_models
        sys.modules["timm.models.resnet"] = timm_resnet

    if importlib.util.find_spec("GPUtil") is None and "GPUtil" not in sys.modules:
        gputil_mod = types.ModuleType("GPUtil")
        gputil_mod.getGPUs = lambda: []
        sys.modules["GPUtil"] = gputil_mod

    if importlib.util.find_spec("prettytable") is None and "prettytable" not in sys.modules:
        pt_mod = types.ModuleType("prettytable")

        class _PrettyTable:
            def __init__(self, *args, **kwargs):
                self.rows = []

            def add_row(self, row):
                self.rows.append(row)

            def __str__(self):
                return ""

        pt_mod.PrettyTable = _PrettyTable
        sys.modules["prettytable"] = pt_mod


_ensure_optional_test_stubs()


class _TinyStudent(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, return_backbone_feat=False):
        return self.proj(x)


def test_seed_import_and_cpu_safe_set_seed():
    seed_mod = importlib.import_module("selfsupervised.utils.seed")
    seed_mod.set_seed(seed=12, device="cuda" if torch.cuda.is_available() else "cpu")
    seed_mod.set_seed(seed=12, device="cuda")


def test_simsiam_trains_predictor_and_detaches_encoder_targets():
    from selfsupervised.ssltraining.simsiam import TrainSIMSIAM

    student = _TinyStudent(dim=8)
    predictor = nn.Linear(8, 8)
    trainer = types.SimpleNamespace(
        student=student,
        predictor=predictor,
        criterion=nn.CosineSimilarity(dim=1),
    )

    x0 = torch.randn(4, 8)
    x1 = torch.randn(4, 8)
    student_output = TrainSIMSIAM.forward_student(trainer, [x0, x1])
    (e0, e1), (p0, p1) = student_output

    assert p0.requires_grad and p1.requires_grad

    loss = TrainSIMSIAM.compute_loss_epoch(trainer, student_output, teacher_output=None, mask=None)
    loss.backward()

    # Predictor must receive gradients so SimSiam asymmetry learns.
    assert predictor.weight.grad is not None
    assert predictor.weight.grad.abs().sum().item() > 0.0
    assert student.proj.weight.grad is not None
    assert student.proj.weight.grad.abs().sum().item() > 0.0

    # Target encoder outputs must be stopped from contributing gradients:
    # verify exact gradient match against explicit reference stop-grad loss.
    student_ref = _TinyStudent(dim=8)
    predictor_ref = nn.Linear(8, 8)
    student_ref.load_state_dict(student.state_dict())
    predictor_ref.load_state_dict(predictor.state_dict())
    e0_r, e1_r = student_ref(x0), student_ref(x1)
    p0_r, p1_r = predictor_ref(e0_r), predictor_ref(e1_r)
    cos = nn.CosineSimilarity(dim=1)
    ref_loss = -(cos(p0_r, e1_r.detach()).mean() + cos(p1_r, e0_r.detach()).mean()) * 0.5
    ref_loss.backward()

    assert torch.allclose(student.proj.weight.grad, student_ref.proj.weight.grad, atol=1e-6)
    assert torch.allclose(predictor.weight.grad, predictor_ref.weight.grad, atol=1e-6)


def test_train_one_epoch_advances_teacher_update_step_and_init_state_has_scaler():
    from selfsupervised.ssltraining.base import TrainSSL

    steps_seen = []
    student = _TinyStudent(dim=4)
    teacher = _TinyStudent(dim=4)

    batch = ([torch.randn(2, 4), torch.randn(2, 4)], torch.tensor([0, 1]), torch.tensor([0, 1]))
    dataloader = [batch, batch, batch]

    trainer = types.SimpleNamespace(
        masked_loader=False,
        dataloader=dataloader,
        steps_per_epoch=len(dataloader),
        device="cpu",
        student=student,
        teacher=teacher,
        optimizer=torch.optim.SGD(student.parameters(), lr=0.01),
        criterion=nn.CosineSimilarity(dim=1),
        logger=logging.getLogger("test_base"),
        output_dir="out",
        expt_name="expt",
        ckpt_file="ckpt.pth",
        history={"loss_stepwise": [], "loss_epochwise": [], "knn_top1": []},
        lr_schedule=np.zeros(6),
        wd_schedule=np.zeros(6),
        use_mixed_precision=False,
        restore_ckpt_path=None,
        forward_teacher=lambda img: teacher(img[0]),
        forward_student=lambda img, **kw: student(img[0]),
        compute_loss_epoch=lambda student_output, teacher_output, mask: (
            (student_output - teacher_output.detach()).pow(2).mean()
        ),
        set_lr_and_wd=lambda step: None,
        process_grads_before_step=lambda epoch, step: None,
        update_teacher=lambda step: steps_seen.append(step),
    )

    TrainSSL._init_state(trainer)
    assert "fp16_scaler" in trainer.state
    assert trainer.state["fp16_scaler"] is None

    trainer.state["current_epoch"] = 1
    TrainSSL.train_one_epoch(trainer)
    assert steps_seen == [3, 4, 5]


def test_restore_handles_none_teacher_and_logs_restore_ckpt_path(tmp_path):
    from selfsupervised.ssltraining.base import TrainSSL

    ckpt_path = tmp_path / "ckpt.pth"
    saved_student = _TinyStudent(dim=4)
    with torch.no_grad():
        saved_student.proj.weight.fill_(2.5)
    saved_optim = torch.optim.SGD(saved_student.parameters(), lr=0.1)

    state_to_save = {
        "info": {},
        "student": saved_student,
        "teacher": None,
        "optimizer": saved_optim,
        "criterion": nn.CosineSimilarity(dim=1),
        "history": {"loss_epochwise": [0.42]},
        "current_epoch": 3,
        "lr": np.array([0.1, 0.05]),
        "wd": np.array([0.0, 0.0]),
        "fp16_scaler": None,
    }
    torch.save(state_to_save, ckpt_path)

    fresh_student = _TinyStudent(dim=4)
    fresh_optim = torch.optim.SGD(fresh_student.parameters(), lr=0.01)
    restored = TrainSSL.__new__(TrainSSL)
    restored.output_dir = str(tmp_path)
    restored.expt_name = "expt"
    restored.ckpt_file = str(ckpt_path)
    restored.device = "cpu"
    restored.student = fresh_student
    restored.teacher = None
    restored.optimizer = fresh_optim
    restored.criterion = nn.CosineSimilarity(dim=1)
    restored.history = {"loss_epochwise": []}
    restored.lr_schedule = np.array([0.1, 0.05])
    restored.wd_schedule = np.array([0.0, 0.0])
    restored.use_mixed_precision = False
    restored.restore_ckpt_path = str(ckpt_path)
    restored.logger = logging.getLogger("test_restore")
    restored._init_state()

    assert torch.allclose(restored.student.proj.weight, torch.full((4, 4), 2.5))
    assert restored.state["current_epoch"] == 3
    assert restored.state["history"] == {"loss_epochwise": [0.42]}


def test_eval_test_runs_on_cpu_without_grad_and_uses_softmax_probs_for_auc(monkeypatch):
    import selfsupervised.utils.eval as eval_mod
    from selfsupervised.utils.eval import test_

    recorded_tables = []

    class _CapturingTable:
        def __init__(self, *args, **kwargs):
            self.rows = []
            recorded_tables.append(self.rows)

        def add_row(self, row):
            self.rows.append(row)

        def __str__(self):
            return ""

    monkeypatch.setattr(eval_mod, "PrettyTable", _CapturingTable)

    class _LogitModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x

    # Batch 1 vs Batch 2 have different losses so last-batch division differs from true epoch mean.
    batch1 = (
        torch.tensor([[100.0, 10.0], [-100.0, 9.0]], dtype=torch.float32),
        torch.tensor([0, 1], dtype=torch.long),
    )
    batch2 = (
        torch.tensor([[2.0, 0.0], [0.0, 2.0]], dtype=torch.float32),
        torch.tensor([0, 1], dtype=torch.long),
    )
    loader = [batch1, batch2]
    criterion = nn.CrossEntropyLoss()
    expected_avg_loss = (
        criterion(batch1[0], batch1[1]).item() + criterion(batch2[0], batch2[1]).item()
    ) / 2.0

    model = _LogitModel()
    _, y_true, acc, auc_score = test_(model, loader, criterion)
    assert acc == pytest.approx(100.0)
    assert auc_score == pytest.approx(1.0)
    assert y_true.shape == (4,)

    metrics_rows = dict(recorded_tables[1])
    assert float(metrics_rows["loss"]) == pytest.approx(expected_avg_loss, abs=1e-4)

    with pytest.raises(ValueError, match="empty"):
        test_(model, [], criterion)


def test_knn_accuracy_switches_model_to_eval_mode_and_restores_train_state():
    from selfsupervised.utils.eval_knn import knn_accuracy

    class _ModeCheckedBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_training_modes = []
            self.proj = nn.Linear(4, 4)

        def forward(self, x):
            self.seen_training_modes.append(self.training)
            return x

    model = _ModeCheckedBackbone()
    model.train()

    x_train = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    y_train = torch.tensor([0, 1], dtype=torch.long)
    idx_train = torch.tensor([0, 1])
    loader = [(x_train, y_train, idx_train)]

    top1, _ = knn_accuracy(
        model=model,
        train_dataloader=loader,
        test_dataloader=loader,
        classes=2,
        knn_k=1,
        device="cpu",
        masked_loader=False,
        return_all_tokens=False,
    )

    assert top1 == pytest.approx(100.0)
    assert all(mode is False for mode in model.seen_training_modes)
    assert model.training is True
