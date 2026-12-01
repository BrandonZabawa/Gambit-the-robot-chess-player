"""M4: ResNet-18 transfer learning on square crops, 13 classes (labels.CLASSES order).

torch / torchvision are imported inside functions so the package imports without them
(install with `pip install -e .[train]`, or use Colab).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gambit_vision.config import cfg_get, to_dict
from gambit_vision.labels import NUM_CLASSES


def build_model(cfg):
    """torchvision ResNet-18 (ImageNet weights if cfg.cnn.pretrained), fc -> NUM_CLASSES."""
    raise NotImplementedError("TODO: implement build_model")


def set_backbone_trainable(model, trainable: bool) -> None:
    """Freeze / unfreeze everything except the final fc layer."""
    raise NotImplementedError("TODO: implement set_backbone_trainable")


class _NullWriter:
    """Stand-in for SummaryWriter when tensorboard is not installed."""

    def add_scalar(self, *args, **kwargs) -> None:
        raise NotImplementedError("TODO: implement add_scalar")

    def close(self) -> None:
        raise NotImplementedError("TODO: implement close")


def _make_writer(log_dir: Path):
    raise NotImplementedError("TODO: implement _make_writer")


def make_optimizer(model, cfg):
    """AdamW with two parameter groups: the new fc head at cfg.cnn.lr and the pretrained
    backbone at lr * cnn.backbone_lr_mult (default 0.1). The backbone already has good
    ImageNet features; a smaller step size changes them gently instead of destroying them.
    """
    raise NotImplementedError("TODO: implement make_optimizer")


def train_one_epoch(model, loader, criterion, optimizer, device, writer=None, step0: int = 0,
                    tag: str = "train") -> tuple[float, float]:
    """One pass over `loader`. Returns (mean loss, accuracy). Logs loss per batch."""
    raise NotImplementedError("TODO: implement train_one_epoch")


def evaluate_loader(model, loader, device, criterion=None) -> dict:
    """Accuracy, mean loss and a (13, 13) confusion matrix (rows true, cols predicted)."""
    raise NotImplementedError("TODO: implement evaluate_loader")


def _fit(model, cfg, train_df, val_df, out: Path, writer, device, epochs: int, prefix: str = "") -> dict:
    """Train `model` on train_df for `epochs`, validate on val_df after each epoch.

    Saves <out>/<prefix>last.pt every epoch and <prefix>best.pt when val accuracy improves
    (if val_df is empty, train accuracy is used to pick best). Returns a history dict.
    """
    raise NotImplementedError("TODO: implement _fit")


def train_cnn(cfg, run_name: str | None = None) -> Path:
    """Fine-tune ResNet-18 on the train sessions, validate on val sessions.

    Writes <cfg.cnn.out_dir>/<run_name>/{best.pt, last.pt, config.yaml, history.json,
    val_confusion.npy} and TensorBoard logs under <out_dir>/<run_name>/tb. Returns the
    path to best.pt (highest val accuracy). Run three times for the experiments: sim only,
    real only, mixed (different train_sessions lists in the config).

    Optional pretraining (cfg.cnn.pretrain_on = "chessred" | "synthetic"): first train on
    the external dataset's crops for cnn.pretrain_epochs (default 5), validating on its
    "val" split, then reload the best pretraining weights and fine-tune on our own sessions.
    Pretraining files get a "pretrain_" prefix.

    Optional keys (defaults in brackets): cnn.backbone_lr_mult [0.1], cnn.weight_decay [1e-4],
    cnn.num_workers [2], cnn.class_weighted_loss [true], cnn.pretrain_epochs [5],
    cnn.pretrain_max_images [all].
    """
    raise NotImplementedError("TODO: implement train_cnn")


class CNNClassifier:
    """Inference wrapper: crops -> (N, 13) probabilities (docs/contracts.md)."""

    def __init__(self, model, cfg, device: str | None = None):
        raise NotImplementedError("TODO: implement __init__")

    @classmethod
    def from_checkpoint(cls, path: str | Path, cfg=None, device: str | None = None) -> "CNNClassifier":
        """Load a checkpoint written by train_cnn. Uses the config saved in it if cfg is None."""
        raise NotImplementedError("TODO: implement from_checkpoint")

    def predict_proba(self, crops, batch_size: int = 64) -> np.ndarray:
        """crops: list or array of RGB uint8 (H, W, 3). Returns (N, 13), rows sum to 1."""
        raise NotImplementedError("TODO: implement predict_proba")

    def predict(self, crops) -> np.ndarray:
        raise NotImplementedError("TODO: implement predict")
