"""Explicit transformed TRAIN tensors; no data loaders, fitting or device migration."""

import copy
import torch
from .digest import state_digest
from .engine import Engine, ROLES

SEEDS = (17, 29, 43, 71, 101)


class TrainBank:
    def __init__(self, features, quality, labels, teacher):
        if torch.cuda.is_initialized():
            raise ValueError("fresh CPU-only process required")
        if (
            not isinstance(labels, torch.Tensor)
            or labels.device.type != "cpu"
            or labels.dtype != torch.int64
            or labels.ndim != 1
        ):
            raise ValueError("CPU int64 TRAIN labels required")
        n = len(labels)
        if (
            n < 2
            or set(labels.tolist()) != {0, 1}
            or not isinstance(features, (list, tuple))
            or len(features) != 3
        ):
            raise ValueError("three full TRAIN states and both binary labels required")
        for pair in features:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("two physical views per TRAIN state required")
            for x in pair:
                if (
                    not isinstance(x, torch.Tensor)
                    or x.device.type != "cpu"
                    or x.dtype != torch.float32
                    or x.shape != (n, 1280)
                    or x.requires_grad
                    or not torch.isfinite(x).all()
                ):
                    raise ValueError("finite detached FP32 CPU feature matrices required")
            if not torch.equal(pair[0], features[0][0]):
                raise ValueError("RGB must remain fixed across the three declared TRAIN states")
        if (
            not isinstance(quality, torch.Tensor)
            or quality.device.type != "cpu"
            or quality.dtype != torch.float32
            or quality.shape != (3, n, 2, 5)
            or quality.requires_grad
            or not torch.isfinite(quality).all()
        ):
            raise ValueError("finite detached FP32 CPU quality tensor required")
        if (
            not isinstance(teacher, torch.Tensor)
            or teacher.device.type != "cpu"
            or teacher.dtype != torch.float32
            or teacher.requires_grad
            or not torch.equal(teacher, features[0][1])
        ):
            raise ValueError("fixed clean TRAIN NIR teacher required")
        self.features = [[x.clone() for x in pair] for pair in features]
        self.quality = quality.clone()
        self.labels = labels.clone()
        self.teacher = teacher.clone()
        self.identity = {
            "schema": "explicit_portable_three_state_CPU_TRAIN_v1",
            "TRAIN_events": n,
            "tensor_inputs_sha256": state_digest(
                [self.features, self.quality, self.labels, self.teacher]
            ),
            "transforms_fitted_externally_on_TRAIN_only_required": True,
        }

    def on(self, device):
        if torch.device(device).type != "cpu" or torch.cuda.is_initialized():
            raise ValueError("CPU component only")
        if (
            state_digest([self.features, self.quality, self.labels, self.teacher])
            != self.identity["tensor_inputs_sha256"]
        ):
            raise ValueError("explicit TRAIN input tensor values changed")
        return {
            "features": self.features,
            "quality": self.quality,
            "labels": self.labels,
            "teacher": self.teacher,
            "identity": copy.deepcopy(self.identity),
        }


def make_CPU_training_engine(role, seed, bank):
    if (
        role not in ROLES
        or type(seed) is not int
        or seed not in SEEDS
        or not isinstance(bank, TrainBank)
    ):
        raise ValueError(
            "declared candidate/control, optimization seed and explicit TRAIN bank required"
        )
    return Engine(role, seed, bank, "cpu")
