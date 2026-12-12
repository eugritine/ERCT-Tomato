"""Original frozen B0 classes with an explicitly supplied ImageNet artifact."""

import hashlib
from pathlib import Path
import torch
from torch import nn
from torchvision.models import efficientnet_b0

OBSERVED_IMAGENET_SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"
_weight_path = None
_weight_state = None


def configure_pretrained(path):
    global _weight_path
    if (
        torch.cuda.is_initialized()
        or torch.get_default_dtype() != torch.float32
        or torch.get_default_device().type != "cpu"
    ):
        raise ValueError("fresh FP32 CPU process required")
    target = Path(path).resolve()
    if (
        _weight_path is not None
        or hashlib.sha256(target.read_bytes()).hexdigest() != OBSERVED_IMAGENET_SHA256
    ):
        raise ValueError("one explicit unchanged official ImageNet artifact required")
    _weight_path = target


def pretrained_state():
    global _weight_state
    if _weight_path is None:
        raise ValueError("configure an explicit pretrained artifact first")
    if _weight_state is None:
        if hashlib.sha256(_weight_path.read_bytes()).hexdigest() != OBSERVED_IMAGENET_SHA256:
            raise ValueError("ImageNet artifact changed")
        _weight_state = torch.load(_weight_path, map_location="cpu", weights_only=True)
    return _weight_state


class ViewBranch(nn.Module):
    def __init__(self, seed):
        super().__init__()
        # Classifier initialization does not depend on fusion-method RNG usage.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            network = efficientnet_b0(weights=None)
            network.load_state_dict(pretrained_state(), strict=True)
            self.features = network.features
            self.avgpool = network.avgpool
            self.dropout = nn.Dropout(p=0.2)
            self.classifier = nn.Linear(1280, 2)

    def forward(self, image):
        feature = self.avgpool(self.features(image)).flatten(1)
        return self.classifier(self.dropout(feature)), feature


class FrozenB0Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = ViewBranch(17)
        self.branch.dropout = nn.Identity()
        self.branch.classifier = nn.Identity()
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        if mode:
            raise ValueError("frozen feature extraction cannot train or update BN")
        return super().train(False)

    @torch.no_grad()
    def extract_observed(self, images, mask):
        if self.training or any(
            p.requires_grad or p.dtype != torch.float32 for p in self.parameters()
        ):
            raise ValueError("frozen FP32 eval encoder required")
        device = next(self.parameters()).device
        if (
            not isinstance(mask, torch.Tensor)
            or mask.ndim != 2
            or mask.shape[1] != 2
            or not len(mask)
            or mask.dtype not in (torch.bool, torch.int64)
            or not ((mask == 0) | (mask == 1)).all()
            or not mask.any(1).all()
        ):
            raise ValueError("nonempty observed two-view physical mask required")
        if not isinstance(images, (list, tuple)) or len(images) != 2:
            raise ValueError("two image slots required")
        selected_mask = mask.to(device=device, dtype=torch.bool)
        features = []
        counts = []
        with torch.autocast(device.type, enabled=False):
            for view in (0, 1):
                selected = selected_mask[:, view]
                count = int(selected.sum().item())
                counts.append(count)
                result = torch.zeros((len(mask), 1280), device=device, dtype=torch.float32)
                if count:
                    x = images[view]
                    if (
                        not isinstance(x, torch.Tensor)
                        or x.device != device
                        or x.dtype != torch.float32
                        or x.shape != (len(mask), 3, 224, 224)
                    ):
                        raise ValueError("observed FP32 image slot on encoder device required")
                    observed = x[selected]
                    if not torch.isfinite(observed).all():
                        raise ValueError("observed nonfinite image refused")
                    encoded = self.branch.avgpool(self.branch.features(observed)).flatten(1)
                    if encoded.shape != (count, 1280) or not torch.isfinite(encoded).all():
                        raise RuntimeError("invalid frozen B0 representation")
                    result[selected] = encoded
                features.append(result)
        return {
            "features": features,
            "physical_mask": selected_mask,
            "counts": {
                "events": len(mask),
                "backbone_image_rows": sum(counts),
                "observed_rows_per_view": counts,
            },
            "missing_feature_rows_are_placeholders": True,
            "precision": "FP32",
            "backbone": "official_ImageNet_B0_frozen_eval",
        }

    def extract_complete(self, images):
        if (
            not isinstance(images, (list, tuple))
            or len(images) != 2
            or not isinstance(images[0], torch.Tensor)
        ):
            raise ValueError("two complete image tensors required")
        return self.extract_observed(
            images, torch.ones((len(images[0]), 2), device=images[0].device, dtype=torch.bool)
        )
