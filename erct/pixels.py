"""Image decoding, letterboxing and streaming training moments."""

import hashlib, io, json
import numpy as np
from PIL import Image, ImageOps
import torch
from .images import canonical_image

VIEWS = ("RGB", "VNIR", "VNIR_800nm", "VNIR_1000nm")
PREPROCESSING = "lossless_mode_canonicalization_aspect_pad_bilinear_black_3channel_v2"


def quality_statistics(value):
    gray = value.mean(0)
    return torch.stack(
        [
            gray.mean(),
            gray.std(unbiased=False),
            gray.diff(dim=0).abs().mean() + gray.diff(dim=1).abs().mean(),
            (gray <= 1 / 255).float().mean(),
            (gray >= 254 / 255).float().mean(),
        ]
    )


def image_tensor(raw, view, image_size=224, flip=False, return_mask=False):
    """Return a [3, H, W] tensor in [0, 1] and optionally a mask of unpadded pixels."""
    if view not in VIEWS or image_size < 16:
        raise ValueError("known view and image_size >=16 required")
    with Image.open(io.BytesIO(raw)) as source:
        canonical, _ = canonical_image(source)
        if view != "RGB" and canonical.mode != "L":
            raise ValueError("NIR grayscale assumption differs; review actual source")
        if view == "RGB" and canonical.mode != "RGB":
            raise ValueError("RGB assumption differs; review actual source")
        image = canonical.convert("RGB")
        if flip:
            image = ImageOps.mirror(image)
        if return_mask:
            mask = ImageOps.pad(
                Image.new("L", image.size, 255),
                (image_size, image_size),
                method=Image.Resampling.NEAREST,
                color=0,
                centering=(0.5, 0.5),
            )
        image = ImageOps.pad(
            image,
            (image_size, image_size),
            method=Image.Resampling.BILINEAR,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )
        values = np.array(image, dtype=np.float32, copy=True) / 255.0
    tensor = torch.from_numpy(values).permute(2, 0, 1).contiguous()
    return (tensor, torch.from_numpy(np.array(mask, copy=True)) > 0) if return_mask else tensor


def fit_training_normalization(dataset):
    """Compute per-channel means and standard deviations on clean training images."""
    if (
        dataset.subset != "train"
        or dataset.horizontal_flip
        or dataset.normalization is not None
        or dataset.measurement_transform is not None
    ):
        raise ValueError("fit only unnormalized training data with augmentation disabled")
    sums = {v: torch.zeros(3, dtype=torch.float64) for v in dataset.views}
    squares = {v: torch.zeros(3, dtype=torch.float64) for v in dataset.views}
    pixels = 0
    for sample in dataset:
        for view, image in sample["images"].items():
            values = image.double().flatten(1)
            sums[view] += values.sum(1)
            squares[view] += (values * values).sum(1)
        pixels += dataset.image_size**2
    if pixels == 0:
        raise ValueError("empty training dataset")
    stats = {}
    for view in dataset.views:
        mean = sums[view] / pixels
        std = (squares[view] / pixels - mean.square()).clamp_min(0).sqrt()
        if (std < 1e-6).any():
            raise ValueError("near-constant training channel needs review")
        stats[view] = {"mean": mean.tolist(), "std": std.tolist(), "pixels_per_channel": pixels}
    return {
        "split_fingerprint_sha256": dataset.plan["split_fingerprint_sha256"],
        "training_event_ids_sha256": dataset.history_event_ids_sha256,
        "fold": dataset.fold,
        "fit_subset": "train",
        "augmentation_during_fit": False,
        "image_size": dataset.image_size,
        "event_count": len(dataset),
        "preprocessing_schema": PREPROCESSING,
        "views": stats,
    }
