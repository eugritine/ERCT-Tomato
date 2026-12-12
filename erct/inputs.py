"""Explicit byte/CPU inputs; the caller separately attests TRAIN membership."""

import hashlib, json
import torch
from .pixels import image_tensor, quality_statistics, fit_training_normalization
from .corruptions import CorruptionSpec, apply_corruption


def _ids(event_ids, expected_train_ids):
    if (
        not isinstance(event_ids, (list, tuple))
        or not event_ids
        or list(event_ids) != list(expected_train_ids)
        or len(set(event_ids)) != len(event_ids)
        or any(type(i) is not str or not i for i in event_ids)
    ):
        raise ValueError("complete unique externally attested TRAIN order required")


def fit_pixel_statistics(event_ids, expected_train_ids, samples, *, split_fingerprint, fold):
    _ids(event_ids, expected_train_ids)
    if (
        type(fold) is not int
        or fold < 0
        or type(split_fingerprint) is not str
        or len(split_fingerprint) != 64
    ):
        raise ValueError("explicit external split identity required")

    class Rows:
        subset = "train"
        horizontal_flip = False
        normalization = None
        measurement_transform = None
        views = ("RGB", "VNIR_800nm")
        image_size = 224

        def __len__(self):
            return len(event_ids)

        def __iter__(self):
            actual = 0
            for index, sample in enumerate(samples):
                if (
                    index >= len(event_ids)
                    or sample["event_id"] != event_ids[index]
                    or set(sample["images"]) != set(self.views)
                ):
                    raise ValueError("fixed complete TRAIN image order required")
                for x in sample["images"].values():
                    if (
                        not isinstance(x, torch.Tensor)
                        or x.device.type != "cpu"
                        or x.dtype != torch.float32
                        or x.shape != (3, 224, 224)
                        or x.requires_grad
                        or not torch.isfinite(x).all()
                    ):
                        raise ValueError("unnormalized finite FP32 CPU pixels required")
                actual += 1
                yield sample
            if actual != len(event_ids):
                raise ValueError("partial TRAIN cannot fit moments")

    rows = Rows()
    rows.plan = {"split_fingerprint_sha256": split_fingerprint}
    rows.fold = fold
    rows.history_event_ids_sha256 = hashlib.sha256(
        json.dumps(sorted(event_ids), separators=(",", ":")).encode()
    ).hexdigest()
    return fit_training_normalization(rows)


def prepare_three_TRAIN_states(rgb_bytes, nir_bytes, *, event_id, corruption_seed=20261207):
    rgb = image_tensor(rgb_bytes, "RGB", 224, False)
    clean, mask = image_tensor(nir_bytes, "VNIR_800nm", 224, False, return_mask=True)
    yy, xx = mask.nonzero(as_tuple=True)
    y0, y1, x0, x1 = int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1
    states = [clean]
    qrgb = quality_statistics(rgb)
    for spec in (
        CorruptionSpec("auxiliary_intensity_gaussian_noise", 3, {"sigma": 0.1}),
        CorruptionSpec("auxiliary_defocus_blur", 2, {"sigma_pixels": 1.0, "kernel_size": 7}),
    ):
        changed = clean.clone()
        changed[:, y0:y1, x0:x1] = apply_corruption(
            clean[:, y0:y1, x0:x1],
            view="VNIR_800nm",
            base_seed=corruption_seed,
            event_id=event_id,
            spec=spec,
            instance=0,
        )
        if not torch.equal(changed[:, ~mask], clean[:, ~mask]):
            raise RuntimeError("letterbox padding changed")
        states.append(changed)
    quality = torch.stack([torch.stack((qrgb, quality_statistics(x))) for x in states])
    return rgb, states, quality


def fit_quality_statistics(raw_quality, event_ids, expected_train_ids):
    _ids(event_ids, expected_train_ids)
    if (
        not isinstance(raw_quality, torch.Tensor)
        or raw_quality.device.type != "cpu"
        or raw_quality.dtype != torch.float32
        or raw_quality.shape != (3, len(event_ids), 2, 5)
        or raw_quality.requires_grad
        or not torch.isfinite(raw_quality).all()
    ):
        raise ValueError("three full TRAIN states and five pixel statistics per view required")
    double = raw_quality.double()
    center = double.mean(dim=(0, 1))
    std_q = (double - center).square().mean(dim=(0, 1)).sqrt()
    scale = torch.where(std_q > 1e-8, std_q, torch.ones_like(std_q))
    return ((double - center) / scale).float(), center, scale
