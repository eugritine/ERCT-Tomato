"""Load the published fold from the official ZIP and cache frozen features."""

import hashlib
import json
import zipfile
from pathlib import Path

import torch
from .corruptions import CorruptionSpec, apply_corruption
from .encoder import FrozenB0Features, configure_pretrained
from .inputs import fit_pixel_statistics, fit_quality_statistics, prepare_three_TRAIN_states
from .normalization import fit, transform
from .pixels import image_tensor, quality_statistics

VIEWS = ("RGB", "VNIR_800nm")
SPLIT_SHA = "818412e6254ca889ae63d524f64dd184515d756ec95d1028ea694f51900dcdfb"
ARCHIVE_SHA = "c60478568d6439f41f5fb2d29d3d7c581fa1050ae5964e12e706993db17f849e"
NOISE = (0.02, 0.05, 0.10, 0.20, 0.30)
BLUR = ((0.5, 5), (1.0, 7), (2.0, 13), (3.0, 19), (5.0, 31))
GRID = {"clean": None}
for k, s in enumerate(NOISE, 1):
    GRID[f"noise_{k}"] = CorruptionSpec("auxiliary_intensity_gaussian_noise", k, {"sigma": s})
for k, (s, w) in enumerate(BLUR, 1):
    GRID[f"blur_{k}"] = CorruptionSpec(
        "auxiliary_defocus_blur", k, {"sigma_pixels": s, "kernel_size": w}
    )


def events():
    raw = Path(__file__).with_name("split.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLIT_SHA:
        raise ValueError("Unexpected split file")
    split = json.loads(raw)
    if split["train"].keys() & split["validation"].keys():
        raise ValueError("A pot occurs in both subsets")
    return {
        part: sorted(f"Tomato/{group}/{day}/0" for group, days in groups.items() for day in days)
        for part, groups in split.items()
    }


def read_pair(archive, event):
    _, cv, health, pot, day, angle = event.split("/")
    return tuple(
        archive.read(
            f"TOBRFV-LMID/{v}/Tomato/{cv}/{health}/{health[0]}_{day}_{v}_{angle}_{pot}.{ext}"
        )
        for v, ext in zip(VIEWS, ("tiff", "png"))
    )


def validation_views(pair, event):
    rgb = image_tensor(pair[0], VIEWS[0])
    clean, mask = image_tensor(pair[1], VIEWS[1], return_mask=True)
    y, x = mask.nonzero(as_tuple=True)
    region = (
        slice(None),
        slice(int(y.min()), int(y.max()) + 1),
        slice(int(x.min()), int(x.max()) + 1),
    )
    views = [clean]
    for spec in list(GRID.values())[1:]:
        changed = clean.clone()
        changed[region] = apply_corruption(
            clean[region], view=VIEWS[1], base_seed=20261202, event_id=event, spec=spec, instance=0
        )
        views.append(changed)
    q = quality_statistics(rgb)
    return rgb, views, torch.stack([torch.stack((q, quality_statistics(v))) for v in views])


def pixel_stats(source, ids):
    def rows():
        for key in ids:
            pair = read_pair(source, key)
            yield {
                "event_id": key,
                "images": {v: image_tensor(raw, v) for v, raw in zip(VIEWS, pair)},
            }

    fit_stats = fit_pixel_statistics(ids, ids, rows(), split_fingerprint=SPLIT_SHA, fold=0)
    return {
        v: tuple(torch.tensor(fit_stats["views"][v][key])[:, None, None] for key in ("mean", "std"))
        for v in VIEWS
    }


def encode(source, ids, encoder, norm, training):
    """One RGB pass per event, and one pass for each NIR condition."""

    def normalized(batch, v):
        mean, std = norm[v]
        return (torch.stack(batch) - mean) / std

    rgb_rows = []
    nir_rows = [[] for _ in range(3 if training else len(GRID))]
    quality = []
    for start in range(0, len(ids), 4):
        batch = ids[start : start + 4]
        inputs = []
        for key in batch:
            pair = read_pair(source, key)
            inputs.append(
                prepare_three_TRAIN_states(*pair, event_id=key)
                if training
                else validation_views(pair, key)
            )
        rgb, nir, q = zip(*inputs)
        quality.append(torch.stack(q, dim=1))
        rgb = normalized(rgb, VIEWS[0])
        for j, images in enumerate(zip(*nir)):
            mask = torch.tensor([[j == 0, True]] * len(batch))
            features = encoder.extract_observed(
                [rgb if j == 0 else None, normalized(images, VIEWS[1])], mask
            )["features"]
            if j == 0:
                rgb_rows.append(features[0])
            nir_rows[j].append(features[1])
        if start % 100 == 0:
            print(
                "Training" if training else "Validation", start + len(batch), "/", len(ids), flush=True
            )
    return torch.cat(rgb_rows), [torch.cat(rows) for rows in nir_rows], torch.cat(quality, dim=1)


def make_cache(source, encoder, split):
    ids = split["train"]
    norm = pixel_stats(source, ids)
    cache = {"split_sha": SPLIT_SHA, "pixel_stats": norm}
    for part, keys in split.items():
        rgb, nir, q = encode(source, keys, encoder, norm, part == "train")
        if part == "train":
            stats = fit([rgb.numpy(), nir[0].numpy()], ids, ids)
            qs, center, scale = fit_quality_statistics(q, ids, ids)
            cache.update(feature_stats=stats, quality_center=center, quality_scale=scale)
        else:
            qs = ((q.double() - center) / scale).float()
        features = [
            [torch.from_numpy(x).float() for x in transform([rgb.numpy(), n.numpy()], stats)]
            for n in nir
        ]
        labels = torch.tensor([int(key.split("/")[2] == "Virus") for key in keys])
        cache[part] = {"features": features, "quality": qs, "labels": labels}
    return cache


def prepare(archive, weight, path):
    sha = hashlib.sha256()
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            sha.update(block)
    if sha.hexdigest() != ARCHIVE_SHA:
        raise ValueError("Archive SHA-256 mismatch")
    configure_pretrained(weight)
    with zipfile.ZipFile(archive) as source:
        cache = make_cache(source, FrozenB0Features(), events())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(cache, stream)
