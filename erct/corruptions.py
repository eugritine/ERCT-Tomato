"""CPU measurement corruptions for independent ToBRFV camera views.

Apply to ``image_tensor`` output AFTER geometry and BEFORE train-only
normalization. These are intensity-image faults, not reflectance/HSI changes.
All strengths are required caller inputs: this module freezes no experimental
parameters. Five-level indices and event identities belong to the experiment
controller only; only returned image tensors may enter model inference.

Randomness is local to a versioned SHA256 key, independent of method, worker,
call order and global RNG state. Include the same declared ``instance`` across
methods; the explicit camera-view namespace separates independent sensors.
Bitwise replay is intended within the same recorded PyTorch/runtime version.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral, Real
from types import MappingProxyType

import torch
import torch.nn.functional as F

DEVELOPMENT_FAMILIES = ("auxiliary_intensity_gaussian_noise", "auxiliary_defocus_blur")
HELD_OUT_FAMILIES = ("multiplicative_intensity_drift", "local_occlusion")
MISSING_FAMILY = "single_view_missing"
VIEWS = ("RGB", "VNIR", "VNIR_800nm", "VNIR_1000nm")
SEVERITIES = (1, 2, 3, 4, 5)
SEED_SCHEMA = "tobrfv-independent-view-corruption-sha256-v1"


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name, minimum=None, maximum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if (
        (minimum is not None and value < minimum)
        or (maximum is not None and value > maximum)
        or (positive and value <= 0)
    ):
        raise ValueError(f"{name} outside permitted range")
    return value


def _condition(family, severity):
    if not isinstance(family, str) or family not in (
        *DEVELOPMENT_FAMILIES,
        *HELD_OUT_FAMILIES,
        MISSING_FAMILY,
    ):
        raise ValueError("unknown ToBRFV image corruption family")
    level = _integer(severity, "severity", 1)
    if level not in SEVERITIES or (family == MISSING_FAMILY and level != 1):
        raise ValueError(
            "image corruptions use severity 1..5; single-view missing is one discrete condition (1)"
        )
    return level


@dataclass(frozen=True)
class CorruptionSpec:
    """Explicit scalar parameters for one condition, never a model input.

    Required parameter dictionaries (unknown/missing fields are refused):
    * auxiliary_intensity_gaussian_noise: sigma (intensity std, >=0).
    * auxiliary_defocus_blur: sigma_pixels (>0), kernel_size (odd integer >=3).
      This is an isotropic separable Gaussian approximation to defocus, with
      replicate boundary padding; it is not a calibrated optical PSF.
    * multiplicative_intensity_drift: gain (>=0); same gain in every channel.
    * local_occlusion: area_fraction ([0,1]), aspect_ratio (>0, width/height),
      fill ([0,1]); uniformly sampled legal rectangle origin, shared channels.
      Rectangle size is rounded to pixels; impossible aspect/area is refused.
    * single_view_missing: fill ([0,1]), severity=1 (no fictitious five levels).

    Intensities are clipped to [0,1] after each fault. Kernel scale refers to
    the resized input pixels, so record/freeze the input size with parameters.
    Occlusion origins cover this entire tensor canvas, including any geometry
    padding; a constant fill can coincide with existing padding intensities.
    """

    family: str
    severity: int
    parameters: Mapping

    def __post_init__(self):
        object.__setattr__(self, "severity", _condition(self.family, self.severity))
        if not isinstance(self.parameters, Mapping):
            raise ValueError("explicit parameter mapping required")
        required = {
            DEVELOPMENT_FAMILIES[0]: {"sigma"},
            DEVELOPMENT_FAMILIES[1]: {"sigma_pixels", "kernel_size"},
            HELD_OUT_FAMILIES[0]: {"gain"},
            HELD_OUT_FAMILIES[1]: {"area_fraction", "aspect_ratio", "fill"},
            MISSING_FAMILY: {"fill"},
        }[self.family]
        if set(self.parameters) != required:
            raise ValueError(f"{self.family} requires exactly {sorted(required)}")
        p = dict(self.parameters)
        if "sigma" in p:
            p["sigma"] = _real(p["sigma"], "sigma", minimum=0)
        if "sigma_pixels" in p:
            p["sigma_pixels"] = _real(p["sigma_pixels"], "sigma_pixels", positive=True)
            p["kernel_size"] = _integer(p["kernel_size"], "kernel_size", 3)
            if p["kernel_size"] % 2 != 1:
                raise ValueError("kernel_size must be odd")
        if "gain" in p:
            p["gain"] = _real(p["gain"], "gain", minimum=0)
        if "area_fraction" in p:
            p["area_fraction"] = _real(p["area_fraction"], "area_fraction", minimum=0, maximum=1)
            p["aspect_ratio"] = _real(p["aspect_ratio"], "aspect_ratio", positive=True)
        if "fill" in p:
            p["fill"] = _real(p["fill"], "fill", minimum=0, maximum=1)
        object.__setattr__(self, "parameters", MappingProxyType(p))

    def __reduce__(self):
        # MappingProxyType protects against accidental mutation; reconstruct
        # from a plain mapping when a spawn-based DataLoader pickles its state.
        return (type(self), (self.family, self.severity, dict(self.parameters)))


def five_level_specs(family, parameters_by_severity):
    """Build all five explicit levels without supplying candidate strengths.

    ``parameters_by_severity`` maps integer keys 1..5 to parameter mappings.
    The controller must predeclare ordered strengths, validation-only choices,
    target view, input size, seed and instances before evaluation. This helper
    checks completeness, not empirical monotonicity of every image/model.
    """
    if (
        not isinstance(parameters_by_severity, Mapping)
        or any(isinstance(k, bool) or not isinstance(k, Integral) for k in parameters_by_severity)
        or set(parameters_by_severity) != set(SEVERITIES)
        or family == MISSING_FAMILY
    ):
        raise ValueError("five explicit integer-keyed severity parameter mappings 1..5 required")
    return tuple(CorruptionSpec(family, s, parameters_by_severity[s]) for s in SEVERITIES)


def corruption_seed(*, base_seed, event_id, family, severity, instance=0, view):
    """Stable nonnegative 63-bit seed for logging/replay; no Python hash().

    Event ID is an opaque identity, never converted to a feature or supplied
    to a model. Do not add method, row, worker or process IDs to this key.
    """
    base_seed = _integer(base_seed, "base_seed")
    instance = _integer(instance, "instance")
    severity = _condition(family, severity)
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("nonempty stable event_id string required")
    if view not in VIEWS:
        raise ValueError("known independent camera view required")
    key = {
        "schema": SEED_SCHEMA,
        "base_seed": base_seed,
        "event_id": event_id,
        "family": family,
        "severity": severity,
        "instance": instance,
        "view": view,
    }
    encoded = json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") & ((1 << 63) - 1)


def _image(image, view):
    if view not in VIEWS:
        raise ValueError("known independent camera view required")
    if (
        not isinstance(image, torch.Tensor)
        or image.device.type != "cpu"
        or image.layout != torch.strided
        or not image.is_floating_point()
        or image.ndim != 3
        or image.shape[0] != 3
        or image.shape[1] < 1
        or image.shape[2] < 1
    ):
        raise ValueError("CPU floating [3,H,W] intensity tensor required")
    if not torch.isfinite(image).all() or (image < 0).any() or (image > 1).any():
        raise ValueError("finite unnormalized image intensities in [0,1] required")
    if view != "RGB" and not (torch.equal(image[0], image[1]) and torch.equal(image[1], image[2])):
        raise ValueError("NIR must have three exactly repeated grayscale channels")


def _gaussian_blur(image, sigma, size):
    # Float64 avoids unsupported half-precision CPU convolutions. Compute the
    # exponent via x/sigma, avoiding overflow in sigma**2. At tiny sigma the
    # center is assigned explicitly to avoid 0/0 from squared underflow.
    radius = size // 2
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel[radius] = 1
    kernel = kernel / kernel.sum()
    channels = image.shape[0]
    value = F.pad(image.unsqueeze(0), (radius, radius, 0, 0), mode="replicate")
    value = F.conv2d(
        value, kernel.reshape(1, 1, 1, size).expand(channels, 1, 1, size), groups=channels
    )
    value = F.pad(value, (0, 0, radius, radius), mode="replicate")
    return F.conv2d(
        value, kernel.reshape(1, 1, size, 1).expand(channels, 1, size, 1), groups=channels
    )[0]


def apply_corruption(image, *, view, base_seed, event_id, spec, instance=0):
    """Return a new same-shape/dtype CPU image; never modify input/RNG state.

    Example controller order: ``image_tensor`` -> this function -> normalization
    using clean, training-only view statistics -> image-only model inference.
    The function neither selects a split nor accesses labels/files/models.
    """
    _image(image, view)
    if not isinstance(spec, CorruptionSpec):
        raise ValueError("validated CorruptionSpec with explicit parameters required")
    seed = corruption_seed(
        base_seed=base_seed,
        event_id=event_id,
        family=spec.family,
        severity=spec.severity,
        instance=instance,
        view=view,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Process exactly ONE channel for NIR, then repeat the result. This holds
    # for noise as well as every deterministic spatial/intensity operator.
    value = (
        image[:1].to(torch.float64).clone() if view != "RGB" else image.to(torch.float64).clone()
    )
    p = spec.parameters
    if spec.family == DEVELOPMENT_FAMILIES[0]:
        noise = torch.randn(value.shape, generator=generator, dtype=torch.float64)
        value = value + noise * p["sigma"]
    elif spec.family == DEVELOPMENT_FAMILIES[1]:
        value = _gaussian_blur(value, p["sigma_pixels"], p["kernel_size"])
    elif spec.family == HELD_OUT_FAMILIES[0]:
        value = value * p["gain"]
    elif spec.family == HELD_OUT_FAMILIES[1] and p["area_fraction"] > 0:
        height, width = image.shape[1:]
        area = p["area_fraction"] * height * width
        # Log-space dimension calculation avoids overflow for extreme ratios.
        log_width = 0.5 * (math.log(area) + math.log(p["aspect_ratio"]))
        log_height = 0.5 * (math.log(area) - math.log(p["aspect_ratio"]))
        if log_width > math.log(width + 0.5) or log_height > math.log(height + 0.5):
            raise ValueError("occlusion area/aspect rectangle does not fit this image size")
        rect_width = min(width, max(1, round(math.exp(log_width))))
        rect_height = min(height, max(1, round(math.exp(log_height))))
        top = int(torch.randint(height - rect_height + 1, (), generator=generator))
        left = int(torch.randint(width - rect_width + 1, (), generator=generator))
        value[:, top : top + rect_height, left : left + rect_width] = p["fill"]
    elif spec.family == MISSING_FAMILY:
        value = torch.full_like(value, p["fill"])
    value = value.clamp(0, 1).to(dtype=image.dtype)
    return value.repeat(3, 1, 1).contiguous() if view != "RGB" else value.contiguous()


def apply_to_view(images, *, target_view, base_seed, event_id, spec, instance=0):
    """Clone an image mapping and fault exactly one explicitly selected view.

    Missing a view is represented by the declared constant intensity image,
    retaining the encoder interface. At least two views must be present for
    this scenario. No severity, label or quality-target side channel is returned.
    Other scenarios (e.g. both independent sensors failing) must be declared
    separately by the experiment controller, never silently enabled here.
    """
    if not isinstance(images, Mapping) or target_view not in images:
        raise ValueError("image mapping must contain the explicit target view")
    if not isinstance(spec, CorruptionSpec):
        raise ValueError("validated CorruptionSpec required")
    if spec.family == MISSING_FAMILY and len(images) < 2:
        raise ValueError("single-view missing requires at least two independent views")
    for view, image in images.items():
        _image(image, view)
    return {
        view: (
            apply_corruption(
                image,
                view=view,
                base_seed=base_seed,
                event_id=event_id,
                spec=spec,
                instance=instance,
            )
            if view == target_view
            else image.clone()
        )
        for view, image in images.items()
    }
