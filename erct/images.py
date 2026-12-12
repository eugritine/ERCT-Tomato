"""Lossless interpretation of observed ToBRFV modes; never rewrites raw files."""

import numpy as np
from PIL import Image


def canonical_image(image):
    image.load()
    mode, frames = image.mode, getattr(image, "n_frames", 1)
    if frames != 1 or mode not in ("L", "RGB", "RGBA"):
        raise ValueError(f"Unreviewed image mode/frames: {mode}, {frames}")
    conversion = "identity"
    if mode == "RGBA":
        values = np.asarray(image)
        if (
            values.dtype != np.uint8
            or not (values[:, :, 3] == 255).all()
            or not np.array_equal(values[:, :, 0], values[:, :, 1])
            or not np.array_equal(values[:, :, 1], values[:, :, 2])
        ):
            raise ValueError(
                "RGBA requires review: alpha must be opaque and RGB channels exactly identical"
            )
        canonical = Image.fromarray(values[:, :, 0].copy())
        conversion = "opaque_RGBA_redundant_gray_to_L"
    else:
        canonical = image.copy()
    return canonical, {
        "mode": mode,
        "canonical_mode": canonical.mode,
        "mode_conversion": conversion,
        "frames": frames,
    }
