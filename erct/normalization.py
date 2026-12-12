"""MvCISA source Normalize convention, fitted exclusively on declared TRAIN.

The source subtracts the global view mean and divides by global max-minus-min;
it is neither featurewise scaling nor a map into [0,1]. No clipping is added.
"""

import hashlib
import json
import math
import numpy as np


def matrix(value):
    if (
        not isinstance(value, np.ndarray)
        or value.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or value.ndim != 2
        or value.shape[1] != 1280
        or not len(value)
        or not np.isfinite(value).all()
    ):
        raise ValueError("nonempty finite FP32/FP64 1280-feature matrix required")
    return value.astype(np.float64)


def fit(features, event_ids, expected_train_ids):
    if (
        not isinstance(event_ids, (list, tuple))
        or not event_ids
        or list(event_ids) != list(expected_train_ids)
        or len(set(event_ids)) != len(event_ids)
        or any(not isinstance(i, str) or not i for i in event_ids)
    ):
        raise ValueError("complete unique declared TRAIN IDs in fixed order required")
    if not isinstance(features, (list, tuple)) or len(features) != 2:
        raise ValueError("two TRAIN feature matrices required")
    stats = []
    for value in features:
        x = matrix(value)
        if len(x) != len(event_ids):
            raise ValueError("one feature row per TRAIN event required")
        mean = float(np.mean(x))
        minimum = float(np.min(x))
        maximum = float(np.max(x))
        span = maximum - minimum
        if not math.isfinite(span) or span <= 0:
            raise ValueError("nonconstant TRAIN global view range required")
        stats.append({"mean": mean, "minimum": minimum, "maximum": maximum, "range": span})
    return {
        "schema": "frozen_B0_TRAIN_global_center_range_v1",
        "feature_dimensions": [1280, 1280],
        "TRAIN_events": len(event_ids),
        "TRAIN_ids_sha256": hashlib.sha256(
            json.dumps(list(event_ids), separators=(",", ":")).encode()
        ).hexdigest(),
        "views": stats,
        "fit_subset": "train",
        "clipping": False,
    }


def transform(features, stats):
    if (
        stats.get("schema") != "frozen_B0_TRAIN_global_center_range_v1"
        or stats.get("fit_subset") != "train"
        or stats.get("feature_dimensions") != [1280, 1280]
        or stats.get("clipping") is not False
        or len(stats.get("views", [])) != 2
        or len(features) != 2
    ):
        raise ValueError("frozen TRAIN center/range statistics required")
    results = []
    for value, s in zip(features, stats["views"]):
        if (
            any(
                type(s.get(k)) not in (int, float) or not math.isfinite(s[k])
                for k in ("mean", "minimum", "maximum", "range")
            )
            or s["range"] <= 0
            or s["range"] != s["maximum"] - s["minimum"]
        ):
            raise ValueError("valid nonconstant frozen TRAIN statistics required")
        y = (matrix(value) - s["mean"]) / s["range"]
        if not np.isfinite(y).all():
            raise ValueError("nonfinite transformed features refused")
        results.append(y)
    if len(results[0]) != len(results[1]):
        raise ValueError("paired feature rows required")
    return results
