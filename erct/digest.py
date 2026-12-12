"""Lossless model state digest including nested architecture and RNG extra-state."""

import hashlib
import json


def state_digest(state):
    import torch

    digest = hashlib.sha256()

    def tag(value):
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        digest.update(str(len(raw)).encode() + b":" + raw)

    def visit(value):
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            tag(["tensor", str(cpu.dtype), list(cpu.shape)])
            digest.update(cpu.numpy().tobytes())
        elif isinstance(value, dict):
            if any(not isinstance(k, str) for k in value):
                raise ValueError("model state keys must be strings")
            tag(["dict", len(value)])
            for k in sorted(value):
                tag(k)
                visit(value[k])
        elif isinstance(value, (list, tuple)):
            tag([type(value).__name__, len(value)])
            for v in value:
                visit(v)
        elif value is None or type(value) in (str, int, float, bool):
            tag([type(value).__name__, value])
        else:
            raise TypeError("unsupported model-state type " + type(value).__name__)

    visit(state)
    return digest.hexdigest()


def model_digest(model):
    return state_digest(model.state_dict())
