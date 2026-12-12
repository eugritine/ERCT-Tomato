"""Full-batch training, deterministic replay and optimizer state."""

import copy, math, random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .model import ConditionalErrorTransport, RawCapacityMLP, sanitize, D
from .digest import state_digest
from .raw_aux import RawSharedAux

ROLES = (
    "full",
    "zero_C_widened",
    "mean_only",
    "no_NLL",
    "raw_capacity",
    "raw_concat",
    "RGB_only",
    "NIR_only",
    "raw_shared_aux",
)
PARAMETERS = (998810, 1000428, 996250, 998810, 999102, 5146, 2562, 2562, 996506)
ERROR_ROLES = frozenset(ROLES[:4] + ("raw_shared_aux",))


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (str, int, bool)


class LinearControl(nn.Module):
    def __init__(self, seed, role):
        super().__init__()
        self.role = role
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layer = nn.Linear(2 * D + 12 if role == "raw_concat" else D, 2)

    def forward(self, features, quality, present):
        parameter = next(self.parameters())
        if self.role == "raw_concat":
            observed, q, mask = sanitize(features, quality, present, parameter)
            value = torch.cat((*observed, q, mask), 1)
        else:
            if (
                present.dtype != torch.bool
                or present.ndim != 2
                or present.shape[1] != 2
                or not len(present)
                or not present.any(1).all()
            ):
                raise ValueError("nonempty physical availability required")
            view = 0 if self.role == "RGB_only" else 1
            keep = present[:, view]
            value = parameter.new_zeros((len(present), D))
            if keep.any():
                x = features[view]
                if (
                    x.dtype != torch.float32
                    or x.shape != value.shape
                    or x.device != parameter.device
                    or not torch.isfinite(x[keep]).all()
                ):
                    raise ValueError("finite observed single-view features required")
                value[keep] = x[keep]
        return self.layer(value)


def build_model(role, seed):
    if role not in ROLES or type(seed) is not int:
        raise ValueError("fixed role and integer seed required")
    if role == "raw_shared_aux":
        model = RawSharedAux(seed)
    elif role in ROLES[:4]:
        model = ConditionalErrorTransport(seed, role)
    elif role == "raw_capacity":
        model = RawCapacityMLP(seed)
    else:
        model = LinearControl(seed, role)
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS[ROLES.index(role)]
    return model


class Engine:
    def __init__(self, role, seed, bank, device="cpu"):
        self.data = bank.on(device)
        self.model = build_model(role, seed).to(device).train()
        self.role = role
        self.updates = 0
        self.stable = True
        self.last_losses = None
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=1e-4, weight_decay=1e-4, amsgrad=True
        )
        self.identity = {
            "schema": "conditional_transport_fullbatch_engine_v2",
            "role": role,
            "seed": seed,
            "inputs": copy.deepcopy(bank.identity),
            "total_updates": 2330,
            "condition_cycle": [0, 1, 2],
            "physical_training_policy": "both_observed_before_method_specific_losses",
            "optimizer": "Adam_AMSGrad_lr1e-4_wd1e-4_constant",
            "precision": "FP32",
            "model_variant_parameters": sum(p.numel() for p in self.model.parameters()),
            "error_NLL_weight": (
                0.05 if role in ("full", "zero_C_widened", "mean_only", "raw_shared_aux") else 0.0
            ),
        }

    def advance(self):
        if (
            not self.stable
            or self.updates >= 2330
            or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
        ):
            raise ValueError("one stable unfinished autograd transaction required")
        self.stable = False
        condition = self.updates % 3
        data = self.data
        features = data["features"][condition]
        quality = [data["quality"][condition, :, v] for v in (0, 1)]
        present = torch.ones(
            (len(data["labels"]), 2), dtype=torch.bool, device=data["labels"].device
        )
        self.optimizer.zero_grad(set_to_none=True)
        if self.role in ERROR_ROLES:
            loss, terms = self.model.loss(
                features, quality, present, data["labels"], data["teacher"]
            )
            ce = terms["CE"]
            nll = terms["error_NLL"]
        else:
            loss = F.cross_entropy(self.model(features, quality, present), data["labels"])
            ce = loss
            nll = None
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite training objective")
        loss.backward()
        if any(p.grad is None or not torch.isfinite(p.grad).all() for p in self.model.parameters()):
            raise RuntimeError("complete finite gradient slots required")
        self.optimizer.step()
        if not finite(self.model.state_dict()) or not finite(self.optimizer.state_dict()):
            raise RuntimeError("nonfinite parameters or Adam state")
        self.updates += 1
        self.last_losses = {
            "total": float(loss.detach()),
            "CE": float(ce.detach()),
            "error_NLL": None if nll is None else float(nll.detach()),
        }
        self.stable = True
        return {
            "complete_optimizer_updates": self.updates,
            "condition_index": condition,
            "TRAIN_events": len(data["labels"]),
        }

    def run_until(self, target):
        if type(target) is not int or not self.updates <= target <= 2330:
            raise ValueError("forward-only fixed endpoint required")
        while self.updates < target:
            self.advance()

    def snapshot(self):
        if not self.stable:
            raise ValueError("partial or failed transaction cannot be checkpointed")
        n = np.random.get_state()
        return {
            "schema": "conditional_transport_engine_state_v2",
            "identity": copy.deepcopy(self.identity),
            "complete_optimizer_updates": self.updates,
            "next_condition_index": self.updates % 3,
            "last_losses": copy.deepcopy(self.last_losses),
            "model": cpu_tree(self.model.state_dict()),
            "gradients": {name: cpu_tree(p.grad) for name, p in self.model.named_parameters()},
            "optimizer": cpu_tree(self.optimizer.state_dict()),
            "RNG": {
                "Python": random.getstate(),
                "NumPy": [n[0], n[1].tolist(), n[2], n[3], n[4]],
                "Torch_CPU": torch.get_rng_state().clone(),
                "Torch_CUDA": (
                    cpu_tree(torch.cuda.get_rng_state_all())
                    if torch.cuda.is_initialized()
                    else None
                ),
            },
        }

    def signature(self):
        value = self.snapshot()
        value["optimizer"]["state"] = [
            [k, v] for k, v in sorted(value["optimizer"]["state"].items())
        ]
        return state_digest(value)

    def restore(self, payload):
        if not self.stable:
            raise ValueError("a failed in-process transaction cannot be retried")
        keys = {
            "schema",
            "identity",
            "complete_optimizer_updates",
            "next_condition_index",
            "last_losses",
            "model",
            "gradients",
            "optimizer",
            "RNG",
        }
        if (
            not isinstance(payload, dict)
            or set(payload) != keys
            or payload["schema"] != "conditional_transport_engine_state_v2"
            or payload["identity"] != self.identity
        ):
            raise ValueError("exact engine and input identity required")
        step = payload["complete_optimizer_updates"]
        if (
            type(step) is not int
            or not 0 <= step <= 2330
            or payload["next_condition_index"] != step % 3
        ):
            raise ValueError("complete optimizer and condition counters required")
        last = payload["last_losses"]
        if step == 0:
            if last is not None:
                raise ValueError("initial state cannot have prior objective values")
        elif (
            not isinstance(last, dict)
            or set(last) != {"total", "CE", "error_NLL"}
            or not finite(last)
            or type(last["total"]) is not float
            or type(last["CE"]) is not float
            or last["CE"] < 0
            or (last["error_NLL"] is None) != (self.role not in ERROR_ROLES)
        ):
            raise ValueError("finite last-transaction objective metadata required")
        current = self.model.state_dict()
        saved = payload["model"]
        params = list(self.model.named_parameters())
        if not isinstance(saved, dict) or set(saved) != set(current):
            raise ValueError("complete model keys required")
        for name, value in current.items():
            proposed = saved[name]
            if (
                not isinstance(proposed, torch.Tensor)
                or proposed.device.type != "cpu"
                or proposed.dtype != value.dtype
                or proposed.shape != value.shape
                or not torch.isfinite(proposed).all()
            ):
                raise ValueError("finite matching CPU model checkpoint tensors required")
        gradients = payload["gradients"]
        if not isinstance(gradients, dict) or set(gradients) != {name for name, _ in params}:
            raise ValueError("complete named gradient slots required")
        for name, p in params:
            g = gradients[name]
            if (g is None) != (step == 0):
                raise ValueError("gradient presence must match complete step")
            if g is not None and (
                not isinstance(g, torch.Tensor)
                or g.device.type != "cpu"
                or g.dtype != p.dtype
                or g.shape != p.shape
                or not torch.isfinite(g).all()
            ):
                raise ValueError("finite complete CPU gradients required")
        opt = payload["optimizer"]
        pristine = self.optimizer.state_dict()
        if (
            not isinstance(opt, dict)
            or set(opt) != set(pristine)
            or opt["param_groups"] != pristine["param_groups"]
            or set(opt["state"]) != (set(range(len(params))) if step else set())
        ):
            raise ValueError("fixed Adam AMSGrad groups/order/state required")
        for index, state in opt["state"].items():
            if (
                not isinstance(state, dict)
                or set(state) != {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
                or not finite(state)
            ):
                raise ValueError("complete finite AMSGrad state required")
            counter = state["step"]
            p = params[index][1]
            if (
                not isinstance(counter, torch.Tensor)
                or counter.device.type != "cpu"
                or counter.numel() != 1
                or counter.dtype != torch.float32
                or counter.item() != step
            ):
                raise ValueError("matching Adam step required")
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state[key]
                if (
                    not isinstance(value, torch.Tensor)
                    or value.device.type != "cpu"
                    or value.shape != p.shape
                    or value.dtype != p.dtype
                ):
                    raise ValueError("matching CPU Adam moment tensors required")
            if (state["exp_avg_sq"] < 0).any() or (
                state["max_exp_avg_sq"] < state["exp_avg_sq"]
            ).any():
                raise ValueError("valid nonnegative AMSGrad moments required")
        rng = payload["RNG"]
        if not isinstance(rng, dict) or set(rng) != {"Python", "NumPy", "Torch_CPU", "Torch_CUDA"}:
            raise ValueError("complete three-library RNG state required")
        try:
            if (
                not isinstance(rng["Python"], tuple)
                or len(rng["Python"]) != 3
                or rng["Python"][0] != 3
            ):
                raise ValueError("current Python RNG encoding required")
            random.Random(0).setstate(rng["Python"])
            n = rng["NumPy"]
            if (
                not isinstance(n, list)
                or len(n) != 5
                or n[0] != "MT19937"
                or not isinstance(n[1], list)
                or len(n[1]) != 624
                or any(type(x) is not int or not 0 <= x < 2**32 for x in n[1])
                or type(n[2]) is not int
                or not 0 <= n[2] <= 624
                or n[3] not in (0, 1)
                or type(n[4]) is not float
                or not math.isfinite(n[4])
            ):
                raise ValueError("canonical NumPy RNG required")
            np_state = (n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4])
            np.random.RandomState(0).set_state(np_state)
            cpu = rng["Torch_CPU"]
            if (
                not isinstance(cpu, torch.Tensor)
                or cpu.device.type != "cpu"
                or cpu.dtype != torch.uint8
                or cpu.shape != torch.get_rng_state().shape
            ):
                raise ValueError("matching CPU Torch RNG required")
            torch.Generator(device="cpu").set_state(cpu)
        except Exception as error:
            raise ValueError("invalid serialized RNG") from error
        device = next(self.model.parameters()).device
        if device.type == "cuda":
            if not torch.cuda.is_initialized() or rng["Torch_CUDA"] is None:
                raise ValueError("external admission and CUDA RNG required")
            live = torch.cuda.get_rng_state_all()
            proposed = rng["Torch_CUDA"]
            if (
                not isinstance(proposed, list)
                or len(proposed) != len(live)
                or any(
                    not isinstance(b, torch.Tensor)
                    or b.device.type != "cpu"
                    or b.dtype != torch.uint8
                    or a.shape != b.shape
                    for a, b in zip(live, proposed)
                )
            ):
                raise ValueError("matching admitted CUDA topology required")
        elif rng["Torch_CUDA"] is not None:
            raise ValueError("CPU recovery cannot silently discard CUDA RNG")
        # No model/optimizer/global-RNG mutation occurs before all validations.
        self.model.load_state_dict(saved, strict=True)
        self.optimizer.load_state_dict(opt)
        for name, p in params:
            p.grad = None if gradients[name] is None else gradients[name].to(p.device).clone()
        random.setstate(rng["Python"])
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        if rng["Torch_CUDA"] is not None:
            torch.cuda.set_rng_state_all(rng["Torch_CUDA"])
        self.updates = step
        self.last_losses = copy.deepcopy(last)
        self.stable = True
