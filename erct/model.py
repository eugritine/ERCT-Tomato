"""ERCT: retain the measurement alongside a learned correction.

Correlated Gaussian calculations are established primitives, not new theory.
The moment generator sees RGB and low-dimensional physical quality only; it
never conditions its error density on the complete observed NIR feature.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F

D = 1280
QUALITY = 5
EPS = 1e-4
RHO_LIMIT = 0.95


def sanitize(features, quality, present, parameter):
    if (
        not isinstance(present, torch.Tensor)
        or present.dtype != torch.bool
        or present.device != parameter.device
        or present.ndim != 2
        or present.shape[1] != 2
        or not len(present)
        or not present.any(1).all()
    ):
        raise ValueError("one nonempty physical two-view mask per event required")
    if (
        not isinstance(features, (tuple, list))
        or not isinstance(quality, (tuple, list))
        or len(features) != 2
        or len(quality) != 2
    ):
        raise ValueError("two feature and quality slots required")
    n = len(present)
    packed = []
    statistics = []
    for index in range(2):
        keep = present[:, index]
        x = parameter.new_zeros((n, D))
        q = parameter.new_zeros((n, QUALITY))
        if keep.any():
            for value, width in [(features[index], D), (quality[index], QUALITY)]:
                if (
                    not isinstance(value, torch.Tensor)
                    or value.dtype != torch.float32
                    or value.device != parameter.device
                    or value.shape != (n, width)
                    or not torch.isfinite(value[keep]).all()
                ):
                    raise ValueError(
                        "finite observed FP32 features and quality on model device required"
                    )
            x[keep] = features[index][keep]
            q[keep] = quality[index][keep]
        packed.append(x)
        statistics.append(q)
    return packed, torch.cat(statistics, 1), present.float()


class ConditionalErrorTransport(nn.Module):
    def __init__(self, seed=17, variant="full"):
        super().__init__()
        if variant not in ("full", "zero_C_widened", "mean_only", "no_NLL"):
            raise ValueError("fixed candidate or declared control required")
        self.variant = variant
        hidden = 154 if variant == "zero_C_widened" else 128
        blocks = 4 if variant == "zero_C_widened" else 5
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.context = nn.Linear(D + 12, hidden)
            self.moments = nn.Linear(hidden, blocks * D)
            self.classifier = nn.Linear((2 if variant == "mean_only" else 3) * D + 12, 2)
            nn.init.normal_(self.moments.weight, std=1e-3)
            nn.init.zeros_(self.moments.bias)
            with torch.no_grad():
                self.moments.bias[D : 3 * D].fill_(-4.0)
                if blocks == 5:
                    self.moments.weight[4 * D :].zero_()

    def forward(self, features, quality, present, teacher=None):
        parameter = next(self.parameters())
        if parameter.dtype != torch.float32:
            raise ValueError("FP32 candidate required")
        observed, statistics, mask = sanitize(features, quality, present, parameter)
        # No full NIR measurement/innovation enters this density context.
        context = torch.cat((observed[0], statistics, mask), 1)
        chunks = self.moments(F.relu(self.context(context))).split(D, 1)
        mu, logp, logr, bias = chunks[:4]
        p = EPS + F.softplus(logp)
        r = EPS + F.softplus(logr)
        rho = RHO_LIMIT * torch.tanh(chunks[4]) if len(chunks) == 5 else torch.zeros_like(p)
        c = rho * torch.sqrt(p * r)
        s = p + r - 2 * c
        gain = (p - c) / s
        both = present.all(1)
        only_rgb = present[:, 0] & ~present[:, 1]
        estimate = observed[1].clone()
        estimate[both] = mu[both] + gain[both] * (observed[1][both] - bias[both] - mu[both])
        estimate[only_rgb] = mu[only_rgb]
        transport = estimate - observed[1]
        classifier_input = (
            torch.cat((observed[0], estimate, statistics, mask), 1)
            if self.variant == "mean_only"
            else torch.cat((observed[0], observed[1], transport, statistics, mask), 1)
        )
        logits = self.classifier(classifier_input)
        nll = None
        if teacher is not None:
            if (
                not isinstance(teacher, torch.Tensor)
                or teacher.dtype != torch.float32
                or teacher.device != parameter.device
                or teacher.shape != mu.shape
                or not torch.isfinite(teacher).all()
            ):
                raise ValueError("finite fixed clean TRAIN NIR teacher features required")
            target = teacher.detach()
            ep = mu - target
            em = observed[1] - bias - target
            prior_nll = 0.5 * (ep.square() / p + torch.log(p) + math.log(2 * math.pi))
            measurement_nll = 0.5 * (em.square() / r + torch.log(r) + math.log(2 * math.pi))
            standardized_p = ep / torch.sqrt(p)
            standardized_r = em / torch.sqrt(r)
            joint_nll = 0.5 * (
                (
                    standardized_p.square()
                    + standardized_r.square()
                    - 2 * rho * standardized_p * standardized_r
                )
                / (1 - rho.square())
                + torch.log(p)
                + torch.log(r)
                + torch.log1p(-rho.square())
                + 2 * math.log(2 * math.pi)
            )
            selected = measurement_nll.clone()
            selected[only_rgb] = prior_nll[only_rgb]
            selected[both] = joint_nll[both]
            nll = selected.mean()
        if (
            not torch.isfinite(logits).all()
            or not torch.isfinite(estimate).all()
            or (nll is not None and not torch.isfinite(nll))
        ):
            raise RuntimeError("nonfinite candidate output")
        return {
            "logits": logits,
            "estimate": estimate,
            "transport": transport,
            "mu": mu,
            "P": p,
            "R": r,
            "C": c,
            "rho": rho,
            "measurement_bias": bias,
            "gain": gain,
            "error_NLL": nll,
        }

    def loss(self, features, quality, present, labels, teacher):
        output = self(features, quality, present, teacher)
        if (
            labels.dtype != torch.int64
            or labels.shape != (len(present),)
            or not ((labels == 0) | (labels == 1)).all()
        ):
            raise ValueError("binary cohort labels required")
        ce = F.cross_entropy(output["logits"], labels)
        weight = 0.0 if self.variant == "no_NLL" else 0.05
        loss = ce + weight * output["error_NLL"]
        return loss, {"CE": ce, "error_NLL": output["error_NLL"], "NLL_weight": weight}


class RawCapacityMLP(nn.Module):
    def __init__(self, seed=17):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.first = nn.Linear(2 * D + 12, 388)
            self.last = nn.Linear(388, 2)

    def forward(self, features, quality, present):
        observed, statistics, mask = sanitize(features, quality, present, next(self.parameters()))
        return self.last(F.relu(self.first(torch.cat((*observed, statistics, mask), 1))))
