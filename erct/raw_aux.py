"""Same error-supervised RGB context, raw evidence readout, no correction input."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import ConditionalErrorTransport, sanitize, D, EPS, RHO_LIMIT


class RawSharedAux(nn.Module):
    def __init__(self, seed=17):
        super().__init__()
        reference = ConditionalErrorTransport(seed, "full")
        self.context = reference.context
        self.moments = reference.moments
        # Preserve the corresponding raw/quality coefficients and the first128
        # correction-slot coefficients as the context coefficients; no tuning.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 18000)
            self.classifier = nn.Linear(2 * D + 128 + 12, 2)
        columns = (
            list(range(2 * D)) + list(range(2 * D, 2 * D + 128)) + list(range(3 * D, 3 * D + 12))
        )
        with torch.no_grad():
            self.classifier.weight.copy_(reference.classifier.weight[:, columns])
            self.classifier.bias.copy_(reference.classifier.bias)
        assert sum(p.numel() for p in self.parameters()) == 996506

    def forward(self, features, quality, present, teacher=None):
        parameter = next(self.parameters())
        if parameter.dtype != torch.float32:
            raise ValueError("FP32 auxiliary control required")
        observed, statistics, mask = sanitize(features, quality, present, parameter)
        hidden = F.relu(self.context(torch.cat((observed[0], statistics, mask), 1)))
        mu, logp, logr, bias, rhologit = self.moments(hidden).split(D, 1)
        p = EPS + F.softplus(logp)
        r = EPS + F.softplus(logr)
        rho = RHO_LIMIT * torch.tanh(rhologit)
        c = rho * torch.sqrt(p * r)
        # The class path shares hidden with the error objective, but reads no
        # moments, estimated feature, innovation, gain or transport.
        logits = self.classifier(torch.cat((observed[0], observed[1], hidden, statistics, mask), 1))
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
            both = present.all(1)
            only_rgb = present[:, 0] & ~present[:, 1]
            selected = measurement_nll.clone()
            selected[only_rgb] = prior_nll[only_rgb]
            selected[both] = joint_nll[both]
            nll = selected.mean()
        if not torch.isfinite(logits).all() or (nll is not None and not torch.isfinite(nll)):
            raise RuntimeError("nonfinite auxiliary-control output")
        return {
            "logits": logits,
            "context_hidden": hidden,
            "mu": mu,
            "P": p,
            "R": r,
            "C": c,
            "rho": rho,
            "measurement_bias": bias,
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
        return ce + 0.05 * output["error_NLL"], {
            "CE": ce,
            "error_NLL": output["error_NLL"],
            "NLL_weight": 0.05,
        }
