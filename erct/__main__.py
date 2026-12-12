"""可见光与近红外双模态分类实验。"""

import argparse
import json
from pathlib import Path
import torch
from .data import GRID, SPLIT_SHA, prepare
from .engine import ROLES
from .training import SEEDS, TrainBank, make_CPU_training_engine


def metrics(logits, y):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite predictions")
    cm = torch.bincount(2 * y + logits.argmax(1), minlength=4).view(2, 2).double()
    recall = cm.diag() / cm.sum(1)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1))
    return dict(
        accuracy=cm.trace().item() / len(y),
        macro_f1=f1.mean().item(),
        healthy_recall=recall[0].item(),
        virus_recall=recall[1].item(),
        confusion=cm.long().tolist(),
    )


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    scores = {}
    present = torch.ones(len(data["labels"]), 2, dtype=torch.bool)
    for j, name in enumerate(GRID):
        result = model(data["features"][j], list(data["quality"][j].unbind(1)), present)
        logits = result["logits"] if isinstance(result, dict) else result
        scores[name] = metrics(logits, data["labels"])
    scores["mean_degraded_f1"] = sum(scores[c]["macro_f1"] for c in GRID if c != "clean") / (
        len(GRID) - 1
    )
    return scores


def run(cache, role, seed, steps, out):
    if cache["split_sha"] != SPLIT_SHA:
        raise ValueError("Use the published development split")
    train = cache["train"]
    bank = TrainBank(**train, teacher=train["features"][0][1])
    engine = make_CPU_training_engine(role, seed, bank)
    while engine.updates < steps:
        engine.run_until(min(engine.updates + 100, steps))
        print(role, seed, engine.updates, engine.last_losses, flush=True)
    report = dict(
        role=role, seed=seed, updates=steps, validation=evaluate(engine.model, cache["validation"])
    )
    weights = {k: v for k, v in cache.items() if k not in ("train", "validation")}
    weights.update(role=role, seed=seed, updates=steps, model=engine.model.state_dict())
    out.mkdir(parents=True, exist_ok=False)
    torch.save(weights, out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out, report["validation"]["mean_degraded_f1"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="从数据压缩包提取训练和验证特征")
    prep.add_argument("--archive", type=Path, required=True)
    prep.add_argument("--weight", type=Path, required=True)
    fit = sub.add_parser("train", help="训练模型并评估原图和十种干扰条件")
    for p in (prep, fit):
        p.add_argument("--cache", type=Path, default=Path("runs/features.pt"))
    fit.add_argument("--roles", nargs="+", choices=ROLES, default=["full"])
    fit.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=[17])
    fit.add_argument("--steps", type=int, default=2330)
    fit.add_argument("--out", type=Path, default=Path("runs/experiments"))
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if a.command == "prepare":
        if a.cache.exists():
            parser.error("缓存已存在，请指定新的 --cache")
        prepare(a.archive, a.weight, a.cache)
        return
    if not 1 <= a.steps <= 2330:
        parser.error("训练步数应为 1 至 2330")
    cache = torch.load(a.cache, map_location="cpu", weights_only=True)
    for role in a.roles:
        for seed in a.seeds:
            out = a.out / role / f"seed{seed}_step{a.steps}"
            if out.exists():
                parser.error(f"{out} 已存在，请指定新的 --out")
            run(cache, role, seed, a.steps, out)


if __name__ == "__main__":
    main()
