"""Resumable behavior cloning with frozen expert selection and final-only test use."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch.nn import functional as F

from training.board_belief.common import digest, write_json
from .data import ACTIONS, VOCAB_HASH, load_rows
from .model import ObservationPolicy, TOKENS


def tensors(rows):
    return {"observation": torch.tensor([[TOKENS[c] for c in r["observation"]] for r in rows]),
            **{k: torch.tensor([r[k] for r in rows]) for k in ("side", "target", "expert", "ply")}}


def subset(data, indices):
    return {key: value[indices] for key, value in data.items()}


@torch.no_grad()
def evaluate(model, data, device, batch_size=512, prior=None):
    if model is not None:
        model.eval()
    started = time.monotonic()
    accum = {key: [0, 0., 0., 0.] for key in ("all", "expert", "all_ply_ge_20", "expert_ply_ge_20")}
    for start in range(0, len(data["target"]), batch_size):
        batch = {k: v[start:start + batch_size].to(device) for k, v in data.items()}
        target = batch["target"]
        logits = model(batch["observation"], batch["side"]) if model is not None else prior.to(device).expand(len(target), -1)
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite policy logits")
        nll = F.cross_entropy(logits, target, reduction="none")
        target_scores = logits.gather(1, target[:, None])
        greater = (logits > target_scores).sum(1)
        tied = (logits == target_scores).sum(1)
        top1 = (greater == 0) / tied
        top5 = ((5 - greater) / tied).clamp(0, 1)
        expert, late = batch["expert"].bool(), batch["ply"] >= 20
        masks = {"all": torch.ones_like(expert), "expert": expert,
                 "all_ply_ge_20": late, "expert_ply_ge_20": expert & late}
        for key, mask in masks.items():
            accum[key][0] += int(mask.sum())
            for i, values in enumerate((nll, top1, top5), 1):
                accum[key][i] += float(values[mask].sum())
    return {**{k: {"examples": v[0], "nll": v[1] / v[0] if v[0] else None,
                   "top1": v[2] / v[0] if v[0] else None, "top5": v[3] / v[0] if v[0] else None}
               for k, v in accum.items()}, "seconds": time.monotonic() - started}


def save(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def stopped(history, patience):
    best = min(history, key=lambda r: r["validation"]["expert"]["nll"])
    return patience > 0 and history[-1]["epoch"] - best["epoch"] >= patience


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.0003)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="capped pilot; never reads test examples")
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--max-eval", type=int, default=1000)
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.max_train, args.max_eval) < 1 or args.patience < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("invalid training settings")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(args.device)
    metadata = json.loads((args.data / "dataset.json").read_text())
    validation = json.loads((args.data / "validation.json").read_text())
    if not validation.get("passed") or validation["fingerprint"] != metadata["fingerprint"]:
        raise ValueError("a matching successful data validation is required")
    if metadata["actions"] != ACTIONS or metadata["config"]["vocab_sha256"] != VOCAB_HASH:
        raise ValueError("action vocabulary mismatch")
    for filename, checksum in metadata["files"].items():
        if hashlib.sha256((args.data / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError("policy data file changed")
    train_rows = [r for r in load_rows(args.data, "train") if r["expert"]]
    validation_rows = load_rows(args.data, "validation")
    if args.smoke:
        sampler = random.Random(991)
        train_rows = sampler.sample(train_rows, min(args.max_train, len(train_rows)))
        validation_rows = sampler.sample(validation_rows, min(args.max_eval, len(validation_rows)))
    train, val = tensors(train_rows), tensors(validation_rows)
    del train_rows, validation_rows
    if not len(train["target"]) or not val["expert"].any():
        raise ValueError("expert training and validation examples are required")
    source_hash = digest("".join(hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                 for name in ("data.py", "model.py", "train.py")))
    protocol = {"dataset": metadata["fingerprint"], "source": source_hash, "vocab": VOCAB_HASH,
                "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                "batch_size": args.batch_size, "lr": args.lr, "weight_decay": 0.01,
                "label_smoothing": 0.05, "device": args.device, "torch": torch.__version__,
                "smoke": args.smoke, "max_train": args.max_train if args.smoke else None,
                "max_eval": args.max_eval if args.smoke else None}
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "run.json").exists():
        if json.loads((args.out / "run.json").read_text())["protocol"] != protocol:
            raise ValueError("run has different protocol/source")
        if (args.out / "evaluation.json").exists():
            print((args.out / "evaluation.json").read_text(), flush=True)
            return
    model = ObservationPolicy().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    # Frequency baseline uses expert training moves only, with fixed +1 smoothing.
    prior = torch.tensor(metadata["training_action_counts"], dtype=torch.float32).add(1).log()
    if (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        if state["protocol"] != protocol:
            raise ValueError("checkpoint protocol mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        rng.setstate(state["rng"])
        history = state["history"]
        best_model, best_epoch, best_loss = state["best_model"], state["best_epoch"], state["best_loss"]
    else:
        write_json(args.out / "run.json", {"protocol": protocol, "model_config": model.config,
                   "parameters": sum(p.numel() for p in model.parameters()), "training_examples": len(train["target"]),
                   "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
                   "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None})
        history = [{"epoch": 0, "validation": evaluate(model, val, device)}]
        best_loss, best_epoch, best_model = history[0]["validation"]["expert"]["nll"], 0, cpu_state(model)

    def checkpoint():
        save(args.out / "last.pt", {"protocol": protocol, "model": model.state_dict(),
             "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
             "rng": rng.getstate(), "history": history, "best_model": best_model,
             "best_epoch": best_epoch, "best_loss": best_loss})
        # Best weights are also inside last.pt, making interrupted multi-file writes safe.
        save(args.out / "best.pt", {"model": best_model, "model_config": model.config,
             "epoch": best_epoch, "protocol": protocol, "actions": ACTIONS})
        write_json(args.out / "metrics.json", history)

    checkpoint()
    print(json.dumps({"stage": "start", "epoch": history[-1]["epoch"], "train_examples": len(train["target"]),
                      "validation": history[-1]["validation"]}), flush=True)
    for epoch in range(history[-1]["epoch"] + 1, args.epochs + 1):
        if stopped(history, args.patience):
            break
        started = time.monotonic()
        order = list(range(len(train["target"])))
        rng.shuffle(order)
        model.train()
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = subset(train, order[start:start + args.batch_size])
            logits = model(batch["observation"].to(device), batch["side"].to(device))
            loss = F.cross_entropy(logits, batch["target"].to(device), label_smoothing=0.05)
            if not torch.isfinite(loss):
                raise ValueError("non-finite policy loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch["target"])
        metrics = {"epoch": epoch, "training_loss": total_loss / len(order),
                   "validation": evaluate(model, val, device), "seconds": time.monotonic() - started}
        history.append(metrics)
        score = metrics["validation"]["expert"]["nll"]
        if score < best_loss:
            best_loss, best_epoch, best_model = score, epoch, cpu_state(model)
        checkpoint()
        print(json.dumps(metrics), flush=True)
    model.load_state_dict(best_model)
    result = {"selected_epoch": best_epoch, "completed_epochs": history[-1]["epoch"],
              "early_stopped": stopped(history, args.patience), "smoke": args.smoke,
              "validation": evaluate(model, val, device),
              "frequency_baseline_validation": evaluate(None, val, device, prior=prior)}
    if not args.smoke:
        test = tensors(load_rows(args.data, "test"))
        result["test"] = evaluate(model, test, device)
        result["frequency_baseline_test"] = evaluate(None, test, device, prior=prior)
    write_json(args.out / "evaluation.json", result)
    print(json.dumps({"completed": result}), flush=True)


if __name__ == "__main__":
    main()
