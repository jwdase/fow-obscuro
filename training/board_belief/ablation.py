"""Matched full-history/current-observation runs over streamed 60k candidates."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from .common import atomic_bytes, digest, write_json
from .model import BoardRanker
from .stream_data import CandidateDataset

MODES = ("full-history", "current-observation")


def should_stop(metrics: list[dict], patience: int) -> bool:
    """Stop after patience complete epochs without a strict validation improvement."""
    best = min(metrics, key=lambda row: row["validation"]["conditional_ambiguous_nll"])
    return patience > 0 and metrics[-1]["epoch"] - best["epoch"] >= patience


def training_batch(dataset: CandidateDataset, indices: list[int], mode: str,
                   limit: int, rng: random.Random, device):
    histories, boards, targets, sides = [], [], [], []
    for index in indices:
        row = dataset.rows[index]
        target, count = row["target"], row["count"]
        if target < 0 or count < 2:
            raise ValueError("training requires a covered ambiguous example")
        histories.append(dataset.history(row, mode))
        sides.append(row["side"])
        if count > limit:
            selected = [i if i < target else i + 1 for i in rng.sample(range(count - 1), limit - 1)] + [target]
            rng.shuffle(selected)
            values = dataset.candidates(row)[selected]
            targets.append(selected.index(target))
        else:
            values = dataset.candidates(row)
            targets.append(target)
        # Only selected negatives become int64 tensors. Never decode a full game.
        boards.append(torch.from_numpy(np.array(values, dtype=np.int64, copy=True)))
    lengths = torch.tensor([len(h) for h in histories])
    width = max(len(b) for b in boards)
    history_tensor = torch.zeros(len(indices), int(lengths.max()), 67, dtype=torch.long)
    candidate_tensor = torch.zeros(len(indices), width, 64, dtype=torch.long)
    mask = torch.zeros(len(indices), width, dtype=torch.bool)
    for i, (history, candidates) in enumerate(zip(histories, boards)):
        history_tensor[i, :len(history)] = history
        candidate_tensor[i, :len(candidates)] = candidates
        mask[i, :len(candidates)] = True
    return (history_tensor.to(device), lengths, torch.tensor(sides, device=device),
            candidate_tensor.to(device), mask.to(device), torch.tensor(targets, device=device))


@torch.no_grad()
def evaluate_stream(model, dataset: CandidateDataset, mode: str, device,
                    output: Path | None = None, chunk_size: int = 4096):
    model.eval()
    started = time.monotonic()
    covered = ambiguous = covered_ambiguous = 0
    total_nll = uniform_nll = top1 = top5 = mrr = uniform_top1 = 0.0
    records = []
    for row in dataset.rows:
        count, target = row["count"], row["target"]
        covered += target >= 0
        ambiguous += count > 1
        record = {"game_id": row["game_id"], "ply": row["ply"], "side": row["side"],
                  "candidates": count, "covered": target >= 0}
        if target >= 0 and count > 1:
            covered_ambiguous += 1
            history = dataset.history(row, mode).unsqueeze(0).to(device)
            query = model.encode(history, torch.tensor([history.shape[1]]),
                                 torch.tensor([row["side"]], device=device))
            candidates = dataset.candidates(row)
            chunks = []
            for start in range(0, count, chunk_size):
                values = torch.from_numpy(np.array(candidates[start:start + chunk_size], dtype=np.int64, copy=True))
                chunks.append(model.score(query, values.unsqueeze(0).to(device)).squeeze(0).cpu())
            scores = torch.cat(chunks)
            if not torch.isfinite(scores).all():
                raise ValueError("non-finite evaluation scores")
            target_score = scores[target]
            greater = int((scores > target_score).sum())
            tied = int((scores == target_score).sum())
            credit = 1.0 / tied if greater == 0 else 0.0
            credit5 = min(1.0, max(0.0, (5 - greater) / tied))
            reciprocal = sum(1.0 / (greater + i + 1) for i in range(tied)) / tied
            nll = float(torch.logsumexp(scores, 0) - target_score)
            total_nll += nll
            uniform_nll += math.log(count)
            top1 += credit
            top5 += credit5
            mrr += reciprocal
            uniform_top1 += 1.0 / count
            record.update(nll=nll, uniform_nll=math.log(count), top1=credit, top5=credit5, mrr=reciprocal)
        records.append(record)
    denom = max(1, covered_ambiguous)
    result = {"examples": len(dataset), "covered": covered, "coverage": covered / max(1, len(dataset)),
              "ambiguous": ambiguous, "covered_ambiguous": covered_ambiguous,
              "conditional_ambiguous_nll": total_nll / denom,
              "uniform_ambiguous_nll": uniform_nll / denom,
              "conditional_ambiguous_top1": top1 / denom,
              "uniform_ambiguous_top1": uniform_top1 / denom,
              "conditional_ambiguous_top5": top5 / denom,
              "conditional_ambiguous_mrr": mrr / denom,
              "unconditional_ambiguous_top1": top1 / max(1, ambiguous),
              "seconds": time.monotonic() - started}
    if output:
        atomic_bytes(output, "".join(json.dumps(record) + "\n" for record in records).encode())
    return result


def save_checkpoint(path, model, optimizer, epoch, rng, protocol):
    temporary = path.with_suffix(".pt.tmp")
    torch.save({"model": model.state_dict(), "model_config": model.config,
                "optimizer": optimizer.state_dict(), "epoch": epoch, "rng": rng.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "protocol": protocol}, temporary)
    temporary.replace(path)


def fit(args, mode, seed, datasets, implementation_hash):
    device = torch.device(args.device)
    out = args.out / f"{mode}-seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    protocol = {"mode": mode, "seed": seed, "dataset": datasets["train"].metadata["fingerprint"],
                "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                "train_candidates": args.train_candidates, "model_config": {"hidden": 96, "embedding": 8},
                "implementation_hash": implementation_hash, "torch": torch.__version__, "device": str(device),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None}
    if args.patience:
        protocol["patience"] = args.patience
    if (out / "run.json").exists():
        existing = json.loads((out / "run.json").read_text())
        if existing["protocol"] != protocol:
            raise ValueError("run directory has different protocol/source")
        if (out / "evaluation.json").exists():
            return json.loads((out / "evaluation.json").read_text())
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    model = BoardRanker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start_epoch = 0
    best = float("inf")
    history_metrics = []
    if (out / "last.pt").exists():
        # If interrupted between saving a new best and the last checkpoint, both
        # contain complete epoch state; resume from the newer one.
        checkpoint = max([torch.load(out / name, map_location="cpu", weights_only=False)
                          for name in ("last.pt", "best.pt")], key=lambda state: state["epoch"])
        if checkpoint["protocol"] != protocol:
            raise ValueError("checkpoint protocol mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        rng.setstate(checkpoint["rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history_metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        history_metrics = [row for row in history_metrics if row["epoch"] <= start_epoch]
        best = min(row["validation"]["conditional_ambiguous_nll"] for row in history_metrics)
    else:
        print(json.dumps({"stage": "initial-validation", "mode": mode, "seed": seed}), flush=True)
        initial = evaluate_stream(model, datasets["validation"], mode, device)
        best = initial["conditional_ambiguous_nll"]
        history_metrics = [{"epoch": 0, "validation": initial}]
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        write_json(out / "run.json", {"protocol": protocol, "git_revision": revision,
                                     "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
                                     "parameters": sum(p.numel() for p in model.parameters()),
                                     "torch": torch.__version__, "device": str(device),
                                     "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                                     "training_examples": len(datasets["train"].eligible)})
        atomic_bytes(out / "metrics.jsonl", (json.dumps(history_metrics[0]) + "\n").encode())
        save_checkpoint(out / "best.pt", model, optimizer, 0, rng, protocol)
        save_checkpoint(out / "last.pt", model, optimizer, 0, rng, protocol)
        print(json.dumps({"mode": mode, "seed": seed, **history_metrics[0]}), flush=True)
    atomic_bytes(out / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in history_metrics).encode())
    started = time.monotonic()
    train = datasets["train"]
    # Fresh canonical order each epoch makes resumption and paired sampling exact.
    for epoch in range(start_epoch + 1, args.epochs + 1):
        if should_stop(history_metrics, args.patience):
            break
        epoch_started = time.monotonic()
        model.train()
        order = list(train.eligible)
        rng.shuffle(order)
        loss_sum = 0.0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            history, lengths, side, candidates, mask, targets = training_batch(
                train, indices, mode, args.train_candidates, rng, device)
            logits = model(history, lengths, side, candidates).masked_fill(~mask, -torch.inf)
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * len(indices)
            batch_number = start // args.batch_size + 1
            if args.log_every and (batch_number == 1 or batch_number % args.log_every == 0):
                print(json.dumps({"stage": "training", "mode": mode, "seed": seed,
                                  "epoch": epoch, "batch": batch_number,
                                  "batches": math.ceil(len(order) / args.batch_size),
                                  "sampled_training_loss": loss_sum / (start + len(indices)),
                                  "seconds": time.monotonic() - epoch_started}), flush=True)
        validation = evaluate_stream(model, datasets["validation"], mode, device)
        metrics = {"epoch": epoch, "sampled_training_loss": loss_sum / len(order), "validation": validation,
                   "seconds": time.monotonic() - epoch_started}
        history_metrics.append(metrics)
        atomic_bytes(out / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in history_metrics).encode())
        if validation["conditional_ambiguous_nll"] < best:
            best = validation["conditional_ambiguous_nll"]
            save_checkpoint(out / "best.pt", model, optimizer, epoch, rng, protocol)
        save_checkpoint(out / "last.pt", model, optimizer, epoch, rng, protocol)
        print(json.dumps({"mode": mode, "seed": seed, **metrics}), flush=True)
    selected = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(selected["model"])
    result = {"mode": mode, "seed": seed, "selected_epoch": selected["epoch"],
              "completed_epochs": history_metrics[-1]["epoch"],
              "early_stopped": should_stop(history_metrics, args.patience),
              "training_seconds_this_invocation": time.monotonic() - started,
              "validation": evaluate_stream(model, datasets["validation"], mode, device, out / "validation.jsonl"),
              "test": evaluate_stream(model, datasets["test"], mode, device, out / "test.jsonl")}
    write_json(out / "evaluation.json", result)
    print(json.dumps({"completed": result}), flush=True)
    return result


def paired_report(root: Path, seeds: list[int], metadata: dict):
    results = [json.loads((root / f"{mode}-seed-{seed}/evaluation.json").read_text())
               for seed in seeds for mode in MODES]
    game_to_group = {game: group for group, games in metadata["grouping"]["sequence_groups"].items() for game in games}
    paired_by_game = defaultdict(lambda: [0.0, 0])
    paired_games = set()
    for seed in seeds:
        records = {}
        for mode in MODES:
            records[mode] = {}
            for line in (root / f"{mode}-seed-{seed}/test.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "nll" in row:
                    records[mode][row["game_id"], row["ply"], row["side"]] = row
        if records[MODES[0]].keys() != records[MODES[1]].keys():
            raise ValueError("unpaired held-out examples")
        for key, history in records[MODES[0]].items():
            current = records[MODES[1]][key]
            if history["candidates"] != current["candidates"]:
                raise ValueError("models saw different candidates")
            group = game_to_group[key[0]]
            paired_games.add(key[0])
            paired_by_game[group][0] += history["nll"] - current["nll"]
            paired_by_game[group][1] += 1
    values = list(paired_by_game.values())
    delta = sum(v[0] for v in values) / sum(v[1] for v in values)
    rng = random.Random(20261206)
    bootstrap = []
    for _ in range(2000):
        sample = [values[rng.randrange(len(values))] for _ in values]
        bootstrap.append(sum(v[0] for v in sample) / sum(v[1] for v in sample))
    bootstrap.sort()
    comparison = {"runs": results, "primary": "conditional ambiguous NLL; lower is better",
                  "history_minus_current_nll": delta, "game_group_bootstrap_95_interval": [bootstrap[49], bootstrap[1949]],
                  "bootstrap_note": "paired resampling of whole test game groups; exact duplicate games remain together",
                  "paired_test_games": len(paired_games), "paired_test_groups": len(values), "seeds": seeds}
    write_json(root / "comparison.json", comparison)
    lines = ["# History ablation at 60,000 tracker positions", "",
             "Shared candidates and splits; identical architecture, optimizer budgets, and paired training seeds. "
             "Current-observation input contains one observation and side only. Both models inherit information "
             "from the history-filtered tracker candidate set.", "",
             "| Input | Seed | Selected epoch | Test NLL | Test top-1 | Test top-5 | Coverage | Uniform NLL |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for result in results:
        test = result["test"]
        lines.append(f"| {result['mode']} | {result['seed']} | {result['selected_epoch']} | "
                     f"{test['conditional_ambiguous_nll']:.4f} | {test['conditional_ambiguous_top1']:.2%} | "
                     f"{test['conditional_ambiguous_top5']:.2%} | {test['coverage']:.2%} | {test['uniform_ambiguous_nll']:.4f} |")
    lines += ["", f"Paired full-history minus current-only NLL: **{delta:+.4f}**; "
              f"game-group-bootstrap 95% interval **[{bootstrap[49]:+.4f}, {bootstrap[1949]:+.4f}]**. "
              "Negative favors history. This interval is conditional on the trained seeds and sampled games.", "",
              "Ranking metrics exclude missing targets and single-candidate positions. Coverage and unconditional "
              "accuracy are recorded separately. Checkpoints are selected using validation NLL only; test games "
              "are evaluated after selection. These are offline prediction results, not Elo measurements.", ""]
    atomic_bytes(root / "REPORT.md", "\n".join(lines).encode())
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 31, 47])
    ap.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=0, help="validation early stopping; zero disables")
    ap.add_argument("--log-every", type=int, default=0, help="print training progress every N batches")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--train-candidates", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    if (min(args.epochs, args.batch_size, args.threads) < 1 or args.train_candidates < 2
            or min(args.patience, args.log_every) < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.modes)) != len(args.modes)):
        ap.error("invalid training settings")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    datasets = {split: CandidateDataset(args.data, split) for split in ("train", "validation", "test")}
    validation = json.loads((args.data / "validation.json").read_text())
    if not validation.get("passed") or validation["dataset_fingerprint"] != datasets["train"].metadata["fingerprint"]:
        raise ValueError("dataset needs a matching successful validation report")
    if any(not dataset.eligible for dataset in datasets.values()):
        raise ValueError("each split needs covered ambiguous decisions")
    implementation_hash = digest("".join(hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                         for name in ("ablation.py", "stream_data.py", "model.py")))
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        results = []
        for index, seed in enumerate(args.seeds):
            for mode in args.modes if index % 2 == 0 else tuple(reversed(args.modes)):
                results.append(fit(args, mode, seed, datasets, implementation_hash))
        if set(args.modes) == set(MODES):
            paired_report(args.out, args.seeds, datasets["train"].metadata)
        else:
            write_json(args.out / "summary.json", {"runs": results,
                       "dataset_fingerprint": datasets["train"].metadata["fingerprint"]})
    finally:
        for dataset in datasets.values():
            dataset.close()


if __name__ == "__main__":
    main()
