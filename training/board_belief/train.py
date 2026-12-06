"""CPU/GPU smoke training, validation selection and one final held-out test."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import time

import torch
from torch.nn import functional as F

from .common import write_json
from .model import BoardRanker, encode_board, encode_history


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        row["encoded_history"] = torch.tensor(encode_history(row["history"]), dtype=torch.long)
        row["encoded_candidates"] = torch.tensor([encode_board(b) for b in row["candidates"]],
                                                  dtype=torch.long).reshape(-1, 64)
    return rows


def batch(rows: list[dict], max_candidates: int, rng: random.Random, device: torch.device):
    """Negatives are sampled only for training. Evaluation scores the complete set."""
    lengths = torch.tensor([len(row["history"]) for row in rows])
    histories = torch.zeros(len(rows), int(lengths.max()), 67, dtype=torch.long)
    candidates, targets = [], []
    for index, row in enumerate(rows):
        histories[index, :lengths[index]] = row["encoded_history"]
        target = row["target"]
        if target < 0:
            raise ValueError("missing target passed to training")
        count = len(row["candidates"])
        if count > max_candidates:
            # Draw K-1 distinct negatives without enumerating all other indices.
            selected = [i if i < target else i + 1
                        for i in rng.sample(range(count - 1), max_candidates - 1)] + [target]
            rng.shuffle(selected)
            candidates.append(row["encoded_candidates"][selected])
            targets.append(selected.index(target))
        else:
            candidates.append(row["encoded_candidates"])
            targets.append(target)
    width = max(len(c) for c in candidates)
    boards = torch.zeros(len(rows), width, 64, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for index, values in enumerate(candidates):
        boards[index, :len(values)] = values
        mask[index, :len(values)] = True
    return (histories.to(device), lengths, torch.tensor([row["side"] for row in rows], device=device),
            boards.to(device), mask.to(device), torch.tensor(targets, device=device))


@torch.no_grad()
def evaluate(model: BoardRanker, rows: list[dict], device: torch.device) -> dict:
    model.eval()
    covered = ambiguous = covered_ambiguous = 0
    nll = uniform_nll = reciprocal_rank = correct = uniform_correct = top5 = 0.0
    started = time.monotonic()
    for row in rows:
        count = len(row["candidates"])
        is_ambiguous = count > 1
        ambiguous += is_ambiguous
        covered += row["target"] >= 0
        if row["target"] < 0 or not is_ambiguous:
            continue
        covered_ambiguous += 1
        history = row["encoded_history"].unsqueeze(0).to(device)
        query = model.encode(history, torch.tensor([history.shape[1]]),
                             torch.tensor([row["side"]], device=device))
        scores = torch.cat([model.score(query, chunk.unsqueeze(0).to(device)).squeeze(0).cpu()
                            for chunk in row["encoded_candidates"].split(512)])
        target_score = scores[row["target"]]
        # Fractional tie metrics: identical logits receive the uniform baseline,
        # rather than benefiting from the candidate list's lexicographic order.
        greater = int((scores > target_score).sum())
        tied = int((scores == target_score).sum())
        correct += 1.0 / tied if greater == 0 else 0.0
        top5 += min(1.0, max(0.0, (5 - greater) / tied))
        reciprocal_rank += sum(1.0 / (greater + i + 1) for i in range(tied)) / tied
        nll += float(torch.logsumexp(scores, 0) - target_score)
        uniform_nll += math.log(count)
        uniform_correct += 1.0 / count
    denom = max(1, covered_ambiguous)
    return {"examples": len(rows), "covered": covered, "coverage": covered / max(1, len(rows)),
            "ambiguous": ambiguous, "covered_ambiguous": covered_ambiguous,
            "conditional_ambiguous_nll": nll / denom,
            "uniform_ambiguous_nll": uniform_nll / denom,
            "conditional_ambiguous_top1": correct / denom,
            "uniform_ambiguous_top1": uniform_correct / denom,
            "conditional_ambiguous_top5": top5 / denom,
            "conditional_ambiguous_mrr": reciprocal_rank / denom,
            "unconditional_ambiguous_top1": correct / max(1, ambiguous),
            "seconds": time.monotonic() - started}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--train-candidates", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.train_candidates < 2:
        ap.error("invalid training limits")
    if (args.out / "run.json").exists():
        raise FileExistsError("run exists; choose a new run directory")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    rows = {split: read_rows(args.data / f"{split}.jsonl.gz") for split in ("train", "validation", "test")}
    games = {split: {row["game_id"] for row in values} for split, values in rows.items()}
    if any(games[a] & games[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("game leakage across splits")
    eligible = [row for row in rows["train"] if row["target"] >= 0 and len(row["candidates"]) > 1]
    if not eligible or any(not any(row["target"] >= 0 and len(row["candidates"]) > 1 for row in rows[s])
                           for s in ("validation", "test")):
        raise ValueError("each split needs covered, ambiguous examples")
    model = BoardRanker().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    run = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "git_revision": revision, "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
           "torch": torch.__version__, "parameters": sum(p.numel() for p in model.parameters()),
           "training_examples": len(eligible), "dataset": json.loads((args.data / "dataset.json").read_text()),
           "initial_validation": evaluate(model, rows["validation"], device)}
    write_json(args.out / "run.json", run)
    print(json.dumps({"initial_validation": run["initial_validation"], "parameters": run["parameters"]}), flush=True)
    best = float("inf")
    with (args.out / "metrics.jsonl").open("w") as log:
        for epoch in range(1, args.epochs + 1):
            model.train()
            rng.shuffle(eligible)
            total_loss = 0.0
            for start in range(0, len(eligible), args.batch_size):
                current = eligible[start:start + args.batch_size]
                history, lengths, side, candidates, mask, targets = batch(current, args.train_candidates, rng, device)
                logits = model(history, lengths, side, candidates).masked_fill(~mask, -torch.inf)
                loss = F.cross_entropy(logits, targets)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(current)
            metrics = {"epoch": epoch, "sampled_training_loss": total_loss / len(eligible),
                       "validation": evaluate(model, rows["validation"], device)}
            log.write(json.dumps(metrics) + "\n")
            log.flush()
            print(json.dumps(metrics), flush=True)
            checkpoint = {"model": model.state_dict(), "model_config": model.config,
                          "optimizer": optimizer.state_dict(), "epoch": epoch,
                          "config": run["config"], "rng": rng.getstate(), "torch_rng": torch.get_rng_state()}
            torch.save(checkpoint, args.out / "last.pt")
            if metrics["validation"]["conditional_ambiguous_nll"] < best:
                best = metrics["validation"]["conditional_ambiguous_nll"]
                torch.save(checkpoint, args.out / "best.pt")
        selected = torch.load(args.out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        final = {"selected_epoch": selected["epoch"], "validation": evaluate(model, rows["validation"], device),
                 "test": evaluate(model, rows["test"], device),
                 "training_fit": evaluate(model, eligible, device)}
        write_json(args.out / "evaluation.json", final)
        print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
