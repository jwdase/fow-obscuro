"""Full-game tracker coverage audit; labels never enter candidate generation."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

from .common import atomic_bytes, digest, player_history, read_replay, write_json

PHASES = ((0, 40, "0-39"), (40, 80, "40-79"), (80, 120, "80-119"), (120, 10001, "120+"))


def phase(ply: int) -> str:
    return next(name for lower, upper, name in PHASES if lower <= ply < upper)


def array_bytes(count: int) -> int:
    """Compact JSON: 64-character strings, quotes, commas and brackets."""
    return 67 * count + 1 if count else 2


def trace(replay: dict, binary: Path, cap: int, seed: int, side: int, sample_every: int,
          out: Path, fingerprint: str, timeout: int) -> dict:
    game = replay["id"]
    path = out / "traces" / f"{game}-{side}-{seed}.jsonl.gz"
    header = {"type": "trace", "game_id": game, "side": side, "seed": seed,
              "cap": cap, "fingerprint": fingerprint, "plies": len(replay["frames"]) - 1}
    if path.exists():
        with gzip.open(path, "rt") as stream:
            existing = [json.loads(line) for line in stream]
        if existing[0] != header or len(existing) != header["plies"] + 2 or existing[-1].get("type") != "complete":
            raise ValueError(f"cached trace is incomplete or has different settings: {path}")
        return {"path": str(path), "cached": True, "wall_seconds": existing[-1]["wall_seconds"]}
    history = player_history(replay, side, len(replay["frames"]) - 2)
    protocol = []
    for ply, step in enumerate(history):
        emit = 0 if ply % 2 != side else 1 if (ply // 2) % sample_every == 0 else 2
        protocol.append(f"{step['observation']} {step['own_move'] or '-'} {emit}\n")
    rng_seed = int(digest(f"{seed}:{game}:{side}")[:16], 16)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="fow-coverage-") as directory:
        directory = Path(directory)
        labels = directory / "labels.txt"
        # Kept separate from the causal tracker input. The C++ audit observer reads
        # one label only AFTER completing that ply's normal belief update.
        labels.write_text("".join(frame["board"] + "\n" for frame in replay["frames"][:-1]))
        inputs = directory / "observations.txt"
        inputs.write_text("".join(protocol))
        timed_out = threading.Event()
        with inputs.open() as stdin, (directory / "stderr.txt").open("w+") as stderr:
            process = subprocess.Popen([str(binary.resolve()), ("white", "black")[side], str(cap),
                                        str(rng_seed), "--audit-labels", str(labels)],
                                       stdin=stdin, stdout=subprocess.PIPE, stderr=stderr, text=True)
            def expire():
                timed_out.set()
                process.kill()
            timer = threading.Timer(timeout, expire)
            timer.start()
            try:
                with gzip.open(temporary_path, "wt") as output:
                    output.write(json.dumps(header) + "\n")
                    count = 0
                    for line in process.stdout:
                        row = json.loads(line)
                        if row["ply"] != count:
                            raise ValueError("audit bridge output is not contiguous")
                        row["type"] = "step"
                        row["decision"] = count % 2 == side
                        boards = row.pop("boards")
                        if row["decision"]:
                            row["candidate_json_bytes"] = array_bytes(row["candidate_boards"])
                            if (count // 2) % sample_every == 0:
                                if len(boards) != row["candidate_boards"]:
                                    raise ValueError("incomplete serialization sample")
                                payload = json.dumps(boards, separators=(",", ":")).encode()
                                if len(payload) != row["candidate_json_bytes"]:
                                    raise ValueError("candidate size accounting mismatch")
                                row["sample_json_bytes"] = len(payload)
                                row["sample_gzip_bytes"] = len(gzip.compress(payload, mtime=0))
                        output.write(json.dumps(row, separators=(",", ":")) + "\n")
                        count += 1
                    code = process.wait()
                    if code or count != len(history):
                        stderr.seek(0)
                        raise RuntimeError(f"tracker failed for {game}/{side}/{seed}: code={code}, "
                                           f"timeout={timed_out.is_set()}, {stderr.read()[-2000:]}")
                    wall = time.monotonic() - started
                    output.write(json.dumps({"type": "complete", "wall_seconds": wall}) + "\n")
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
                process.wait()
                process.stdout.close()
    temporary_path.replace(path)
    return {"path": str(path), "cached": False, "wall_seconds": wall}


def quantiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    def percentile(q):
        index = (len(ordered) - 1) * q
        low = int(index)
        high = min(low + 1, len(ordered) - 1)
        return ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    return {"count": len(values), "mean": statistics.mean(values), "median": percentile(.5),
            "p95": percentile(.95), "max": max(values), "sum": sum(values)}


def summarize_cap(out: Path, config: dict) -> dict:
    traces = []
    decisions, updates = [], []
    expected = len(config["raw_sha256"]) * len(config["seeds"]) * 2
    for path in sorted((out / "traces").glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        if rows[0]["fingerprint"] != config["fingerprint"] or rows[-1]["type"] != "complete":
            raise ValueError(f"trace provenance mismatch: {path}")
        steps = rows[1:-1]
        ds = [row for row in steps if row["decision"]]
        losses = [row for row in steps if not row["audit_present"]]
        previous = True
        loss_events, regains = [], 0
        for row in steps:
            if previous and not row["audit_present"]:
                loss_events.append({"ply": row["ply"], "capped": row["capped"],
                                    "recovered": row["recovered"], "approximate": row["approximate"]})
            if not previous and row["audit_present"]:
                regains += 1
            previous = row["audit_present"]
        traces.append({**rows[0], "wall_seconds": rows[-1]["wall_seconds"],
                       "decisions": len(ds), "covered": sum(row["audit_present"] for row in ds),
                       "never_lost": not losses, "first_loss": losses[0]["ply"] if losses else None,
                       "loss_events": loss_events, "regains": regains,
                       "final_decision_covered": ds[-1]["audit_present"] if ds else None})
        decisions.extend(ds)
        updates.extend(steps)
    def coverage(rows):
        covered = sum(row["audit_present"] for row in rows)
        return {"decisions": len(rows), "covered": covered, "rate": covered / len(rows) if rows else None}
    samples = [row for row in decisions if "sample_json_bytes" in row]
    sample_raw = sum(row["sample_json_bytes"] for row in samples)
    sample_gzip = sum(row["sample_gzip_bytes"] for row in samples)
    raw_volume = sum(row["candidate_json_bytes"] for row in decisions)
    summary = {"cap": config["cap"], "games": len(config["raw_sha256"]), "seeds": config["seeds"],
               "complete": len(traces) == expected, "traces": len(traces), "expected_traces": expected,
               "coverage": coverage(decisions),
               "phase_coverage": {name: coverage([r for r in decisions if phase(r["ply"]) == name])
                                  for _, _, name in PHASES},
               "seed_coverage": {},
               "exact_decision_coverage": coverage([r for r in decisions if not r["approximate"]]),
               "approximate_decision_coverage": coverage([r for r in decisions if r["approximate"]]),
               "uncapped_missing_observations": sum(not r["audit_present"] and not r["approximate"] for r in updates),
               "never_lost_traces": sum(t["never_lost"] for t in traces),
               "final_decision_covered_traces": sum(bool(t["final_decision_covered"]) for t in traces),
               "loss_events_on_cap": sum(e["capped"] for t in traces for e in t["loss_events"]),
               "loss_events_after_approximation": sum(e["approximate"] for t in traces for e in t["loss_events"]),
               "regain_events": sum(t["regains"] for t in traces),
               "recovery_updates": sum(r["recovered"] for r in updates),
               "capped_updates": sum(r["capped"] for r in updates),
               "update_seconds": quantiles([r["update_seconds"] for r in updates if r["ply"] > 0]),
               "decision_candidates": quantiles([r["candidate_boards"] for r in decisions]),
               "bridge_peak_rss_bytes": max((r["peak_rss_bytes"] for r in updates), default=0),
               "observer_seconds": sum(r["summary_seconds"] for r in updates),
               "trace_wall_seconds": quantiles([t["wall_seconds"] for t in traces]),
               "storage": {"candidate_arrays_json_bytes": raw_volume,
                           "compression_samples": len(samples), "sample_json_bytes": sample_raw,
                           "sample_gzip_bytes": sample_gzip,
                           "sample_compression_ratio": sample_gzip / sample_raw if sample_raw else None,
                           "estimated_candidate_arrays_gzip_bytes": raw_volume * sample_gzip / sample_raw if sample_raw else None,
                           "estimate_note": "sampled compression estimate; candidate arrays only, excludes histories and metadata",
                           "actual_audit_trace_bytes": sum(p.stat().st_size for p in (out / "traces").glob("*.jsonl.gz"))},
               "per_trace": traces}
    for seed in config["seeds"]:
        selected = [t for t in traces if t["seed"] == seed]
        n = sum(t["decisions"] for t in selected)
        summary["seed_coverage"][str(seed)] = {"decisions": n, "covered": sum(t["covered"] for t in selected),
                                             "rate": sum(t["covered"] for t in selected) / n if n else None}
    write_json(out / "summary.json", summary)
    return summary


def run(args):
    paths = sorted(args.replays.glob("*.json.gz")) + sorted(args.replays.glob("*.json"))
    replays = [read_replay(path) for path in paths]
    if not replays or len({r["id"] for r in replays}) != len(replays):
        raise ValueError("need distinct replay IDs")
    config = {"schema": 1, "cap": args.cap, "seeds": args.seeds, "sample_every": args.sample_every,
              "raw_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              "full_games": True, "final_terminal_frame_excluded": True}
    config["fingerprint"] = digest(json.dumps(config, sort_keys=True))
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "config.json").exists() and json.loads((args.out / "config.json").read_text()) != config:
        raise ValueError("output directory belongs to a different audit configuration")
    write_json(args.out / "config.json", config)
    started = time.monotonic()
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(trace, replay, args.binary, args.cap, seed, side,
                               args.sample_every, args.out, config["fingerprint"], args.timeout):
                   (replay["id"], side, seed)
                   for replay in replays for seed in args.seeds for side in (0, 1)}
        for future in as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                failures.append({"trace": futures[future], "error": repr(error)})
                print(json.dumps({"failure": failures[-1]}), flush=True)
    write_json(args.out / "failures.json", failures)
    summary = summarize_cap(args.out, config)
    summary["audit_elapsed_seconds"] = time.monotonic() - started
    write_json(args.out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_trace"}, indent=2), flush=True)
    if failures or not summary["complete"]:
        raise RuntimeError("incomplete audit; inspect failures.json and resume with identical settings")


def compare(args):
    summaries = [json.loads(path.read_text()) for path in sorted(args.root.glob("cap-*/summary.json"))]
    if len(summaries) != 3 or {s["cap"] for s in summaries} != {2048, 8192, 60000} or not all(s["complete"] for s in summaries):
        raise ValueError("need complete audits for caps 2048, 8192, 60000")
    configs = [json.loads((args.root / f"cap-{s['cap']}" / "config.json").read_text()) for s in summaries]
    for key in ("raw_sha256", "seeds", "binary_sha256", "sample_every"):
        if any(config[key] != configs[0][key] for config in configs):
            raise ValueError(f"audit settings differ across caps: {key}")
    summaries.sort(key=lambda s: s["cap"])
    report = ["# Full-game tracker coverage audit", "",
              f"{summaries[0]['games']} games, {len(summaries[0]['seeds'])} seeds, both player perspectives. "
              "All decision plies; the final terminal frame is excluded.", "",
              "| Tracker cap | Decision coverage | Never lost / traces | Final decision coverage | Update mean / p95 (ms) | Candidate JSON (MiB) | Sampled gzip estimate (MiB) |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        report.append(f"| {s['cap']:,} | {s['coverage']['rate']:.2%} | {s['never_lost_traces']}/{s['traces']} | "
                      f"{s['final_decision_covered_traces']/s['traces']:.2%} | "
                      f"{s['update_seconds']['mean']*1000:.2f} / {s['update_seconds']['p95']*1000:.2f} | "
                      f"{s['storage']['candidate_arrays_json_bytes']/2**20:.1f} | "
                      f"{s['storage']['estimated_candidate_arrays_gzip_bytes']/2**20:.1f} |")
    report += ["", "## Coverage by ply", "", "| Cap | 0–39 | 40–79 | 80–119 | 120+ |",
               "| ---: | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        rates = [f"{s['phase_coverage'][name]['rate']:.2%}" if s['phase_coverage'][name]['decisions'] else "—"
                 for _, _, name in PHASES]
        report.append(f"| {s['cap']:,} | " + " | ".join(rates) + " |")
    report += ["", "## Interpretation limits", "",
               "Coverage is board placement membership, merging castling/en-passant variants. "
               "Decision averages contain correlated turns and repeated seeds; they are not independent game trials. "
               "The sample follows the downloader's fixed recent-game selection, rather than a random archive sample.", "",
               "Runtime separates production tracker updates from the read-only audit observer. "
               "Compression uses periodic full-array samples; extrapolated gzip size excludes histories and other metadata. "
               "The audit stores summaries, not the full candidate corpus.", ""]
    atomic_bytes(args.root / "REPORT.md", "\n".join(report).encode())
    write_json(args.root / "comparison.json", [{k: v for k, v in s.items() if k != "per_trace"} for s in summaries])
    print("\n".join(report))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    runner.add_argument("--replays", type=Path, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--binary", type=Path, default=Path("build/belief_candidates"))
    runner.add_argument("--cap", type=int, required=True, choices=(2048, 8192, 60000))
    runner.add_argument("--seeds", type=int, nargs="+", default=[17, 31])
    runner.add_argument("--workers", type=int, default=2)
    runner.add_argument("--sample-every", type=int, default=10)
    runner.add_argument("--timeout", type=int, default=600)
    comparer = sub.add_parser("compare")
    comparer.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "run":
        if min(args.workers, args.sample_every, args.timeout) < 1 or len(set(args.seeds)) != len(args.seeds):
            ap.error("invalid audit limits or duplicate seeds")
        run(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
