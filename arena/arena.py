#!/usr/bin/env python3
"""Local Fog-of-War arena: many games between two bots, mirroring the course server.

Each game is played by the course's own referee (referee/referee.py, unmodified),
so rules, clocks, protocol checks and replay JSON are exactly the arena's. On top
of it this script adds what the server's sandbox provides:

  * Turn isolation: a bot's whole process tree (threads, Stockfish children, ...)
    is SIGSTOPped after `ready` and after each move, and resumed on its turn, so a
    bot cannot think on the opponent's time. Observations are buffered meanwhile,
    exactly as the referee does when given a turn controller.
  * CPU layout: the referees run on their own physical core(s); each concurrent
    game gets its own two physical cores (four hardware threads) that both of its
    bots share, as on the server ("both bots in a game share the same cores").
    --isolate-bots gives each bot two cores of its own instead.
  * Memory: a watchdog kills a bot whose process tree exceeds --memory-gb RSS
    (server limit: 4 GiB per bot); the referee then scores it as having exited.

Example (inside the SLURM allocation):
  srun --jobid=JOB --overlap .venv/bin/python arena/arena.py \
      --a 'obscuro=bot/run.sh' --b 'baseline=.venv/bin/python referee/baseline.py' \
      --games 40 --parallel 3 --out results/obscuro-vs-baseline
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
REFEREE_DIR = ROOT / 'referee'


# ---------------------------------------------------------------- CPU topology
def physical_cores(cpus: list[int]) -> list[list[int]]:
    """Group the allowed CPUs into physical cores (hyperthread siblings together)."""
    groups: dict[tuple, list[int]] = {}
    for cpu in cpus:
        base = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            key = (int((base / 'physical_package_id').read_text()), int((base / 'core_id').read_text()))
        except OSError:
            key = ('cpu', cpu)
        groups.setdefault(key, []).append(cpu)
    return [sorted(v) for v in sorted(groups.values(), key=lambda g: min(g))]


def plan_cpus(args) -> tuple[list[int], list[tuple[list[int], list[int]]]]:
    allowed = sorted(os.sched_getaffinity(0))
    cores = physical_cores(allowed)
    need = args.referee_cores + args.parallel * args.cores_per_bot * (2 if args.isolate_bots else 1)
    if len(cores) < need:
        raise SystemExit(f'need {need} physical cores, have {len(cores)} ({allowed}); '
                         'lower --parallel or --cores-per-bot')
    referee = [c for core in cores[:args.referee_cores] for c in core]
    slots, i = [], args.referee_cores
    for _ in range(args.parallel):
        take = lambda k: [c for core in cores[k:k + args.cores_per_bot] for c in core]
        if args.isolate_bots:
            slots.append((take(i), take(i + args.cores_per_bot)))
            i += 2 * args.cores_per_bot
        else:
            shared = take(i)
            slots.append((shared, shared))
            i += args.cores_per_bot
    return referee, slots


# ---------------------------------------------------------------- process trees
def tree_pids(root: int) -> list[int]:
    out, stack = [], [root]
    while stack:
        pid = stack.pop()
        out.append(pid)
        try:
            for tid in os.listdir(f'/proc/{pid}/task'):
                try:
                    with open(f'/proc/{pid}/task/{tid}/children') as f:
                        stack.extend(int(x) for x in f.read().split())
                except OSError:
                    pass
        except OSError:
            pass
    return out


def proc_state(pid: int) -> str | None:
    try:
        with open(f'/proc/{pid}/stat') as f:
            return f.read().rsplit(')', 1)[1].split()[0]
    except (OSError, IndexError):
        return None


def tree_rss_bytes(root: int) -> int:
    total, page = 0, os.sysconf('SC_PAGE_SIZE')
    for pid in tree_pids(root):
        try:
            with open(f'/proc/{pid}/statm') as f:
                total += int(f.read().split()[1]) * page
        except (OSError, IndexError, ValueError):
            pass
    return total


class TreeFreezer:
    """Referee turn controller: pause/resume a bot's entire process tree."""

    def __init__(self, proc: subprocess.Popen):
        self.pid = proc.pid  # the referee starts bots with start_new_session=True

    def _signal(self, sig):
        try:
            os.killpg(self.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        for pid in tree_pids(self.pid):  # children that left the process group
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    def freeze(self):
        self._signal(signal.SIGSTOP)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:  # confirm every process is stopped
            states = [proc_state(p) for p in tree_pids(self.pid)]
            if all(s in (None, 'T', 't', 'Z', 'X') for s in states):
                return
            time.sleep(0.0002)

    def resume(self):
        self._signal(signal.SIGCONT)


class MemoryWatchdog(threading.Thread):
    def __init__(self, limit_bytes: int, interval: float = 0.1):
        super().__init__(daemon=True)
        self.limit, self.interval = limit_bytes, interval
        self.bots: list[tuple[int, int]] = []  # (side index, pid)
        self.peak: dict[int, int] = {}
        self.killed: dict[int, int] = {}
        self.stop = threading.Event()

    def watch(self, side: int, pid: int):
        self.bots.append((side, pid))

    def run(self):
        while not self.stop.wait(self.interval):
            for side, pid in list(self.bots):
                if side in self.killed:
                    continue
                rss = tree_rss_bytes(pid)
                self.peak[side] = max(self.peak.get(side, 0), rss)
                if rss > self.limit:
                    self.killed[side] = rss
                    for p in tree_pids(pid):
                        try:
                            os.kill(p, signal.SIGKILL)
                        except (ProcessLookupError, PermissionError):
                            pass


# ---------------------------------------------------------------- one game
def play_game(job: dict) -> dict:
    """Runs in a worker process pinned to the referee core(s)."""
    sys.path.insert(0, str(REFEREE_DIR))
    import referee  # the unmodified course referee

    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen] = []

    class RecordingPopen(real_popen):  # lets the turn controller find the bot's pid
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            spawned.append(self)

    referee.subprocess.Popen = RecordingPopen
    watchdog = MemoryWatchdog(int(job['memory_gb'] * 2**30))
    watchdog.start()

    def controller(_ready_file):
        proc = spawned[-1]
        watchdog.watch(len(spawned) - 1, proc.pid)
        return TreeFreezer(proc) if job['freeze'] else None

    def pinned(cmd: str, cpus: list[int]) -> list[str]:
        return ['taskset', '-c', ','.join(map(str, cpus))] + shlex.split(cmd)

    started = time.time()
    try:
        replay = referee.run_match(
            pinned(job['white_cmd'], job['white_cpus']), pinned(job['black_cmd'], job['black_cpus']),
            base=job['base'], increment=job['increment'], match_id=job['id'],
            white_name=job['white'], black_name=job['black'], max_plies=job['max_plies'],
            turn_control_factory=controller)
    finally:
        watchdog.stop.set()
        referee.subprocess.Popen = real_popen
    oom = {('white', 'black')[s]: rss for s, rss in watchdog.killed.items()}
    if oom:
        replay['arenaOOM'] = oom
        if replay.get('failedSide') in oom:
            replay['reason'] = f'Out of memory (> {job["memory_gb"]} GiB, arena watchdog)'
    replay['arenaPeakRSS'] = {('white', 'black')[s]: v for s, v in watchdog.peak.items()}
    out = Path(job['out']) / 'games' / f'{job["id"]}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(replay) + '\n')
    frames = replay.get('frames', [])
    return {'id': job['id'], 'game': job['game'], 'white': job['white'], 'black': job['black'],
            'result': replay['result'], 'reason': replay['reason'],
            'failedSide': replay.get('failedSide'), 'plies': max(0, len(frames) - 1),
            'clocks': frames[-1]['clocks'] if frames else None,
            'peakRSS': replay['arenaPeakRSS'], 'seconds': round(time.time() - started, 1),
            'warnings': replay.get('warnings', [])}


def worker(slot: int, referee_cpus: list[int], jobs: list[dict], results: mp.Queue):
    os.sched_setaffinity(0, referee_cpus)
    for job in jobs:
        try:
            res = play_game(job)
        except Exception as error:  # infrastructure failure: record, keep going
            res = {'id': job['id'], 'game': job['game'], 'white': job['white'], 'black': job['black'],
                   'result': '*', 'reason': f'arena error: {error!r}', 'plies': 0}
        res['slot'] = slot
        results.put(res)
    results.put(None)


# ---------------------------------------------------------------- statistics
def score_for(name: str, rec: dict) -> float | None:
    r = rec['result']
    if r == '1/2-1/2':
        return 0.5
    if r not in ('1-0', '0-1'):
        return None
    white_won = r == '1-0'
    return 1.0 if (rec['white'] == name) == white_won else 0.0


def elo(score: float) -> float:
    score = min(max(score, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / score - 1)


def summarize(records: list[dict], a: str, b: str) -> str:
    scored = [(score_for(a, r), r) for r in records]
    scored = [(s, r) for s, r in scored if s is not None]
    n = len(scored)
    lines = [f'{a} vs {b}: {len(records)} games ({len(records) - n} unscored)']
    if not n:
        return '\n'.join(lines)
    w = sum(1 for s, _ in scored if s == 1)
    d = sum(1 for s, _ in scored if s == 0.5)
    l = n - w - d
    mean = (w + 0.5 * d) / n
    var = sum((s - mean) ** 2 for s, _ in scored) / n
    se = math.sqrt(var / n) if n > 1 else 0.0
    lo, hi = max(mean - 1.96 * se, 0.0), min(mean + 1.96 * se, 1.0)
    lines.append(f'  {a}: +{w} ={d} -{l}  score {100 * mean:.1f}%  '
                 f'Elo {elo(mean):+.0f} [{elo(lo):+.0f}, {elo(hi):+.0f}] (95%)')
    for colour in ('white', 'black'):
        sub = [s for s, r in scored if r[colour] == a]
        if sub:
            lines.append(f'  as {colour}: {sum(sub):.1f}/{len(sub)} ({100 * sum(sub) / len(sub):.1f}%)')
    reasons: dict[str, int] = {}
    for _, r in scored:
        loser = None
        if r['result'] == '1-0':
            loser = r['black']
        elif r['result'] == '0-1':
            loser = r['white']
        key = r['reason'] + (f' [{loser} lost]' if loser else '')
        reasons[key] = reasons.get(key, 0) + 1
    lines.append('  reasons: ' + '; '.join(f'{k}: {v}' for k, v in sorted(reasons.items(), key=lambda x: -x[1])))
    plies = [r['plies'] for _, r in scored]
    lines.append(f'  plies: mean {sum(plies) / len(plies):.1f}, max {max(plies)}')
    return '\n'.join(lines)


def load_records(out: Path) -> list[dict]:
    path = out / 'results.jsonl'
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# ---------------------------------------------------------------- main
def parse_bot(spec: str) -> tuple[str, str]:
    if '=' not in spec:
        raise SystemExit(f'bot spec must be NAME=COMMAND, got {spec!r}')
    name, cmd = spec.split('=', 1)
    return name.strip(), cmd.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', required=False, help='NAME=COMMAND for the first bot')
    ap.add_argument('--b', required=False, help='NAME=COMMAND for the second bot')
    ap.add_argument('--games', type=int, default=20, help='total games; colours alternate')
    ap.add_argument('--parallel', type=int, default=1, help='concurrent games')
    ap.add_argument('--base-time', type=float, default=180)
    ap.add_argument('--increment', type=float, default=2)
    ap.add_argument('--max-plies', type=int, default=1000)
    ap.add_argument('--memory-gb', type=float, default=4.0)
    ap.add_argument('--referee-cores', type=int, default=1, help='physical cores for the referees')
    ap.add_argument('--cores-per-bot', type=int, default=2, help='physical cores per game (or per bot)')
    ap.add_argument('--isolate-bots', action='store_true', help='give each bot its own cores')
    ap.add_argument('--no-freeze', action='store_true', help='let bots run during the opponent turn')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--summarize', action='store_true', help='only print the summary of --out')
    args = ap.parse_args()

    if args.summarize:
        recs = load_records(args.out)
        names = sorted({r['white'] for r in recs} | {r['black'] for r in recs})
        if len(names) == 2:
            print(summarize(recs, names[0], names[1]))
        return
    if not (args.a and args.b):
        raise SystemExit('--a and --b are required')
    (a, acmd), (b, bcmd) = parse_bot(args.a), parse_bot(args.b)
    if a == b:
        raise SystemExit('the two bots need different names')
    referee_cpus, slots = plan_cpus(args)
    args.out.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, referee_cpus)
    done = {r['game'] for r in load_records(args.out)}
    jobs = []
    for g in range(args.games):
        if g in done:
            continue
        white, wcmd, black, bcmd2 = (a, acmd, b, bcmd) if g % 2 == 0 else (b, bcmd, a, acmd)
        jobs.append({'game': g, 'id': f'g{g:04d}-{white}-vs-{black}', 'white': white, 'black': black,
                     'white_cmd': wcmd, 'black_cmd': bcmd2, 'base': args.base_time,
                     'increment': args.increment, 'max_plies': args.max_plies,
                     'memory_gb': args.memory_gb, 'freeze': not args.no_freeze, 'out': str(args.out)})
    (args.out / 'config.json').write_text(json.dumps({
        'a': [a, acmd], 'b': [b, bcmd], 'games': args.games, 'base': args.base_time,
        'increment': args.increment, 'max_plies': args.max_plies, 'memory_gb': args.memory_gb,
        'referee_cpus': referee_cpus, 'slots': slots, 'freeze': not args.no_freeze}, indent=2))
    print(f'referee cpus {referee_cpus}; game slots {slots}; {len(jobs)} games to play', flush=True)
    ctx = mp.get_context('fork')
    results = ctx.Queue()
    procs = []
    for s, (wc, bc) in enumerate(slots):
        mine = [dict(j) for j in jobs[s::len(slots)]]
        for j in mine:  # slot CPUs follow the colour each bot plays in this game
            j['white_cpus'], j['black_cpus'] = wc, bc
        p = ctx.Process(target=worker, args=(s, referee_cpus, mine, results))
        p.start()
        procs.append(p)
    finished, records = 0, load_records(args.out)
    with open(args.out / 'results.jsonl', 'a') as log:
        while finished < len(procs):
            rec = results.get()
            if rec is None:
                finished += 1
                continue
            log.write(json.dumps(rec) + '\n')
            log.flush()
            records.append(rec)
            print(f"[{len(records)}/{args.games}] {rec['id']}: {rec['result']} ({rec['reason']}, "
                  f"{rec['plies']} plies, {rec.get('seconds', 0)}s)", flush=True)
    for p in procs:
        p.join()
    summary = summarize(records, a, b)
    (args.out / 'summary.txt').write_text(summary + '\n')
    print(summary)


if __name__ == '__main__':
    main()
