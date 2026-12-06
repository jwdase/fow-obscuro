#!/usr/bin/env python3
"""Per-move profile of an arena run: clock safety, search volume and memory.

    .venv/bin/python scripts/profile_report.py results/<run> [...]

Reads each replay's per-move stderr (kept by the arena) and reports, per bot,
what the move cost in time and memory and how close it came to the limits that
decide a game on the course server: the clock (a forfeit at 0) and 4 GiB RSS.
"""
from pathlib import Path
import json
import re
import statistics as stats
import sys

# fow-obscuro's own per-move line.
OURS = re.compile(
    r'ply (?P<ply>\d+) (?P<move>\S+) \|P\|=(?P<belief>\d+)(?P<approx>~?).*?'
    r'nodes (?P<nodes>\d+) infosets (?P<infosets>\d+) exp (?P<exp>\d+) \(fail (?P<fail>\d+)\) '
    r'depth (?P<depth>\d+) iters (?P<iters>\d+) (?P<mode>\w+) pmax (?P<pmax>[\d.]+).*?'
    r'sup (?P<sup>\d+) \| belief (?P<belief_s>[\d.]+)s setup (?P<setup_s>[\d.]+)s '
    r'search (?P<search_s>[\d.]+)s total (?P<total_s>[\d.]+)s '
    r'(?:budget (?P<budget_s>[\d.]+)s )?clock (?P<clock>[\d.]+)(?P<fb> FALLBACK)?')
# hacosi/fowchess's line.
THEIRS = re.compile(r'ply=(?P<ply>\d+) move=(?P<move>\S+) mode=(?P<mode>\S+).*?'
                    r'iterations=(?P<iters>\d+) nodes=(?P<nodes>\d+) seconds=(?P<seconds>[\d.]+)')


def q(xs, f):
    return f(xs) if xs else 0


def describe(name, moves, peak_rss, cap_nodes=None, ref_clk=None):
    if not moves:
        return
    tot = [m['total_s'] for m in moves]
    # The clock the referee itself charged, not what the bot believed: the only
    # one that forfeits a game, and the only one every bot reports.
    clk = ref_clk or [m['clock'] for m in moves if m.get('clock') is not None]
    print(f'  {name}: {len(moves)} moves in {len({m["game"] for m in moves})} games')
    print(f'    time per move   median {stats.median(tot):.3f}s  mean {stats.fmean(tot):.3f}s  '
          f'max {max(tot):.3f}s')
    if any(m.get('budget_s') for m in moves):
        over = [m['total_s'] - m['budget_s'] for m in moves if m.get('budget_s')]
        print(f'    vs own budget   max {max(over):+.3f}s  '
              f'(moves over budget: {sum(1 for o in over if o > 0)})')
    if clk:
        print(f'    clock left      min {min(clk):.1f}s  median {stats.median(clk):.1f}s  '
              f'(referee\'s accounting; forfeit at 0)')
    if any('nodes' in m for m in moves):
        nodes = [m['nodes'] for m in moves]
        iters = [m['iters'] for m in moves]
        print(f'    search          nodes median {int(stats.median(nodes)):,} max {max(nodes):,}'
              + (f' (cap {cap_nodes:,}, hit on '
                 f'{sum(1 for n in nodes if n > 0.99 * cap_nodes) * 100 // len(nodes)}% of moves)'
                 if cap_nodes else '')
              + f' | CFR iters median {int(stats.median(iters)):,}')
    if any('exp' in m for m in moves):
        exp = [m['exp'] for m in moves]
        print(f'    expansions      median {int(stats.median(exp)):,}  '
              f'failed steps median {int(stats.median([m["fail"] for m in moves])):,}')
    if any('belief' in m for m in moves):
        bel = [m['belief'] for m in moves]
        print(f'    belief |P|      median {int(stats.median(bel)):,} max {max(bel):,}  '
              f'subsampled on {sum(1 for m in moves if m["approx"])}/{len(moves)} moves')
    modes = {}
    for m in moves:
        modes[m.get('mode', '?')] = modes.get(m.get('mode', '?'), 0) + 1
    print('    mode            ' + ', '.join(f'{k} {v}' for k, v in sorted(modes.items())))
    if peak_rss:
        print(f'    peak RSS        max {max(peak_rss) / 2**20:,.0f} MiB  '
              f'median {stats.median(peak_rss) / 2**20:,.0f} MiB  (limit 4096 MiB)')
    print(f'    fallback moves  {sum(1 for m in moves if m.get("fb"))}')


def main(dirs):
    for d in dirs:
        d = Path(d)
        cfg = json.loads((d / 'config.json').read_text()) if (d / 'config.json').exists() else {}
        print(f'\n=== {d} ===')
        if cfg:
            slots = cfg.get('slots') or []
            print(f'  clock {cfg.get("base")}+{cfg.get("increment")}  '
                  f'memory-gb {cfg.get("memory_gb")}  max-plies {cfg.get("max_plies")}  '
                  f'freeze {cfg.get("freeze")}  games {cfg.get("games")}  '
                  f'{len(slots)} game slots of '
                  f'{len(slots[0][0]) // 2 if slots else "?"} physical cores shared by both bots')
            for k in ('a', 'b'):
                if cfg.get(k):
                    print(f'    {k}: {cfg[k][0]} = {cfg[k][1]}')
        moves, rss, reasons, refclk = {}, {}, {}, {}
        for f in sorted((d / 'games').glob('*.json')):
            r = json.load(open(f))
            reasons[r.get('reason', '?')] = reasons.get(r.get('reason', '?'), 0) + 1
            for fr in r.get('frames', []):
                for i, side in enumerate(('white', 'black')):
                    cl = fr.get('clocks') or []
                    if i < len(cl):
                        refclk.setdefault(r[side], []).append(float(cl[i]))
            for colour, txt in (r.get('privateDiagnostics') or {}).items():
                name = r['white'] if colour == 'white' else r['black']
                rows = [m.groupdict() for m in OURS.finditer(txt)] or \
                       [m.groupdict() for m in THEIRS.finditer(txt)]
                for g in rows:
                    rec = {'game': f.name, 'mode': g.get('mode', '?')}
                    if 'seconds' in g:  # fowchess
                        rec.update(total_s=float(g['seconds']), clock=None,
                                   nodes=int(g['nodes']), iters=int(g['iters']))
                    else:
                        rec.update(total_s=float(g['total_s']), clock=float(g['clock']),
                                   nodes=int(g['nodes']), iters=int(g['iters']),
                                   exp=int(g['exp']), fail=int(g['fail']),
                                   belief=int(g['belief']), approx=bool(g['approx']),
                                   fb=bool(g['fb']),
                                   budget_s=float(g['budget_s']) if g.get('budget_s') else None)
                    moves.setdefault(name, []).append(rec)
                v = (r.get('arenaPeakRSS') or {}).get(colour)
                if v:
                    rss.setdefault(name, []).append(v)
        print(f'  games {sum(reasons.values())}: ' + ', '.join(f'{k} x{v}' for k, v in reasons.items()))
        cmds = {cfg[k][0]: cfg[k][1] for k in ('a', 'b') if cfg.get(k)}
        caps = {}
        for name in moves:
            cmd = cmds.get(name, '')
            m = re.search(r'--node-cap (\d+)', cmd)
            caps[name] = int(m.group(1)) if m else (3_000_000 if 'fow' in cmd or 'run.sh' in cmd else None)
        for name in sorted(moves):
            describe(name, moves[name], rss.get(name, []), caps.get(name),
                     refclk.get(name))
        # Clock: the one number that decides a game, taken from the replay frames.
        low = []
        for f in sorted((d / 'games').glob('*.json')):
            r = json.load(open(f))
            for fr in r.get('frames', []):
                for i, side in enumerate(('white', 'black')):
                    low.append(((fr.get('clocks') or [999, 999])[i],
                                r[side], f.name, fr.get('ply')))
        if low:
            lo = min(low)
            print(f'  lowest clock in any game: {lo[0]:.2f}s ({lo[1]}, {lo[2]} ply {lo[3]})')


if __name__ == '__main__':
    main(sys.argv[1:] or ['results/smoke-180p3'])
