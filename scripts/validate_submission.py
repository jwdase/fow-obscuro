#!/usr/bin/env python3
"""Run the course server's validation steps against the upload ZIP, locally.

The Submit page validates an upload by unpacking it, building it in a sandbox
(2 physical cores / 4 threads, 5 minutes, no network) and playing one full game
against `baseline.py` in each colour under the 180+2 clock and the 4 GiB memory
limit. This script does the same with the official referee and the local arena:

    .venv/bin/python scripts/validate_submission.py [--zip dist/fow-obscuro.zip]

Every check prints PASS or FAIL; the exit status is non-zero if any check fails.
"""
from pathlib import Path
import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'arena'))
from arena import physical_cores  # noqa: E402  (the arena's own core grouping)

LIMITS = dict(entries=10_000, compressed=128 * 2**20, expanded=512 * 2**20)
BUILD_SECONDS = 300          # the server's 5-minute build limit
COURSE_CXX = '/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/bin/g++'
fails: list[str] = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    print(f'{"PASS" if ok else "FAIL"}  {name}{": " + detail if detail else ""}')
    if not ok:
        fails.append(name)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', type=Path, default=ROOT / 'dist' / 'fow-obscuro.zip')
    ap.add_argument('--out', type=Path, default=ROOT / 'results' / 'validation')
    ap.add_argument('--keep', action='store_true', help='keep the unpacked build directory')
    ap.add_argument('--skip-games', action='store_true')
    ap.add_argument('--base-time', type=float, default=180)
    ap.add_argument('--increment', type=float, default=2)
    args = ap.parse_args()

    if not check('archive exists', args.zip.is_file(), str(args.zip)):
        return 1
    with zipfile.ZipFile(args.zip) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        links = [i.filename for i in infos if stat.S_ISLNK(i.external_attr >> 16)]
        expanded = sum(i.file_size for i in infos)
        compressed = args.zip.stat().st_size
        check('run.sh at the archive root', 'run.sh' in names)
        check('build.sh at the archive root', 'build.sh' in names)
        check('no symlinks', not links, ', '.join(links))
        check('no absolute or parent paths',
              not [n for n in names if n.startswith('/') or '..' in Path(n).parts])
        check(f'entries <= {LIMITS["entries"]:,}', len(infos) <= LIMITS['entries'], f'{len(infos)}')
        check('compressed <= 128 MiB', compressed <= LIMITS['compressed'],
              f'{compressed / 2**20:.2f} MiB')
        check('expanded <= 512 MiB', expanded <= LIMITS['expanded'], f'{expanded / 2**20:.2f} MiB')
        work = Path(tempfile.mkdtemp(prefix='fow-validate-'))
        z.extractall(work)

    # The server builds on 2 physical cores (4 hardware threads) in 5 minutes.
    cores = physical_cores(sorted(os.sched_getaffinity(0)))
    build_cpus = [c for core in cores[:2] for c in core]
    env = dict(os.environ)
    env.setdefault('CXX', COURSE_CXX if Path(COURSE_CXX).exists() else 'g++')
    started = time.monotonic()
    build = subprocess.run(['taskset', '-c', ','.join(map(str, build_cpus)),
                            'bash', 'build.sh'], cwd=work, env=env,
                           capture_output=True, text=True, timeout=BUILD_SECONDS + 30)
    seconds = time.monotonic() - started
    tail = (build.stderr or build.stdout or '').strip().splitlines()[-4:]
    check(f'build.sh succeeds on {len(build_cpus) // 2} cores', build.returncode == 0,
          '\n      '.join(tail))
    check(f'build within {BUILD_SECONDS} s', seconds <= BUILD_SECONDS, f'{seconds:.1f} s')
    check('run.sh starts the built bot', (work / 'fow_bot').exists(),
          f'{(work / "fow_bot").stat().st_size / 2**20:.2f} MiB' if (work / 'fow_bot').exists() else '')

    if not args.skip_games and not fails:
        # One game in each colour against the course baseline, as the server does.
        shutil.rmtree(args.out, ignore_errors=True)
        cmd = [sys.executable, str(ROOT / 'arena' / 'arena.py'),
               # The server invokes the scripts with Bash: an unpacked ZIP carries no
               # exec bit, and the course README says it need not.
               '--a', f'obscuro=bash {work / "run.sh"}',
               '--b', f'baseline={sys.executable} {ROOT / "referee" / "baseline.py"}',
               '--games', '2', '--parallel', '1',
               '--base-time', str(args.base_time), '--increment', str(args.increment),
               '--memory-gb', '4', '--out', str(args.out)]
        games = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print((games.stdout or '').rstrip())
        import json
        rows = [json.loads(l) for l in (args.out / 'results.jsonl').read_text().splitlines()] \
            if (args.out / 'results.jsonl').exists() else []
        check('both validation games finished', len(rows) == 2, f'{len(rows)}')
        bad = [r for r in rows if r.get('reason', '').startswith(
            ('Time forfeit', 'Out of memory', 'Illegal move', 'Invalid output', 'Malformed',
             'Bot exited', 'Bot startup', 'Move sent before', 'Output queue'))]
        check('no protocol, clock or memory failure', not bad,
              '; '.join(r.get('reason', '') for r in bad))
        peak = max((max(r.get('peakRSS', {}).get(s, 0) for s in ('white', 'black'))
                    for r in rows), default=0)
        check('peak RSS under 4 GiB', peak < 4 * 2**30, f'{peak / 2**30:.2f} GiB')

    if args.keep:
        print(f'build directory kept at {work}')
    else:
        shutil.rmtree(work, ignore_errors=True)
    print('\n' + ('all checks passed' if not fails else f'{len(fails)} check(s) failed: '
                                                        + ', '.join(fails)))
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
