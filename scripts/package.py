#!/usr/bin/env python3
"""Build the course upload ZIP from bot/.

The server wants `run.sh` at the archive root, `build.sh` beside it, and no
symlinks; it compiles the source itself with g++ 12.2 on 2 cores in at most
5 minutes, with no network. So the archive carries source and scripts only.

The bundled Stockfish source is left out by default: the net cannot be
downloaded on the server, the build would have to fit the 5-minute limit, and
the bot plays with its material evaluator unless a `stockfish` binary is next
to it. Pass --with-stockfish to include the tree anyway.
"""
from pathlib import Path
import argparse
import zipfile

ROOT = Path(__file__).resolve().parent.parent
BOT = ROOT / 'bot'
LIMIT_BYTES = 128 * 2**20
LIMIT_EXPANDED = 512 * 2**20
LIMIT_ENTRIES = 10_000
SKIP_DIRS = {'.git', '__pycache__', 'temp_builds', 'dist'}
SKIP_SUFFIXES = {'.o', '.a', '.gcda', '.gcno', '.log', '.tmp', '.zip', '.fowmodel'}
# Built artefacts (the server builds its own) and the test-only translation unit.
SKIP_NAMES = {'fow_bot', 'stockfish', 'stockfish-build.log', 'selftest.cpp'}


def wanted(path: Path, with_stockfish: bool) -> bool:
    rel = path.relative_to(BOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    if path.name in SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
        return False
    # Hidden files, including NFS silly-rename leftovers of a replaced binary.
    if any(part.startswith('.') for part in rel.parts):
        return False
    if rel.parts[:1] == ('third_party',):
        return with_stockfish and path.name != 'stockfish'
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--with-stockfish', action='store_true',
                    help='also pack bot/third_party/stockfish (needs a bundled .nnue net)')
    ap.add_argument('--out', type=Path, default=ROOT / 'dist' / 'fow-obscuro.zip')
    ap.add_argument('--belief-model', type=Path, help='bundle and enable an exported native board prior')
    ap.add_argument('--action-model', type=Path, help='bundle and enable an exported native action prior')
    args = ap.parse_args()
    models = {}
    for kind, path in (('board', args.belief_model), ('action', args.action_model)):
        if path:
            payload = path.read_bytes()
            expected = 1 if kind == 'board' else 2
            if len(payload) < 20 or payload[:8] != b'FOWPR001' or int.from_bytes(payload[8:12], 'little') != expected:
                raise SystemExit(f'wrong native {kind} model: {path}')
            import zlib
            if zlib.crc32(payload[:-4]) != int.from_bytes(payload[-4:], 'little'):
                raise SystemExit(f'corrupt native {kind} model: {path}')
            models[kind] = payload

    files = sorted(p for p in BOT.rglob('*') if p.is_file() and wanted(p, args.with_stockfish))
    links = [p for p in BOT.rglob('*') if p.is_symlink() and wanted(p, args.with_stockfish)]
    if links:
        print('error: the server rejects symlinks:', *(str(p) for p in links), sep='\n  ')
        return 1
    names = {p.relative_to(BOT).as_posix() for p in files}
    for required in ('run.sh', 'build.sh'):
        if required not in names:
            print(f'error: {required} must sit at the archive root')
            return 1
    if args.with_stockfish and not any(p.suffix == '.nnue' for p in files):
        print('error: --with-stockfish needs the .nnue net in bot/third_party/stockfish/src '
              '(the server has no network)')
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.name == 'run.sh' and p.parent == BOT and models:
                flags = []
                if 'board' in models: flags += ['--belief-model', 'models/board.fowmodel']
                if 'action' in models: flags += ['--action-model', 'models/action.fowmodel']
                text = p.read_text().replace('exec ./fow_bot "$@"', 'exec ./fow_bot ' + ' '.join(flags) + ' "$@"')
                if text == p.read_text(): raise SystemExit('run.sh entry point could not be configured')
                info = zipfile.ZipInfo('run.sh'); info.external_attr = 0o100755 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, text)
            else:
                z.write(p, p.relative_to(BOT))
        for kind, payload in models.items():
            z.writestr(f'models/{kind}.fowmodel', payload)
    size = args.out.stat().st_size
    expanded = sum(p.stat().st_size for p in files) + sum(len(payload) for payload in models.values())
    entries = len(files) + len(models)
    print(f'{args.out}')
    for p in files:
        print(f'  {p.relative_to(BOT).as_posix():<28} {p.stat().st_size:>9,} B')
    for kind, payload in models.items(): print(f'  models/{kind}.fowmodel {len(payload):>9,} B')
    print(f'{entries} entries (limit {LIMIT_ENTRIES:,}), '
          f'{size / 2**20:.2f} MiB compressed (limit 128), '
          f'{expanded / 2**20:.2f} MiB expanded (limit 512)')
    over = (size > LIMIT_BYTES, expanded > LIMIT_EXPANDED, entries > LIMIT_ENTRIES)
    if any(over):
        print('error: over a course limit')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
