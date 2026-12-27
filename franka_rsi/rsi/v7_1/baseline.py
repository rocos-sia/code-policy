"""Immutable input inventory. Run from the repository root."""
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import importlib.metadata as meta

LOG = Path('logs/rsi-v7-1')
LIB = Path('skill_library/v7_1')
SOURCE = Path('franka_rsi/rsi/v7_1')
V7 = 'v7-20261227-231709'


def git(*args):
    return subprocess.check_output(['git', *args], text=True).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(json.loads(json.dumps(obj)), sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(p, obj):
    with Path(p).open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)


def read(p):
    return json.loads(Path(p).read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def inventory():
    t0 = read('logs/rsi-v7/t0.json')
    paths = set(git('ls-files', '-c', '-o', '--exclude-standard').splitlines()) | set(t0)
    for loc in ['logs/rsi-v6','logs/rsi-v7','third_party','skill_library/branches','skill_library/v7']:
        paths.update(str(p) for p in Path(loc).rglob('*') if p.is_file())
    paths.add('skill_library/skill_registry.db')
    new = ('franka_rsi/rsi/v7_1/', 'skill_library/v7_1/', 'logs/rsi-v7-1/', 'tests/test_v7_1_', 'docs/RSI_V7_1_')
    hashes = {p: sha(p) for p in sorted(paths) if not p.startswith(new)}
    if len(t0) != 470 or any(hashes[k]!=v for k,v in t0.items()):
        raise RuntimeError('changed T0')
    if not git('rev-parse','HEAD').startswith('dbb43b5'):
        raise RuntimeError('unexpected checkout')
    git('diff','--exit-code','HEAD')
    return hashes


def snapshot(path):
    hashes = inventory()
    archives = {}
    for sub in ('logs/rsi-v6','logs/rsi-v7'):
        members = {k:v for k,v in hashes.items() if k.startswith(sub+'/')}
        archives[sub] = dict(count=len(members), bytes=sum(Path(k).stat().st_size for k in members),
                            sha256=digest(members), local_archives=[k for k in members if k.endswith(('.tar','.gz','.zip','.xz','.zst'))],
                            ignore=git('check-ignore','-v',sub+'/'))
    write(path/'baseline_snapshot.json',dict(time=now(), head=git('rev-parse','HEAD'), status=git('status','--porcelain'),
        untracked=git('ls-files','-o','--exclude-standard').splitlines(), files=hashes, archives=archives, t0=470,
        python=sys.version, executable=sys.executable, machine=platform.platform(),
        versions={k:meta.version(k) for k in ('numpy','scipy','mujoco','pytest','ruff','matplotlib')},
        env={k:os.getenv(k) for k in ('PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MUJOCO_GL')}))
