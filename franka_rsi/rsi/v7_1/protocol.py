"""Host-only preregistration. No generated sealed layout before exclusive open."""
from pathlib import Path
import numpy as np
from ..v7 import physics, protocol
from .baseline import LOG, LIB, V7, sha, digest, write, now, read, SOURCE, snapshot

B = 12800
SPEEDS = {10: .0073, 20: .0043, 21: .0077}
CHAINS = ['chain-1','chain-2','chain-3']
DEV = {'pilot': 710000, 'chain-1': 810000, 'chain-2': 920000, 'chain-3': 1030000}
PROMO = {'chain-1': 1180000, 'chain-2': 1290000, 'chain-3': 1400000}
SEALED = 1753100
OLD = 1510000
KINDS = ['drawer','cup','slide']
RANGES = dict(drawer=[[.22,.52],[.2,.8],[2.,7.]], cup=[[.12,.30],[.12,.34],[.01,.35]],
              slide=[[.10,.36],[.10,.70],[1.,4.]], latch=[[.24,.42],[.045,.12],[1.3,2.2]])
DEVICES = ['unit-46','unit-18','unit-73']
STRATA = {'matched':[1,3,5], 'drift':[3,5,3], 'unfamiliar':[1,3,5]}
STROKES = {0:.076,1:.087,2:.081,10:.074,20:.098,21:.103}
GRID = [.007, .01117, .015]
CAPS = [.0043, .006, .008]


def plan():
    return dict(diag=f'logs/rsi-v7/{V7}/episodes.jsonl',dev=DEV,promo=PROMO,old=OLD,sealed=SEALED,
                n=dict(pilot=27,dev_per_chain=27,promo_per_chain=27,sealed=72,old=9),
                kinds=KINDS, new_task='latch',strata=STRATA,ranges=RANGES,strokes=STROKES,
                speed_requests=SPEEDS,grid=GRID,caps=CAPS,seed_rule='base + 100 * kind + 10 * stratum + replicate; pose = seed*100+j',
                budget=B, max_steps=1600, validation=[10], score=[20,21],
                charge='support including retries + common validation, B on any failure; two eval separately',
                primary='all validation and both eval successful and no physical violation at ANY stage, abstention fails',
                fixed_choice='max full passes, then fewer unsafe, more eval wins, lower external cost, then lexical',
                expand='both timeout and force observed on pilot; pre-action calibration risk contrast with positive held-out Brier skill or risk-conditioned improvement with nonuniform speeds; otherwise stop',
                promotion='no more unsafe configurations; strict lexicographic gain in passes, fewer unsafe, eval wins, lower penalty cost; retain parent on rejection',
                bootstrap=10000,bootstrap_seed=721411,cluster='configuration within kind x perturbation; average children within configuration, report chains separately',
                claim='primary latch pooled lower percentile 95% bound > 0; no increase in unsafe count per task in any chain; no loss of passes or additional unsafe on any legacy family; no post-test changes',
                old_gate='per family versus U0, no loss of full passes or extra unsafe configurations; frozen lever adapter retained',
                reference='isolated fixture only, must pass detached hold, early return, force stop, slow timeout; never train on fixture',
                stop='fail closed on preregistration/hash failure, absent pilot signal, unsolved reference or existing unseal lock',
                generator_sha=sha(SOURCE/'protocol.py'))


def register(path):
    path.mkdir(exist_ok=True,parents=True)
    if not (path/'baseline_snapshot.json').exists():
        snapshot(path)
    write(path/'manifest.json',dict(time=now(),plan=plan(),baseline=sha(path/'baseline_snapshot.json')))
    (path/'traces').mkdir()


def verify_plan(path):
    m=read(path/'manifest.json')
    if digest(m['plan']) != digest(plan()) or m['baseline'] != sha(path/'baseline_snapshot.json'):
        raise ValueError('changed preregistration')


def _sample(base, kinds, repeats):
    for j,k in enumerate(kinds):
        for i,(group,delays) in enumerate(STRATA.items()):
            for rep in range(repeats):
                seed=base+j*100+i*10+rep
                rng=np.random.default_rng(seed)
                mass,friction,damping=(float(rng.uniform(*bounds)) for bounds in RANGES[k])
                robot=DEVICES[rep%3] if group!='unfamiliar' else f'unseen-{seed}'
                yield dict(protocol.make_case(k,seed,delays[rep%3],mass,friction,damping,robot=robot),stratum=group)


def development(split, chain):
    return list(_sample({'dev':DEV,'promo':PROMO}[split][chain], KINDS,3))


def open_once(path,freeze_sha,*,log=LOG,library=LIB):
    """Global to the split, including across run names. Crash consumes access."""
    lock=dict(run=path.name, split=SEALED, freeze_sha=freeze_sha,time=now())
    for root in (log,library,path):
        root.mkdir(exist_ok=True,parents=True)
        write(root/f'opened-{SEALED}.json',lock)
    return lock


def unseal(path):
    verify_plan(path)
    from .study import check_freeze
    check_freeze(path)
    open_once(path,sha(path/'freeze.json'))
    return list(_sample(SEALED,KINDS+['latch'],6))


def scene(c,j):
    k=c['kind']
    if k=='lever':
        return protocol.scene(c,j)
    args=(c['seed'],c['seed']*100+j,c['delay'],c['mass'],c['friction'],c['damping'],STROKES[j])
    if k=='latch':
        from . import latch_env
        return latch_env.layout(*args)
    return physics.layout(k,*args)


def legacy():
    for i,k in enumerate(['slide','lever','cup']):
        for j in range(3):
            yield dict(protocol.make_case(k,OLD+100*i+j,1,mass=.16,friction=.22,damping=.2 if k=='cup' else 2.5,robot=DEVICES[0]),stratum='old')


def history():
    from ..v7 import stores
    directory=Path('skill_library/v7')/V7
    return stores.load(directory,read(directory/'knowledge.json')['root'])
