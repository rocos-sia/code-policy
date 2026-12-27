"""Stage one. Keep the disclosed diagnostic and all pilot rows out of proposal fitting."""
import json
from collections import defaultdict
from statistics import mean
from .baseline import write,read,now,sha,SOURCE
from .protocol import development,GRID,CAPS,verify_plan
from .host import batch,csv_out


def arms():
    a={'P2':dict(mode='p2'),'original':dict(mode='fixed',margin=.01117,cap=.008,retreat='lift'),
       'hand':dict(mode='hand')}
    for cap in CAPS:
        a[f'law@{cap}']=dict(mode='retrieved',cap=cap)
        for m in GRID:
            name='new' if (m,cap)==(.01117,.006) else f'{m}@{cap}'
            a[name]=dict(mode='fixed',margin=m,cap=cap)
    for choice in ('fixed','margin','speed','joint'):
        a['probe-'+choice]=dict(mode='probe',choice=choice)
    return a


def group(results):
    groups=defaultdict(list)
    for rows,d in results:
        groups[d['arm']].append((rows,d))
    return groups


def summary(results):
    keys='passed unsafe first_force force first_timeout timeout short wins adapt validation eval_steps actual total charge'.split()
    table=[]
    for arm,items in group(results).items():
        for kind in ['all']+sorted({d['kind'] for _,d in items}):
            selected=[(r,d) for r,d in items if kind in ('all',d['kind'])]
            entry=dict(arm=arm,kind=kind,n=len(selected))
            entry.update({k:sum(d['metrics'][k] for _,d in selected) for k in keys})
            table.append(entry)
    return table


def diagnostic(path):
    src=read(path/'manifest.json')['plan']['diag']
    rows=[json.loads(s) for s in open(src) if '"P2"' in s or '"fixed11"' in s]
    cases=defaultdict(list)
    for r in rows:
        if r['day']==5 and r['phase']=='heldout' and r['arm'] in ('P2','fixed11'):
            cases[r['arm'],r['case']].append(r)
    table=[]
    for (arm,case),rs in cases.items():
        table.append(dict(arm=arm,case=case,kind=rs[0]['kind'],
            wins=sum(r['safe_success'] for r in rs if r['role']=='eval'),
            unsafe=any(r['peak_n']>15 or r['tilt_deg']>12 for r in rs),
            steps=sum(r['steps'] for r in rs)))
    if len(table)!=48:
        raise ValueError('missing diagnostic')
    csv_out(path/'diag.csv',table)


def stage1(path,workers):
    verify_plan(path)
    diagnostic(path)
    methods=arms()
    write(path/'pilot_freeze.json',dict(time=now(),methods=methods,source={p.name:sha(p) for p in SOURCE.glob('*.py') if p.stem in ('pilot','motion','controls','host')}))
    results=batch(path,[('pilot',c,a,s) for c in development('dev','pilot') for a,s in methods.items()],workers)
    tab=summary(results)
    grid=[r for r in tab if r['kind']=='all' and methods[r['arm']]['mode']=='fixed' and r['arm']!='original']
    best=min(grid,key=lambda r:(-r['passed'],r['unsafe'],-r['wins'],r['total'],r['arm']))['arm']
    csv_out(path/'stage1_ablation.csv',[r for r in tab if not r['arm'].startswith('probe')]+[dict(r,arm='best') for r in tab if r['arm']==best])
    csv_out(path/'stage1_risk_signal.csv',[r for r in tab if r['arm'].startswith('probe')])
    discrete=[dict(arm=d['arm'],case=d['case'],episode=r['id'],**r['discrete']) for rs,d in results for r in rs if 'discrete' in r]
    csv_out(path/'discrete.csv',discrete)
    probes=group(results)
    # Out-of-fold by configuration. Only the historical calibration value, including unknown.
    xy=[(d['inputs']['tau'],d['metrics']['first_force']) for _,d in probes['probe-fixed']]
    base=[]
    risk=[]
    for i,(x,y) in enumerate(xy):
        train=xy[:i]+xy[i+1:]
        prior=mean(y0 for _,y0 in train)
        local=[b for a,b in train if a==x]
        base.append((prior-y)**2)
        risk.append(((sum(local)+2*prior)/(len(local)+2)-y)**2)
    rates={k:mean(y for x,y in xy if str(x)==k) for k in sorted(set(str(a) for a,_ in xy))}
    fast={r[0]['program']['speed'] for r,_ in probes['probe-joint']}
    def passed(arm):
        return sum(d['metrics']['passed'] for _,d in probes[arm])
    expand=bool(any(r['force'] for r in grid) and any(r['timeout'] for r in grid) and
         (mean(risk)<mean(base) or (len(fast)>1 and passed('probe-joint')>passed('probe-fixed'))))
    write(path/'pilot_gate.json',dict(time=now(),best=best,program=methods[best],expand=expand,
          loo_brier=mean(risk),null_brier=mean(base),rates=rates,joint_speeds=sorted(fast),
          transitions=len(discrete),mean_overshoot=mean(r['overshoot'] for r in discrete),
          max_overshoot=max(r['overshoot'] for r in discrete),trigger_inconsistencies=sum(r['prior_gap']<=0 for r in discrete)))
