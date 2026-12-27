"""The learner can request support, never validation or scored outcomes."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import csv
import numpy as np
from ..v7 import experiments, student, physics, protocol as old
from ..v7.meta_evolve import MetaImprover
from .baseline import sha,digest,now
from .protocol import scene, history, SPEEDS, B
from . import motion, controls


@lru_cache(None)
def prior(robot):
    layers=history()
    skill,law=experiments.knowledge({'robot':robot},layers)
    b=layers[1].lookup(robot,old.PROFILE)
    model=law or skill['model']
    return dict(tau=b['tau'] if b else None,ci=b['ci'] if b else None,
                uncertainty=model.get('cv',.005) if law else .005),skill,law,layers[-1]['programs'][-1]


def engine(kind):
    if kind=='latch':
        from . import latch_env
        return latch_env
    return physics


def observe(layout):
    """Zero integration steps. Capture the public packet before any action."""
    class Initial(Exception):
        pass
    def capture(o):
        raise Initial(o)
    try:
        engine(layout['kind']).run(layout,capture)
    except Initial as e:
        o=e.args[0]
        if o['time']!=0:
            raise ValueError('late decision')
        return dict(distance=float(np.linalg.norm(np.subtract(o['pivot'],o['tip'])[:2])),time=0.)
    raise RuntimeError('missing precontact packet')


def archive(path,tags,layout,p,result,ctrl=None):
    trace=result.pop('trace')
    qpos=[t['qpos'] for t in trace]+[result.pop('final_qpos')]
    key=digest([tags,layout,p])
    dest=path/'traces'/f'{key}.npz'
    def flat(k):
        return [a for t in trace for a in t[k]]
    with dest.open('xb') as f:
        np.savez_compressed(f,qpos=qpos,forces=flat('forces_n'),contact=np.asarray(flat('contact_steps'),dtype=int),
            checks=flat('checks'), action=[t['action'] for t in trace],
            obs=[t['obs']['tcp']+t['obs']['tip']+t['obs']['pivot']+[t['obs'].get('force',0.)] for t in trace],
            thresholds=getattr(ctrl,'thresholds',[]), commands=getattr(ctrl,'commands',[]))
    r=dict(tags,**result,layout=layout,program=p,id=key,trace=str(dest.relative_to(path)),trace_sha256=sha(dest))
    r['unsafe']=bool(r['peak_n']>15 or r['tilt_deg']>12 or r['reason'] not in ('timeout','success'))
    b={} if ctrl is None else student.measure(trace,ctrl.release,result['error_m'])
    if r['unsafe'] or not r['detached'] or not r['contact']:
        b.pop('travel',None)
    r['feedback']=dict(b,source=key,speed=p.get('speed'),error=r['error_m'],peak=r['peak_n'],tilt=r['tilt_deg'],
                       ok=r['safe_success'],unsafe=r['unsafe'],steps=r['steps'],timeout=r['reason']=='timeout')
    if ctrl and ctrl.release:
        t=ctrl.release['tick']
        r['discrete']=dict(trigger=t, step=ctrl.commands[t], overshoot=ctrl.release['advance']-ctrl.release['left'],
                     observed_increment=ctrl.history[t-1]-ctrl.history[t], prior_gap=ctrl.history[t-1]-ctrl.thresholds[t-1],
                     delta_limit=float(np.linalg.norm(trace[t-1]['action'])))
    return r


def job(args):
    path,split,c,arm,spec=args
    tags=dict(split=split,kind=c['kind'],case=c['case'],seed=c['seed'],stratum=c['stratum'],arm=arm)
    rows=[]
    def execute(role,j,p):
        layout=scene(c,j)
        ctrl=None
        if c['kind']=='lever':
            res=old.simulate('lever',layout,p)[0]
        else:
            ctrl=motion.Controller(p)
            res=engine(c['kind']).run(layout,ctrl)
        r=archive(path,dict(tags,role=role,index=j),layout,p,res,ctrl)
        rows.append(r)
        return r['feedback'].copy()

    def trial(role,j,p):
        if role!='support' or j!=len(rows) or j not in range(3):
            raise ValueError('support only')
        return execute(role,j,p)

    body,skill,law,p2=prior(c['robot'])
    mode=spec['mode']
    x={} if c['kind']=='lever' else dict(body,**observe(scene(c,0)))
    if mode=='p2':
        def legacy_trial(role,j,p):
            if role=='validation' and j==10:
                return execute(role,j,p)
            return trial(role,j,p)
        p,d=student.adapt(MetaImprover(**p2),legacy_trial,skill,law)
        p=dict(p,speed=d['cap'])
        d.update(first=rows[0]['program'])
    elif mode=='lever':
        p=dict(graph=old.old_skill(),model=None,speed=.008)
        d=dict(route='retained tangent graph',first=p)
    elif mode=='hand':
        p,d=controls.handcrafted(trial)
    elif mode=='probe':
        p=controls.probe(x,spec['choice'])
        trial('support',0,p)
        d=dict(route='probe',first=p)
    elif mode=='learn':
        from .learner import learn
        p,d=learn(x,trial,spec['policy'])
    else:
        if mode=='retrieved':
            p=dict(skill,model=law or skill['model'],speed=spec['cap'])
        elif mode=='fixed':
            p=motion.motion(spec['cap'],spec['margin'],retreat=spec.get('retreat','reverse'))
        else:
            raise ValueError(mode)
        d=dict(route='static',first=p)
    if p is not None:
        for j,a in SPEEDS.items():
            if mode=='p2' and j==10:
                continue
            execute('validation' if j==10 else 'eval',j,p if mode=='lever' else motion.limit(p,a))
    if sum(r['steps'] for r in rows)>B:
        raise RuntimeError('over budget')
    return rows,dict(tags,inputs=x,decision=d,final=p,spec=spec,episode_ids=[r['id'] for r in rows],
                     knowledge=digest([x.get('tau'),x.get('ci'),x.get('uncertainty'),skill,law]),time=now())


def metrics(rows,d):
    val=[r for r in rows if r['role']=='validation']
    ev=[r for r in rows if r['role']=='eval']
    if d['final'] and ([r['index'] for r in val]!=[10] or [r['index'] for r in ev]!=[20,21]):
        raise ValueError('incomplete pair')
    unsafe=any(r['unsafe'] for r in rows)
    met=len(ev)==2 and len(val)==1 and not unsafe and all(r['safe_success'] for r in val+ev)
    adapt=sum(r['steps'] for r in rows if r['role']=='support')
    valid=sum(r['steps'] for r in val)
    score=sum(r['steps'] for r in ev)
    return dict(**{k:d[k] for k in ('split','arm','case','kind','stratum')},passed=int(met),unsafe=int(unsafe),
        first_force=int(bool(rows) and rows[0]['peak_n']>15),force=int(any(r['peak_n']>15 for r in rows)),
        timeout=int(any(r['reason']=='timeout' for r in rows)),first_timeout=int(bool(rows) and rows[0]['reason']=='timeout'),
        short=int(bool(rows) and rows[0]['reason']=='timeout' and rows[0]['error_m']<-.005),
        wins=sum(r['safe_success'] for r in ev),adapt=adapt,validation=valid,eval_steps=score,actual=adapt+valid,
        total=adapt+valid+score,charge=adapt+valid if met else B)


def csv_out(path,rows):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def append(f,record):
    print(json.dumps(record,allow_nan=False,sort_keys=True),file=f)


def batch(path,jobs,workers):
    out=[]
    with ProcessPoolExecutor(max_workers=workers) as pool, (path/'episodes.jsonl').open('a') as episodes, (path/'decisions.jsonl').open('a') as decisions:
        for rows,d in pool.map(job,[(Path(path),*j) for j in jobs],chunksize=1):
            for r in rows:
                append(episodes,r)
            d['metrics']=metrics(rows,d)
            append(decisions,d)
            out.append((rows,d))
    print(now(),jobs[0][0],len(out),'config x arm',sum(len(r) for r,_ in out),'episodes',flush=True)
    return out
