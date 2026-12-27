"""L5 closed policy. No simulator, file reader or evaluation port."""
from .evidence import Evidence,calibration,bucket,forecast,meta_fit
from .motion import motion

PARENT=dict(cells={},speed=.0059,guard=.0028,micro=.39,reuse=.075,retries=1,update_gain=.55)


def first_action(x,policy):
    key=bucket(x)
    pred=forecast(*policy['cells'].get(key,[1,5]))
    if x['distance']<.025 or x['distance']>.145 or pred['interval'][0]>.72:
        return 'abstain',None,pred
    age=x['tau'] if x['tau'] is not None else .21
    risk=pred['prob']+.22*(pred['interval'][1]-pred['prob'])+min(.12,10*x['uncertainty'])
    speed=round(max(.0033,min(.007,policy['speed']-.002*risk+.004*(.17-age))),6)
    guard=policy['guard']
    margin=round(min(.023,max(.006,8*speed*age+guard+.001)),6)
    if risk<policy['reuse'] and x['ci'] and x['uncertainty']<.001:
        return 'reuse',motion(speed,margin),pred
    amplitude=None
    if risk>=policy['micro'] or not x['ci']:
        amplitude=round(min(.03,.31*x['distance']),6)
    return 'probe',motion(speed,margin,amplitude=amplitude),pred


def revise(x,p,sample,store,policy,pred):
    lag=sample['lag']
    valid=calibration(x,lag)
    if valid=='consistent':
        lag=.5*(lag+x['tau'])
    if sample['unsafe'] or sample['peak']>15 or sample['tilt']>12:
        return 'slow and increase clearance',motion(max(.003,p['speed']*.73),min(.023,p['margin']+.002)),valid
    if not store.clean and not lag:
        return 'fall back',motion(.0037,.01117),valid
    # Large signed undershoot can be an elastic return. Never fit it as negative coast.
    elastic=sample.get('travel',0)<0 and p['amplitude'] is None
    guard=policy['guard']
    if elastic:
        guard=max(0.,guard-.0025)
    elif sample['timeout'] and not p['amplitude']:
        guard=max(.0004,min(.005,guard+policy['update_gain']*max(-.003,min(.003,sample['error']))))
    model=store.fit(lag,guard)
    cap=max(.0035,min(.006,p['speed']+.0004-.001*pred['prob']))
    if sample['peak']>11:
        cap=min(cap,.0038)
    crawl=min(cap,.0043)
    return ('re-estimate' if valid=='invalidate' else 'fit and retry' if not sample['ok'] else 'fit'),motion(
        cap,guard,crawl=crawl,zone=.033,model=model),valid


def learn(x,trial,policy):
    route,p,pred=first_action(x,policy)
    book=Evidence([pred['a'],pred['b']])
    audit=dict(route=route,first=p,before=pred,updates=[],events=book.events,clean=book.clean)
    if route!='probe':
        return p,audit
    for i in range(policy['retries']+1):
        sample=trial('support',i,p)
        post=book.update(sample,p)
        action,p,status=revise(x,p,sample,book,policy,post)
        audit['updates'].append(dict(action=action,calibration=status,after=post,program=p))
        if sample['ok'] or sample['unsafe']:
            break
    return p,audit


def proposals(parent,experiences):
    info=meta_fit(experiences)
    # Posterior transfer plus mutations proportional to measured failures and bias.
    correction=max(-.0012,min(.001,info['residual']*.4))
    drop=min(.0024,.0006+.005*info['unsafe'])
    speed=round(max(.0034,parent['speed']-drop),6)
    guard=round(max(.0017,parent['guard']+correction),6)
    refit=dict(parent,cells=info['cells'],guard=guard,update_gain=round(.5+.35*info['timeouts'],5))
    safe=dict(refit,speed=speed,micro=round(.36-.2*info['unsafe'],5))
    quick=dict(safe,reuse=round(.14+.15*(1-info['timeouts']),5),retries=0)
    return info,dict(refit=refit,cautious=safe,compressed=quick)
