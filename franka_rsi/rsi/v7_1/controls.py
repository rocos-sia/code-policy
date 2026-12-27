"""Fixed, hand-authored and four factorial probe baselines. Public data only."""
from .motion import motion


def probe(x,mode):
    t=x['tau'] if x['tau'] is not None else .2
    if mode.startswith('replicate-'):
        # Follow-up Dev only. Decrease speed when the calibration window is wide or late.
        a,m=(.0062,.0080) if t<.12 else ((.0046,.0108) if t<.18 else (.0037,.0104))
        part=mode.split('-')[1]
        if part=='uniform':
            return motion(.0037,.01117)
        return motion(a if part in ('speed','joint') else .006,
                      m if part in ('margin','joint') else .01117)
    margin=.01117
    speed=.006
    if mode in ('margin','joint'):
        margin=.002+.05*t
    if mode in ('speed','joint'):
        speed=.0077 if t < .12 else (.006 if t<.18 else .0043)
    return motion(speed,margin)


def handcrafted(trial):
    p=motion(.0037,.01117)
    first=p
    updates=[]
    for i in range(3):
        r=trial('support',i,p)
        if r['unsafe'] or r['peak']>12:
            p=motion(.0035,min(.018,p['margin']+.002))
            updates.append('back off')
            break
        if r['ok']:
            updates.append('retain')
            break
        # Step the margin down when short. Accelerate only if no release.
        p=motion(min(.006,p['speed']+(.0008 if 'tick' not in r else 0)),
                 max(.002,min(.018,p['margin']+(-.003 if r['error']<0 else .002))))
        updates.append('adjust')
    return p,dict(first=first,route='probe',updates=updates)
