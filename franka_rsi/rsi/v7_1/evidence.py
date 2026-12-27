"""L2 and L3. Public calibrated response and separate censored-event evidence."""
from statistics import median
import numpy as np
from scipy.stats import beta, betabinom

FIELDS={'tau','ci','uncertainty','distance','time'}


def check(x):
    if set(x)!=FIELDS or x['time']!=0 or not np.isfinite(x['distance']):
        raise ValueError('ungranted feature or late packet')
    if (x['ci'] is None)!=(x['tau'] is None):
        raise ValueError('incomplete calibration')


def calibration(x,lag):
    check(x)
    if not x['ci']:
        return 'unfamiliar'
    if lag is None:
        return 'untested'
    low,high=x['ci']
    return 'consistent' if low-1e-9<=lag<=high+1e-9 else 'invalidate'


def bucket(x):
    check(x)
    return 'unknown' if x['tau'] is None else str(round(x['tau']*100))


def forecast(a,b,n=1):
    lo,hi=beta.ppf([.025,.975],a,b)
    l,h=betabinom.ppf([.025,.975],n,a,b)
    return dict(a=a,b=b,prob=a/(a+b),interval=[float(lo),float(hi)],count_interval=[int(l),int(h)])


class Evidence:
    def __init__(self,counts):
        self.a,self.b=counts
        self.events=[]
        self.clean=[]

    def update(self,sample,p):
        event=bool(sample['unsafe'] or sample['peak']>15 or sample['tilt']>12)
        self.events.append(dict(source=sample['source'],event=event,action=p,threshold=[15,12]))
        self.a+=int(event)
        self.b+=int(not event)
        if not event and 'travel' in sample and sample.get('v',0)>.006 and sample['travel']>=0:
            self.clean.append(dict(source=sample['source'],v=sample['v'],travel=sample['travel']))
        return forecast(self.a,self.b)

    def fit(self,lag,guard):
        # 1-D ridge regression, release displacement through the origin.
        # The force-onset estimator includes up to one frame of quantization.
        prior=max(.025,(lag or .2)-.025)
        v=np.array([r['v'] for r in self.clean])
        d=np.array([r['travel'] for r in self.clean])
        slope=float(np.clip((v@d+.0002*prior)/(v@v+.0002),.025,.36))
        return dict(powers=[0,1],coef=[guard,.1*slope],radial=[])


def meta_fit(experiences):
    """L5 learns an empirical risk prior and a stop residual from Dev support only."""
    cells={}
    for x in experiences:
        key=bucket(x['public'])
        r=x['support'][0] if x['support'] else None
        if r:
            c=cells.setdefault(key,[1,5])
            c[0]+=int(r['unsafe'])
            c[1]+=int(not r['unsafe'])
    first=[x['support'][0] for x in experiences if x['support']]
    errors=[r['error'] for r in first if not r['unsafe'] and 'travel' in r and r['travel']>=0]
    return dict(cells=cells,unsafe=sum(r['unsafe'] for r in first)/max(len(first),1),
                residual=median(errors) if errors else 0.,timeouts=sum(r['timeout'] for r in first)/max(len(first),1),
                count=len(first),normal=len(errors))
