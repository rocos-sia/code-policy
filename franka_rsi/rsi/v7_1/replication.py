"""One follow-up Dev experiment. Does not replace the initial negative gate."""
from .protocol import _sample,KINDS,verify_plan
from .host import batch,csv_out
from .pilot import summary
from .baseline import write,read,now,sha,SOURCE


def confirm(path,workers):
    verify_plan(path)
    initial=read(path/'pilot_gate.json')
    parts=['fixed','margin','speed','joint','uniform']
    base=753000
    write(path/'supplement.json',dict(time=now(),base=base,n=54,parts=parts,
          reason='pilot ran only joint versus fixed in gate, speed improved but calibration LOO failed; independent replication of nonuniform risk response',
          require='joint > fixed passes and fewer first overloads with both faster and slower decisions; report uniform control separately',
          initial=initial, code={k:sha(SOURCE/k) for k in ('controls.py','replication.py')}))
    cases=list(_sample(base,KINDS,6))
    result=batch(path,[('replication',c,a,dict(mode='probe',choice='replicate-'+a)) for c in cases for a in parts],workers)
    table=summary(result)
    csv_out(path/'replication.csv',table)
    arms={r['arm']:r for r in table if r['kind']=='all'}
    j,f=arms['joint'],arms['fixed']
    speeds={rs[0]['program']['speed'] for rs,d in result if d['arm']=='joint'}
    gate=(j['passed']>f['passed'] and j['first_force']<f['first_force'] and min(speeds)<.006<max(speeds))
    write(path/'confirmation.json',dict(time=now(),expand=gate,speeds=sorted(speeds),arms=arms))
