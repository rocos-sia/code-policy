"""Independent Dev proposals, Promo-only selection, immutable descendants."""
from .baseline import LIB,SOURCE,read,write,digest,now,sha
from .learner import PARENT,proposals
from .protocol import CHAINS,development,legacy,verify_plan
from .host import batch,csv_out,append
from .pilot import summary


def learn_spec(p):
    return dict(mode='learn',policy=p)


def experience(rows,d):
    return dict(public=d['inputs'],first=d['decision']['first'],updates=d['decision']['updates'],
                route=d['decision']['route'],support=[r['feedback'] for r in rows if r['role']=='support'],
                physical_steps=d['metrics']['actual'],passed=d['metrics']['passed'],force=d['metrics']['force'],
                timeout=d['metrics']['timeout'])


def score(rows):
    return [sum(d['metrics'][k] for _,d in rows)*sign for k,sign in (
        ('passed',1),('unsafe',-1),('wins',1),('charge',-1))]


def gate(groups):
    base=score(groups['U0'])
    details={}
    for name,rows in groups.items():
        if name=='U0':
            continue
        v=score(rows)
        reasons=[]
        if v[1]<base[1]:
            reasons.append('more unsafe configurations')
        if v<=base:
            reasons.append('no strict lexicographic gain')
        details[name]=dict(score=v,reasons=reasons)
    eligible=[a for a,d in details.items() if not d['reasons']]
    winner=max(eligible,key=lambda a:details[a]['score'],default='U0')
    for name,d in details.items():
        if not d['reasons']:
            d['reasons'].append('best eligible score' if name==winner else 'outranked or tied')
        d['accepted']=name==winner
    return dict(base=base,verdicts=details,winner=winner,promoted=winner!='U0')


def compare(parent,child):
    if parent['case']!=child['case'] or parent['knowledge']!=child['knowledge'] or parent['inputs']!=child['inputs']:
        raise ValueError('unpaired decisions')
    def show(d):
        return dict(route=d['decision']['route'],first=d['decision']['first'],updates=d['decision']['updates'],
                    passed=d['metrics']['passed'],first_force=d['metrics']['first_force'],ids=d['episode_ids'])
    a,b=show(parent),show(child)
    return dict(case=parent['case'],inputs=parent['inputs'],U0=a,U1=b,changed=a['first']!=b['first'])


def lineage(path,workers):
    verify_plan(path)
    if not read(path/'confirmation.json')['expand']:
        raise ValueError('pause at pilot gate')
    folder=LIB/path.name
    folder.mkdir(parents=True,exist_ok=False)
    code={p.name:sha(p) for p in SOURCE.glob('*.py') if p.stem in ('learner','motion','evidence','host','controls','evolve','protocol')}
    write(path/'parent.json',dict(time=now(),code=code,policy=PARENT))
    write(folder/'U0.json',PARENT)
    chains={}
    diffs={}
    all_results=[]
    for chain in CHAINS:
        store=folder/chain
        store.mkdir()
        cases=development('dev',chain)
        dev=batch(path,[('dev/'+chain,c,'U0',learn_spec(PARENT)) for c in cases],workers)
        experience_set=[experience(rs,d) for rs,d in dev]
        with (store/'experience.jsonl').open('x') as f:
            for row in experience_set:
                append(f,row)
        info,candidates=proposals(PARENT,experience_set)
        proposal=dict(chain=chain,time=now(),dev=[c['case'] for c in cases],evidence=info,
                      parent=digest(PARENT),experience=sha(store/'experience.jsonl'),candidates=candidates,
                      changes={a:{k:[PARENT[k],v] for k,v in p.items() if v!=PARENT[k]} for a,p in candidates.items()})
        write(path/(chain+'-proposal.json'),proposal)
        promo=development('promo',chain)
        policies={'U0':PARENT,**candidates}
        jobs=[('promo/'+chain,c,a,learn_spec(p)) for c in promo for a,p in policies.items()]
        tested=batch(path,jobs,workers)
        groups={a:[(rs,d) for rs,d in tested if d['arm']==a] for a in policies}
        outcome=gate(groups)
        chosen=policies[outcome['winner']]
        write(store/'U1.json',chosen)
        diffs[chain]=[compare(a,b) for (_,a),(_,b) in zip(groups['U0'],groups[outcome['winner']],strict=True)]
        chains[chain]=dict(proposal,**outcome,promo=[c['case'] for c in promo],selected=chosen,
                            changed=sum(d['changed'] for d in diffs[chain]),selected_at=now())
        all_results.extend(tested)
        print(chain,outcome,flush=True)
    write(path/'stage2_lineage.json',chains)
    write(path/'stage2_parent_child_diffs.json',diffs)
    csv_out(path/'promo.csv',[d['metrics'] for _,d in all_results])
    return chains


def regress(path,workers):
    chains=read(path/'stage2_lineage.json')
    arms={'U0':PARENT,**{k:v['selected'] for k,v in chains.items()}}
    results=batch(path,[('legacy',c,a,dict(mode='lever') if c['kind']=='lever' else learn_spec(p))
                        for c in legacy() for a,p in arms.items()],workers)
    table=summary(results)
    csv_out(path/'old_skill_regression.csv',table)
    def eligible(r):
        base=next(b for b in table if b['arm']=='U0' and b['kind']==r['kind'])
        return r['passed']>=base['passed'] and r['unsafe']<=base['unsafe']
    write(path/'legacy_gate.json',{a:all(eligible(r) for r in table if r['arm']==a) for a in arms})
