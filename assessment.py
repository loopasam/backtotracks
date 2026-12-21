"""Training scores alone drive acceptance. Unseen-section scoring happens after selection."""
from common import *
from session import unstage
from grader import Grader,MAXIMA
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

def summarize(r):
    return {k:r[k] for k in ('totals','scores','gates','targetsMet','status')}

def objective(row):
    if row['status']!='graded':return 1.e5
    deficits=[max(0,goal-row['totals'][k])/goal for k,goal in TARGETS.items()]
    faults=sum(not g['passed'] for g in row['gates'])
    return 100*(np.mean(deficits)+.37*max(deficits))+.9*faults-.012*np.mean(list(row['totals'].values()))
def decision(rows):
    require(rows and all(not r['holdout'] for r in rows),'Validation leakage')
    costs=np.asarray([objective(row) for row in rows])
    require(np.isfinite(costs).all(),'Nonfinite assessment')
    return round(float(.74*costs.mean()+.26*costs.max()),6)
def prefer(rows,prior):
    if not prior:return True
    require([r['start'] for r in rows]==[r['start'] for r in prior],'Changed training sample')
    if all(r['targetsMet'] for r in prior):return False
    if all(r['targetsMet'] for r in rows):return True
    if any(r['status']!='graded' for r in rows):return False
    return decision(rows)<decision(prior)-.025

def training_feedback(rows):
    """Only aggregated fit measurements reach the correction policy."""
    require(rows and not any(r['holdout'] for r in rows),'Validation leakage')
    def reduction(k):
        points=[r['scores'][k]/MAXIMA[k] for r in rows if k in r['scores'] and k not in r.get('inactive',[])]
        return float(np.mean(points)) if points else 1.
    return dict(losses={k:round(1.-reduction(k),5) for k in MAXIMA},
                failed=sorted(set(g['id'] for r in rows for g in r['gates'] if not g['passed'])),
                totals={k:round(float(np.mean([r['totals'][k] for r in rows])),4) for k in TARGETS})

@lru_cache(maxsize=1)
def scorer(folder):
    src,bench,_=unstage(folder)
    return Grader(src,load(folder/'plan.json'),bench)
def assess_parts(folder,i,indices):
    g=scorer(folder)
    f=folder/'passes'/str(i)
    v,x=verified(f)
    rows=[]
    for j in indices:
        outcome=g.grade_section(v,x,j)
        dump(f/f'section-{j+1}.json',outcome)
        rows.append({**g.plan['sections'][j],**summarize(outcome),'inactive':outcome.get('inactive',[])})
    return rows
class Session:
    def __init__(self,folder,workers=2):
        self.folder=Path(folder).resolve()
        self.scorer=scorer(self.folder)
        self.live=Status(self.folder)
        self.workers=max(1,min(4,workers))
        self.pool=ProcessPoolExecutor(self.workers)
        self.sections=self.scorer.plan['sections']
        self.train=[i for i,s in enumerate(self.sections) if not s['holdout']]
        self.test=[i for i,s in enumerate(self.sections) if s['holdout']]
        if len(self.train)>6:
            self.train=[self.train[i] for i in np.rint(np.linspace(0,len(self.train)-1,6)).astype(int)]
    def __enter__(self):return self
    def __exit__(self,*_):self.pool.shutdown()
    def queue(self,i,indices):
        return [self.pool.submit(assess_parts,self.folder,i,indices[k::self.workers]) for k in range(min(self.workers,len(indices)))]
    def score(self,i,change,parent=None):
        f=self.folder/'passes'/str(i)
        stream=self.live
        unit='passage' if len(self.train)==1 else 'passages'
        stream.update('Grading',f'Pass {i} · {change}. Evaluating the full render and {len(self.train)} training {unit}.')
        jobs=self.queue(i,self.train)
        y,x=verified(f)
        r=self.scorer.grade(y,x)
        require(r.get('status')=='graded','Full grade unavailable '+str(r.get('diagnostics')))
        dump(f/'score.json',r)
        rows=sorted([r for j in jobs for r in j.result()],key=lambda r:r['start'])
        dump(f/'training.json',rows)
        previous=load(self.folder/'passes'/str(parent)/'training.json') if parent else None
        accepted=prefer(rows,previous)
        best=i if accepted else parent
        cost=decision(rows)
        reason='Initial training score' if previous is None else ('Improved' if accepted else 'Rolled back')+f' · training loss {decision(previous):.2f} → {cost:.2f}'
        row=dict(id=i,change=change,parent=parent,accepted=accepted,file=f'passes/{i}/render.wav',
                 spectrum=spectrum(y),**summarize(r),reason=reason,trainingLoss=cost,training=rows,
                 renderSha256=digest(f/'render.wav'))
        extra={}
        if 'soundBank' in load(self.folder/'native.json'):
            from studio_loop import journal
            row['sound']=journal(self.folder,i)
            chosen=row if accepted else stream.data['passes'][parent-1]
            extra['instruments']=chosen['sound']['names']
        dump(f/'record.json',row)
        stream.update('Scored',f'Pass {i} · {reason}',passes=[*stream.data['passes'],row],selected=best,**extra)
        if 'passLimit' not in load(self.folder/'inputs.json'):
            print(r['totals'],[g['id'] for g in r['gates'] if not g['passed']],flush=True)
        return best
    def validate(self,selected):
        self.live.update('Validation',f'Pass {selected} locked. Measuring reserved passages without further tuning.')
        file=self.folder/'passes'/str(selected)
        rows=load(file/'training.json')
        check=[j for j in range(len(self.sections)) if j not in self.train]
        rows+= [r for job in self.queue(selected,check) for r in job.result()]
        rows.sort(key=lambda r:r['start'])
        require(len(rows)==len(self.sections),'Missing validation')
        dump(self.folder/'validation.json',rows)
        self.live.update('Validation','All sections evaluated. The selection is unchanged.',validation=rows)
        return rows
