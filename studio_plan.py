"""Project requirements, training-only audition material and generated alternatives."""
from pathlib import Path
import numpy as np

from common import SR, require, rms, db, TARGETS
import separate4
import instruments
from mix import goal
from grader import meters

ROLES = ('lead','pad','bass','kick','snare','hats')
PITCHED = ROLES[:3]
DRUM_KEYS = {'kick':{35,36}, 'snare':{38,40}, 'hats':{42,44,46}}


def parts(plan):
    rows = plan['notes']
    return {**{k:rows[k] for k in ('lead','pad','bass','hats')},
            'kick':[n for n in rows['drums'] if n['key'] in (35,36)],
            'snare':[n for n in rows['drums'] if n['key'] not in (35,36)]}


def excerpt(notes, start, end, bpm):
    """Only events starting inside a training region. Clip releases at its edge."""
    result=[]
    for n in notes:
        if not start <= n['start'] < end:
            continue
        dur=min(n['duration'],end-n['start'])
        if dur < .012:
            continue
        result.append(dict(key=n['key'],vel=n['velocity'],
                           beat=(n['start']-start)*bpm/60,dur=dur*bpm/60))
    return result


def windows(plan, source):
    """Cover active roles first. Use a contrasting second phrase when available."""
    span=4*plan['beats_per_bar']*60/plan['bpm']
    notes=parts(plan)
    rows=[]
    for i,section in enumerate(plan['sections']):
        if section['holdout']:
            continue
        # Leave some material unrendered even for a one-section input.
        a,b=section['start'],section['end']
        length=min(span,39.,len(source)/SR*.80)
        # A sustained note may have its only attack at the start of a short song.
        for start,end in [(max(a,b-length),b),(a,min(b,a+length))]:
            clip=source[round(start*SR):round(end*SR)]
            if len(clip)<SR or rms(clip)<1e-6:
                continue
            n={k:len(excerpt(notes[k],start,end,plan['bpm'])) for k in ROLES}
            if sum(n.values()):
                rows.append(dict(section=i+1,start=start,end=end,seconds=len(clip)/SR,
                                 counts=n,levelDb=round(float(db(rms(clip))),3)))
                break
    require(rows,'No usable non-reserved passage')
    def active(w):
        return {k for k,v in w['counts'].items() if v}
    def density(w):
        return sum(w['counts'].values())/w['seconds']
    primary=max(rows,key=lambda w:(len(active(w)),round(w['seconds'],3),density(w)))
    result=[primary]
    uncovered=set().union(*(active(w) for w in rows))-active(primary)
    while len(result)<len(rows) and (uncovered or len(result)<2):
        def contrast(w):
            return (len(active(w)&uncovered),abs(w['levelDb']-primary['levelDb'])+
                    2*abs(density(w)-density(primary))/max(.1,density(primary)))
        more=max((w for w in rows if w not in result),key=contrast)
        result.append(more)
        uncovered-=active(more)
    return result


def _percussion(drums,kick,snare,bpm):
    """Partition the shared drum estimate by proximity to each detected strike."""
    weights=[]
    for events in [kick,snare]:
        w=np.zeros(len(drums))
        for n in events:
            start=round(n['beat']*60/bpm*SR)
            a,b=max(0,start-1920),min(len(drums),start+int(.48*SR))
            t=(np.arange(a,b)-start)/SR
            w[a:b]=np.maximum(w[a:b],np.exp(np.minimum(t/.012,-t/.095)))
        weights.append(w)
    total=sum(weights)
    return [drums*(w/np.maximum(total,.015))[:,None] for w in weights]


def prepare(plan,source,window):
    start,end=window['start'],window['end']
    clip=source[round(start*SR):round(end*SR)]
    bpm=plan['bpm']
    notes={k:excerpt(row,start,end,bpm) for k,row in parts(plan).items()}
    ref=separate4.separate(clip,bpm=bpm,origin=plan['origin']-start)
    drums=ref.pop('drums')
    ref['kick'],ref['snare']=_percussion(drums,notes['kick'],notes['snare'],bpm)
    return dict(info=window,source=clip,reference=ref,notes=notes,bpm=bpm)


def width_db(x):
    return round(float(db(max(rms(.5*(x[:,0]-x[:,1])),1e-9)/max(rms(x),1e-9))),3)


def targets(pros,plan,manifest):
    g=goal(pros,plan)
    g['widthDb']=[width_db(x) for x in pros]
    g['lra']=[round(meters(x)['lra'],3) for x in pros]
    g['referenceFiles']=[r['name'] for r in manifest['files'][1:]]
    g['scores']=dict(TARGETS)
    g['reserved']=[i+1 for i,r in enumerate(plan['sections']) if r['holdout']]
    return g


def requirements(plan, clips):
    out={}
    for role,events in parts(plan).items():
        if not events:
            continue
        used=[(c['reference'][role],c['notes'][role]) for c in clips if c['notes'][role]]
        keys=[n['key'] for _,nn in used for n in nn]
        full=sorted({e['key'] for e in events})
        out[role]=dict(events=len(events),auditionEvents=len(keys),
            auditionRange=[min(keys),max(keys)] if keys else None,
            fullRange=[full[0],full[-1]],requiredKeys=full,
            medianDurationMs=round(float(np.median([n['dur']*60000/plan['bpm'] for _,nn in used for n in nn]))) if used else None,
            estimatedLevelDb=round(float(np.median([db(max(1.e-9,rms(v))) for v,_ in used])),2) if used else None)
    return out


def generated(folder,plan,source):
    """One source-conditioned fallback per role from the original local synthesizer."""
    x,events,_,_=instruments._training(source,plan['notes'],plan['sections'])
    media=Path(folder)/'generated'/'media'
    media.mkdir(parents=True)
    out={}
    melodic=[n for k in PITCHED for n in events[k]]
    active=parts(plan)
    for k,rows in parts({'notes':events}).items():
        if not rows and not active[k]:
            continue
        if k in PITCHED:
            data=instruments._observe_tone(x,rows,k,melodic)
            cfg=instruments._pick_tone(k,data,None)
            sampler,_=instruments._multisample(media,k,rows,cfg,1729,{n['key'] for n in rows})
            sampler['sfz']=str(media.parent/sampler['sfz'])
        else:
            cfg,_,_=instruments._pick_drum(k,x,rows,None,1729)
            files={}
            for key in sorted(DRUM_KEYS[k] | {n['key'] for n in rows}):
                p=media/f'{k}-{key}.wav'
                instruments._pcm24(p,instruments._drum(k,cfg,1729,key))
                files[str(key)]=str(p)
            sampler={'kit':files,'oneShot':True,'retrigger':'cut'}
        out[k]=dict(name='Generated '+cfg['name'],kind='generated',
                    sound={'plugin':'builtin:sampler','sampler':sampler},parameters=cfg)
        if k not in PITCHED:
            out[k]['kitId']='generated'
    return out
