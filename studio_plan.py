"""Project requirements, training-only audition material and generated alternatives."""
from pathlib import Path
import re
import numpy as np

from common import SR, require, rms, db, TARGETS
import separate4
import instruments
from mix import goal
from grader import meters

ROLES = ('lead','pad','bass','kick','snare','hats')
PITCHED = ROLES[:3]
DRUM_KEYS = {'kick':{35,36}, 'snare':{38,40}, 'hats':{42,44,46}}


def base_parts(plan):
    rows = plan['notes']
    return {**{k:rows[k] for k in ('lead','pad','bass','hats')},
            'kick':[n for n in rows['drums'] if n['key'] in (35,36)],
            'snare':[n for n in rows['drums'] if n['key'] not in (35,36)]}


def roles(plan):
    """Each independent instrument routes to one of the six performance roles."""
    if 'orchestration' not in plan:
        return {k:k for k in ROLES}
    layout=plan['orchestration']
    require(layout.get('version')==1 and 0<len(layout['tracks'])<=64,'Invalid orchestration')
    result={}
    for name,row in layout['tracks'].items():
        role=row['role']
        require(role in ROLES and re.fullmatch('[a-z][a-z0-9-]{0,30}',name)
                and (name==role or name.startswith(role+'-')), 'Invalid track role or name')
        result[name]=role
    require(set(result.values())<=result.keys(),'Missing base track')
    return result


def parts(plan):
    """Resolve a disjoint, exhaustive partition of the original performance."""
    base=base_parts(plan)
    if 'orchestration' not in plan:
        return base
    result={}
    used={k:set() for k in ROLES}
    for name,role in roles(plan).items():
        ids=plan['orchestration']['tracks'][name]['indices']
        require(isinstance(ids,list) and ids and
                all(type(i) is int and 0<=i<len(base[role]) for i in ids)
                and ids==sorted(set(ids)) and used[role].isdisjoint(ids),
                'Invalid or repeated note in '+name)
        used[role].update(ids)
        result[name]=[base[role][i] for i in ids]
    require(all(len(used[k])==len(v) for k,v in base.items()),'Incomplete track assignment')
    return result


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
            n={k:len(excerpt(v,start,end,plan['bpm'])) for k,v in notes.items()}
            if sum(n.values()):
                rows.append(dict(section=i+1,start=start,end=end,seconds=len(clip)/SR,
                                 counts=n,levelDb=round(float(db(rms(clip))),3)))
                if 'orchestration' not in plan or b-a<=length+1/SR:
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


def _guides(audio, role, tracks, bpm):
    """Divide one guide among active tracks without assigning the full signal twice.

    Use onset envelopes for percussion. For simultaneous pitched parts, apportion
    each frequency bin by proximity to the played notes and their harmonics.
    """
    active={k:v for k,v in tracks.items() if v}
    if len(tracks)==1:
        return {next(iter(tracks)):audio}
    result={k:np.zeros_like(audio) for k in tracks if k not in active}
    if len(active)<=1:
        return {**result,**{k:audio for k in active}}
    if role not in PITCHED:
        require(len(active)==2,'Expected at most two percussion voices per role')
        return {**result,**dict(zip(active,_percussion(audio,*active.values(),bpm)))}
    require(len(active)<=3,'Expected at most three pitched voices per role')
    events=[[(n['beat']*60/bpm,(n['beat']+n['dur'])*60/bpm,n['key'],n['vel'])
             for n in notes] for notes in active.values()]

    def masks(z,t,f):
        weights=[]
        for group in events:
            w=separate4._ridge(group,t,f,role=='bass')
            # Unpitched components and attack noise follow active durations.
            envelope=np.zeros(len(t))
            for a,b,_,vel in group:
                distance=np.maximum(np.maximum(a-t,t-b),0.)
                envelope=np.maximum(envelope,vel*np.exp(-distance/.055))
            weights.append((.06+w)*np.maximum(envelope[:,None],1.e-10))
        total=sum(weights)
        return weights[0]/total,weights[1]/total

    first,second=separate4._split(audio,4800,960,0,masks)
    voices=[first,second,audio-first-second]
    return {**result,**dict(zip(active,voices))}


def prepare(plan,source,window):
    start,end=window['start'],window['end']
    clip=source[round(start*SR):round(end*SR)]
    bpm=plan['bpm']
    notes={k:excerpt(row,start,end,bpm) for k,row in parts(plan).items()}
    ref=separate4.separate(clip,bpm=bpm,origin=plan['origin']-start)
    drums=ref.pop('drums')
    routing=roles(plan)
    by_role={role:{k:notes[k] for k in notes if routing[k]==role} for role in ROLES}
    hits=[[n for group in by_role[r].values() for n in group] for r in ('kick','snare')]
    ref['kick'],ref['snare']=_percussion(drums,*hits,bpm)
    if 'orchestration' in plan:
        ref={k:y for r,group in by_role.items() if group
             for k,y in _guides(ref[r],r,group,bpm).items()}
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
        if 'orchestration' in plan:
            track=plan['orchestration']['tracks'][role]
            out[role].update(role=track['role'],character=track.get('character','default'))
    return out


def generated(folder,plan,source):
    """One training-conditioned fallback per track, with separate MIDI maps."""
    active=parts(plan)
    routing=roles(plan)
    x,events,_,_=instruments._training(source,active,plan['sections'])
    media=Path(folder)/'generated'/'media'
    media.mkdir(parents=True)
    out={}
    melodic=[n for k,rows in events.items() if routing[k] in PITCHED for n in rows]
    for k,rows in events.items():
        if not active[k]:
            continue
        role=routing[k]
        if role in PITCHED:
            data=instruments._observe_tone(x,rows,role,melodic)
            cfg=instruments._pick_tone(role,data,None)
            # Map all score keys and releases. Only training notes fit the timbre.
            score=active[k] if 'orchestration' in plan else rows
            sampler,_=instruments._multisample(media,role,score,cfg,1729,{n['key'] for n in rows},track=k)
            sampler['sfz']=str(media.parent/sampler['sfz'])
        else:
            cfg,_,_=instruments._pick_drum(role,x,rows,None,1729)
            files={}
            for key in sorted(DRUM_KEYS[role] | {n['key'] for n in rows}):
                p=media/f'{k}-{key}.wav'
                instruments._pcm24(p,instruments._drum(role,cfg,1729,key))
                files[str(key)]=str(p)
            sampler={'kit':files,'oneShot':True,'retrigger':'cut'}
        out[k]=dict(name='Generated '+cfg['name'],kind='generated',
                    sound={'plugin':'builtin:sampler','sampler':sampler},parameters=cfg)
        if 'orchestration' in plan:
            meta=plan['orchestration']['tracks'][k]
            out[k].update(role=role,character=meta.get('character','default'))
        if role not in PITCHED:
            out[k]['kitId']='generated'
    return out
