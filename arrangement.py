"""Infer editable instrument tracks from recurring contrasts in a transcription.

Each emitted note has one owner. The grader continues to see the same five
musical stems. No sound auditions or rendering are needed to inspect a layout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import common
from common import SR, require
from studio_plan import PITCHED, ROLES, base_parts, parts

# Limit audition cost and leave room for independent native layers. These are
# ceilings, not targets. No recurrent contrast means one track for that role.
LIMITS = dict(lead=3, pad=3, bass=2, kick=2, snare=2, hats=2)
MIN_ATTACKS = 4


def _pitched(x, event):
    """Relative upper partial energy and stereo position of the fundamental."""
    f = 440 * 2**((event['key']-69)/12)
    n = len(x)
    if n < max(.033, 3.5/f)*SR:
        return np.nan, np.nan
    size = 1 << (2*n-1).bit_length()
    spec = np.abs(np.fft.rfft(x*np.hanning(n)[:, None], size, axis=0))**2
    bins = np.rint(f*np.arange(1, 7)*size/SR).astype(int)
    if bins[-1] >= len(spec) or not np.any(spec):
        return np.nan, np.nan
    left,right = spec[bins[0]]
    fundamental = left+right
    # Reject detections dominated by unrelated material in the same window.
    if fundamental < .025*spec.sum(axis=1).max():
        return np.nan, np.nan
    color = spec[bins[1:]].sum()/fundamental
    return float(np.clip(10*np.log10(max(color,1.e-5)), -40, 12)), float((right-left)/fundamental)


def _hit(x, role):
    """Measure the attack spectrum and decay of the noise band, ignoring gain."""
    n = round(.04*SR)
    if len(x)<n:
        return np.nan,np.nan
    def energy(y):
        amp = np.abs(np.fft.rfft(y*np.hanning(n)[:, None], axis=0))**2
        return amp.sum(axis=1)
    p = energy(x[:n])
    if not p.sum():
        return np.nan,np.nan
    first = {'kick': 25,'snare': 140,'hats':3500}[role]//25
    cross = {'kick': 180,'snare': 2800,'hats':9300}[role]//25
    def ratio(a,b):
        return float(np.clip(10*np.log10(max(a,1.e-16)/max(b,1.e-16)),-55,40))
    color = ratio(p[cross:720].sum(),p[first:cross].sum())
    tail = np.nan
    if len(x)>=3*n:
        q = energy(x[2*n:3*n])
        tail = ratio(q[first:720].sum(),p[first:720].sum())
    return color,tail


def _attacks(events, role, source, sections, bpm):
    """Group chord notes, except distinct releases or clearly opposed stereo parts."""
    end_times=np.asarray([s['end'] for s in sections])
    groups=[]
    for i,ev in enumerate(events):
        start=ev['start']
        section=int(np.searchsorted(end_times,start,side='right'))
        require(section<len(sections) and start>=sections[section]['start'],
                'Note outside arrangement sections')
        group=None
        for index,ids in reversed(groups):
            first=events[ids[0]]
            if index!=section or start-first['start']>.022:
                break
            if .62<=ev['duration']/first['duration']<=1.62:
                group=ids
                break
        if group is None:
            group=[]
            groups.append((section,group))
        group.append(i)

    result=[]
    for j,(section,ids) in enumerate(groups):
        end=sections[section]['end']
        measured={}
        for i in ids:
            n=events[i]
            a=n['start']
            if role in PITCHED:
                offset=min(.025,n['duration']*.14)
                stop=min(end,a+n['duration'],a+offset+.115)
                measured[i]=_pitched(source[round((a+offset)*SR):round(stop*SR)],n)
            else:
                next_hit=events[groups[j+1][1][0]]['start'] if j+1<len(groups) else end
                stop=min(a+.12,end,next_hit)
                measured[i]=_hit(source[round(a*SR):round(stop*SR)],role)

        # A chord still contributes a single observation per voice. Pitch
        # separation alone is insufficient evidence for multiple instruments.
        parts=[ids]
        if (role in PITCHED and len(ids)>1 and
                min(abs(measured[i][1]) if np.isfinite(measured[i][1]) else 0 for i in ids)>.55):
            sides=[[i for i in ids if (measured[i][1]>0)==right] for right in (False,True)]
            if all(sides):
                parts=sides
        for part in parts:
            def center(col):
                valid=[measured[i][col] for i in part if np.isfinite(measured[i][col])]
                return float(np.median(valid)) if valid else np.nan
            duration=float(np.median([events[i]['duration'] for i in part]))
            ev=events[part[0]]
            result.append(dict(ids=part,start=ev['start'],training=not sections[section].get('holdout'),
                               duration=np.log2(max(duration*bpm/60,1.e-4)),
                               color=center(0),spatial=center(1) if role in PITCHED else np.nan,
                               tail=center(1) if role=='hats' else np.nan,key=ev['key']))
    return result


def _contrasts(role):
    # (measurement, minimum median difference, qualities below and above)
    if role in PITCHED:
        yield 'duration',1.55,'short','sustain'
        yield 'color',13.,'dark','bright'
        yield 'spatial',.9,'left','right'
    else:
        if role=='hats':
            yield 'openKey',1.,'closed','open'
            yield 'tail',14.,'closed','open'
        yield 'color',12.,'dark','bright'


def _contrast(group,role,field,minimum):
    # Fit a two-cluster threshold using training attacks only. No gain- or
    # pitch-only splits. Require two compact, recurrent modes, not a continuum.
    def feature(a):
        return float(a['key']==46) if field=='openKey' else a[field]
    training=[a for a in group if a['training']]
    values=np.array([feature(a) for a in training])
    measured=values[np.isfinite(values)]
    count=len(measured)
    floor=max(MIN_ATTACKS, int(np.ceil(.12*count)))
    if count<2*floor or count<.65*len(training) or np.ptp(measured)<minimum:
        return None
    ordered=np.sort(measured)
    left,right=np.percentile(ordered,[15,85])
    if right-left<minimum*.75:
        left,right=ordered[floor-1],ordered[-floor]
    for _ in range(8):
        split=(left+right)*.5
        i=int(np.searchsorted(ordered,split,side='right'))
        if i<floor or count-i<floor:
            return None
        left,right=np.median(ordered[:i]),np.median(ordered[i:])
    delta=right-left
    if delta<minimum:
        return None
    if field=='duration':
        # A pair of long sustained chords with different lengths is one part.
        if 2**left>(1.08 if role=='pad' else .68) or 2**right<.9:
            return None
    if field=='tail' and (left>-12 or right<-14):
        return None
    if field=='spatial' and (left>-.25 or right<.25):
        return None
    err=np.minimum(abs(ordered-left),abs(ordered-right))
    if np.percentile(err,80)>.24*delta:
        return None
    # An unmeasurable event goes to the dominant mode. A held-out note
    # can follow the rule but never move its threshold or affect its support.
    major=int(count-i>i)
    children=[[],[]]
    for row in group:
        v=feature(row)
        children[int(v>split) if np.isfinite(v) else major].append(row)
    for child in children:
        times=[a['start'] for a in child if a['training'] and np.isfinite(feature(a))]
        if len(times)<floor or max(times)-min(times)<.35:
            return None
    score=min(2.,delta/minimum)*(1.-float(np.median(err))/delta)*min(i,count-i)/count
    return score, children, [round(float(left),3),round(float(right),3)]


def _voices(group,role):
    leaves=[(group,[])]
    while len(leaves)<LIMITS[role]:
        best=None
        for j,(rows,path) in enumerate(leaves):
            if sum(a['training'] for a in rows)<2*MIN_ATTACKS:
                continue
            for field,minimum,lo,hi in _contrasts(role):
                if any(d['feature']==field for d in path):
                    continue
                choice=_contrast(rows,role,field,minimum)
                if choice and (best is None or choice[0]>best[0]):
                    best=(*choice,j,field,(lo,hi))
        if not best:
            break
        _,children,centers,j,field,labels=best
        if role=='bass' and field=='color' and centers[0]<=-20:
            labels=('sub','body')
        _,path=leaves.pop(j)
        for rows,label in zip(children,labels):
            step=dict(feature=field,centers=centers,group=label)
            leaves.append((rows,[*path,step]))
    # Keep the canonical ID on the best-supported part, independent of holdout.
    return sorted(leaves,key=lambda v:-sum(a['training'] for a in v[0]))


def arrange(source,plan):
    """Fit an immutable layout and record the evidence behind every split."""
    require(np.isfinite(plan['bpm']) and plan['bpm']>0,'Invalid arrangement tempo')
    sections=plan.get('sections') or [dict(start=0,end=len(source)/SR)]
    require(any(not s.get('holdout') for s in sections),'No training material for orchestration')
    tracks={}
    base=base_parts(plan)
    for role in ROLES:
        if not base[role]:
            continue
        events=_attacks(base[role],role,source,sections,plan['bpm'])
        for j,(rows,path) in enumerate(_voices(events,role)):
            name=role if j==0 else '-'.join([role]+[step['group'] for step in path])
            character=next((d['group'] for d in reversed(path)
                            if d['group'] not in ('left','right')),'default')
            reason=' / '.join(step['group'] for step in path) or 'Single active part'
            pan=next((round(.65*d['centers'][int(d['group']=='right')],3)
                      for d in path if d['feature']=='spatial'),0.)
            tracks[name]=dict(role=role,character=character,reason=reason,evidence=path,pan=pan,
                              trainingAttacks=sum(e['training'] for e in rows),
                              indices=sorted(i for e in rows for i in e['ids']))
    layout=dict(version=1,tracks=tracks)
    parts(dict(plan,orchestration=layout))
    return layout


def summary(layout):
    """Compact, human-readable metadata. Keep full note ownership in plan.json."""
    return {name:dict(role=row['role'],character=row['character'],reason=row['reason'],
                      notes=len(row['indices']),trainingAttacks=row['trainingAttacks'])
            for name,row in layout['tracks'].items()}


def inspect(source,bpm=None,meter=None):
    """Share the same normalization and training grid as a new studio project."""
    from session import performance
    common.check(source,4*SR)
    require(bpm is None or 30<=bpm<=300,'Tempo must be between 30 and 300')
    require(meter is None or 2<=meter<=12,'Meter must be between 2 and 12')
    peak=float(np.max(abs(source)))
    require(peak>0 and np.std(source,axis=0).max()>1.e-6,'Need non-silent music')
    x=common.pcm(source*min(1.,.99999/peak))
    return performance(x,bpm,meter,version=1)


def attach(source,plan):
    import instruments
    plan['notes']=instruments._clean(source,plan,{})[3]
    plan['orchestration']=arrange(source,plan)


def main(argv=None):
    parser=argparse.ArgumentParser(description='Inspect the proposed tracks without auditions or rendering.')
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--ffmpeg',type=Path)
    parser.add_argument('--bpm',type=float)
    parser.add_argument('--meter',type=int)
    args=parser.parse_args(argv)
    plan=inspect(common.read(args.source,args.ffmpeg),args.bpm,args.meter)
    tracks=summary(plan['orchestration'])
    print(json.dumps(dict(bpm=plan['bpm'],trackCount=len(tracks),tracks=tracks),indent=2))


if __name__=='__main__':
    main()
