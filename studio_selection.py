"""Finite auditions on short excerpts only. No full-song rendering or pass search."""
from itertools import product
import math
import numpy as np

from common import SR, dump, gain, rms, require, db
import production41
from studio_plan import ROLES, width_db
from studio_match import compare
from studio_probe import audition


def identity(role, i):
    return f'{role}{i:02}'


def track(name, sound, notes, fx=()):
    """Wavelength's string name is also the sidechain key. No reference clips."""
    require('plugin' in sound and sound['plugin']!='builtin:audio','Invalid candidate instrument')
    return dict(**sound,name=name,notes=notes,fx=list(fx),gain=-24)


def listen(folder, wl, scratch, bank, clips, progress):
    """Measure the same events for every option. Require coverage of both phrases."""
    results={r:[] for r in bank}
    for role,choices in bank.items():
        family=choices[0].get('role',role) if choices else role
        eligible=[(j,c) for j,c in enumerate(clips) if c['notes'][role]
                  and rms(c['reference'][role])>1e-7]
        rows=[dict(id=identity(role,i),name=spec['name'],kind=spec['kind'],
                   trials=[],errors=[],warnings=[]) for i,spec in enumerate(choices)]
        unit='excerpt' if len(eligible)==1 else 'excerpts'
        progress(f'{role.capitalize()} · {len(choices)} instruments on {len(eligible)} {unit}')
        for j,c in eligible:
            notes=c['notes'][role]
            tracks=[track(row['id'],spec['sound'],notes) for row,spec in zip(rows,choices)]
            audio,failures,warnings=audition(wl,scratch,c['bpm'],c['info']['seconds'],tracks)
            for row in rows:
                key=row['id']
                row['warnings']+=warnings.get(key,[])
                if key not in audio:
                    row['errors'].append(failures.get(key,'No audio'))
                    continue
                try:
                    test=compare(family,c['reference'][role],audio[key],notes,c['bpm'])
                    if not np.isfinite([test['gainDb'],test['loss']]).all() or test['gainDb']>30:
                        raise ValueError('Insufficient or invalid playback level')
                    row['trials'].append(dict(section=c['info']['section'],**test))
                    np.save(scratch/f'{key}-{j}.npy',audio[key].astype('f4'),allow_pickle=False)
                except ValueError as err:
                    row['errors'].append(str(err))
            del audio
        for row in rows:
            row['warnings']=sorted(set(row['warnings']))
            if not eligible:
                row['errors'].append('No active training evidence for this role')
            if row['errors']:
                continue
            losses=[v['loss'] for v in row['trials']]
            row['gainDb']=round(float(np.clip(np.median([v['gainDb'] for v in row['trials']]),-48,12)),4)
            row['loss']=round(.75*float(np.mean(losses))+.25*max(losses)+.03*bool(row['warnings']),7)
        results[role]=sorted(rows,key=lambda z:(z.get('loss',1e5),z['id']))
        dump(folder/'auditions.json',results)
    return results


def tonal(x):
    """Relative energy in the same seven bands as the professional profiles."""
    size=5760
    chunks=np.lib.stride_tricks.sliding_window_view(x,size,axis=0)[::2400]
    spec=np.abs(np.fft.rfft(chunks*np.hanning(size),axis=-1))**2
    power=spec.mean(axis=(0,1))
    ix=np.searchsorted(np.fft.rfftfreq(size,1/SR),production41.EDGES)
    p=np.add.reduceat(power,ix)[:-1]
    return 10*np.log10(np.maximum(p/max(1e-20,p.sum()),1e-13))


def outside(value, observations):
    data=np.asarray(observations)
    return np.abs(value-np.clip(value,data.min(axis=0),data.max(axis=0)))


def bass_motion(x):
    # Smoothed low-band energy captures a long kick masking the next bass event.
    blocks=np.lib.stride_tricks.sliding_window_view(x,3840,axis=0)[::960]
    spec=np.fft.rfft(blocks*np.hanning(3840),axis=-1)[:,:,2:11]
    p=(abs(spec)**2).mean(axis=(1,2))
    return np.clip(10*np.log10((p+1e-10)/(p.mean()+1e-10)),-25,15)


def context(x, target, goals):
    """Small distances are better. A pro range is a band of acceptable values."""
    color=tonal(x)
    bands=outside(color,goals['bands'])/np.array(production41.TOLERANCES)
    balance=outside(color[0]-color[1],goals['bass'])
    width=width_db(x)
    spread=min(float(outside(width,goals['widthDb'])),24)
    src_width=min(abs(width-target['width']),24)
    contour=float(np.mean(abs(bass_motion(x)-target['motion'])))
    # Absolute losses are used only for paired comparisons on identical excerpts.
    cost=(.36*float(np.mean(np.minimum(bands,2)))/2+
          .18*min(float(balance)/6,1.)+.20*min(contour/8,1.)+
          .16*spread/24+.10*src_width/24)
    return dict(cost=round(cost,7),widthDb=width,lowRatioDb=round(float(color[0]-color[1]),3),
                bandDb=color.round(2).tolist(),lowMotionErrorDb=round(contour,3))


def phase_options(role,bpm,has_kick):
    """A dry control and a small, predeclared bank of production alternatives."""
    if role=='bass':
        q=[[dict(type='saturate',drive=3,mix=.35)]]
        if has_kick:
            q.append([dict(type='duck',trigger='kick',depth=3,attack=4,hold=20,
                           release=round(min(180,15000/bpm)))])
        return q
    if role in ('lead','pad'):
        return [[dict(type='eq',bands=[dict(type='highpass',freq=140 if role=='lead' else 100)])],
                [dict(type='reverb',decay=round(120/bpm,2),mix=.16,highpass=190)],
                [dict(type='chorus',mix=.22)],
                [dict(type='delay',time=.75,feedback=.18,mix=.14)]]
    if role=='kick':
        return [[dict(type='eq',bands=[dict(type='highpass',freq=38)])],
                [dict(type='compressor',threshold=-15,ratio=2.,attack=12,release=75)]]
    return [[dict(type='eq',bands=[dict(type='highpass',freq=420 if role=='hats' else 140)])],
            [dict(type='reverb',decay=.55,mix=.13,highpass=240)]]


def _dry(scratch, k, j, row):
    path=scratch/f'{row["id"]}-{j}.npy'
    if not path.exists():
        return None
    return np.load(path,allow_pickle=False).astype('f8')*gain(row['gainDb'])


def _average(rows):
    return float(np.mean(rows)) if rows else 0.


def _metrics(clips):
    return [dict(motion=bass_motion(c['source']),width=width_db(c['source'])) for c in clips]


def choose(bank,results,clips,scratch,goals):
    """Compare a fixed grid of kick/bass pairs on the same pre-recorded stems."""
    ranks={k:[row for row in rows if 'loss' in row] for k,rows in results.items()}
    leaders={k:rows[0] for k,rows in ranks.items() if rows}
    pairs=[]
    features=_metrics(clips)
    if 'bass' in leaders and 'kick' in leaders:
        fixed=[]
        for j,c in enumerate(clips):
            backing=np.zeros_like(c['source'])
            for k,row in leaders.items():
                if k not in ('kick','bass'):
                    part=_dry(scratch,k,j,row)
                    if part is not None:
                        backing+=part
            fixed.append(backing)
        for kick,bass in product(ranks['kick'][:3],ranks['bass'][:3]):
            contexts=[]
            for j,bed in enumerate(fixed):
                a,b=_dry(scratch,'kick',j,kick),_dry(scratch,'bass',j,bass)
                if a is not None and b is not None:
                    contexts.append(context(bed+a+b,features[j],goals))
            if contexts:
                loss=.60*(kick['loss']+bass['loss'])/2+.40*_average([x['cost'] for x in contexts])
                pairs.append(dict(kick=kick['id'],bass=bass['id'],loss=round(loss,7),contexts=contexts))
        pairs.sort(key=lambda x:x['loss'])
        if pairs:
            for k in ('kick','bass'):
                leaders[k]=next(row for row in ranks[k] if row['id']==pairs[0][k])
    picks={}
    for k,row in leaders.items():
        choices={identity(k,i):v for i,v in enumerate(bank[k])}
        spec=choices[row['id']]
        other=next((x for x in ranks[k] if x['id']!=row['id']),None)
        picks[k]=dict(**spec,id=row['id'],loss=row['loss'],gainDb=row['gainDb'],fx=[],
                      warnings=row['warnings'],alternate=(
                       dict(**choices[other['id']],gainDb=other['gainDb'],loss=other['loss']) if other else None))
    return picks,pairs


def evaluate_fx(wl,scratch,clips,picks,goals,progress):
    """Audition fixed effects in parallel. Keep a change only for a matched improvement."""
    tests={k:{} for k in picks}
    features=_metrics(clips)
    for j,c in enumerate(clips):
        progress(f'Comparing dry and processed sounds · section {c["info"]["section"]}')
        dry={k:v for k,row in picks.items() if (v:=_dry(scratch,k,j,row)) is not None}
        if not dry:
            continue
        mix=sum(dry.values())
        base=context(mix,features[j],goals)['cost']
        tracks=[]
        if 'kick' in dry:
            tracks.append(track('kick',picks['kick']['sound'],c['notes']['kick']))
        for k in dry:
            family=picks[k].get('role',k)
            for i,fx in enumerate(phase_options(family,c['bpm'],'kick' in dry)):
                key=f'{k}fx{i}'
                tests[k].setdefault(key,dict(fx=fx,checks=[],errors=[]))
                tracks.append(track(key,picks[k]['sound'],c['notes'][k],fx))
        requested={t['name'] for t in tracks}
        wet,failures,warnings=audition(wl,scratch,c['bpm'],c['info']['seconds'],tracks)
        for k in dry:
            ref,nn=c['reference'][k],c['notes'][k]
            family=picks[k].get('role',k)
            clean=compare(family,ref,dry[k],nn,c['bpm'])['loss']
            for key,row in tests[k].items():
                if key not in requested:
                    continue
                if key not in wet:
                    row['errors'].append(failures.get(key,'Unavailable effect or trigger'))
                    continue
                v=wet[key]
                trim=float(db(rms(dry[k])/max(1e-12,rms(v))))
                if not -48<=trim<=12:
                    row['errors'].append('Unsafe effect trim')
                    continue
                v=v*gain(trim)
                if rms(v-dry[k]) < 1.e-5*rms(dry[k]):
                    row['errors'].append('No measurable effect')
                    continue
                try:
                    after=compare(family,ref,v,nn,c['bpm'])['loss']
                    cost=context(mix-dry[k]+v,features[j],goals)['cost']
                    change=.60*(clean-after)+.40*(base-cost)
                    row['checks'].append(dict(section=c['info']['section'],gainDb=trim,
                        delta=round(change,7),dryFit=clean,wetFit=after,dryContext=base,wetContext=cost,
                        warnings=warnings.get(key,[])))
                except ValueError as exc:
                    row['errors'].append(str(exc))
        del wet
    for k,group in tests.items():
        accepted=[]
        for row in group.values():
            if not row['errors'] and row['checks']:
                delta=[q['delta'] for q in row['checks']]
                row['meanImprovement']=round(_average(delta),7)
                if row['meanImprovement']>.002 and min(delta)>=-.008:
                    accepted.append(row)
        if accepted:
            best=max(accepted,key=lambda x:x['meanImprovement'])
            best['selected']=True
            picks[k]['fx']=best['fx']
            picks[k]['gainDb']=round(float(np.median([v['gainDb'] for v in best['checks']])),4)
    return tests
