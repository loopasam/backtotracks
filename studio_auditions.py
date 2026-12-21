"""Song-specific audition tools for production, plus replay of existing experiments."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common import SR, TARGETS, digest, dump, gain, load, require, rms, utc
import production41
from session import unstage
from studio_catalog import shortlist
from studio_plan import generated, prepare, requirements, roles, windows
from studio_probe import audition
from studio_selection import choose, context, evaluate_fx, identity, listen, track, _metrics


def build_tracks(picks,notes):
    """Build Wavelength tracks from selected states, effects and project faders."""
    tracks=[]
    for k,row in picks.items():
        if not notes.get(k):
            continue
        fx=[v for v in row['fx'] if v.get('type')!='duck' or notes.get(v['trigger'])]
        current=track(k,row['sound'],notes[k],fx)
        current['gain']=row['gainDb']
        tracks.append(current)
    return tracks


def template(cfg):
    """Reusable Wavelength routing, intentionally empty of performance notes."""
    return dict(tempo=cfg['tempo'],sampleRate=SR,timeSignature=[cfg['beatsPerBar'],4],
                tracks=[dict(name=k,**row['sound'],gain=row['gainDb'],fx=row['fx'],notes=[])
                        for k,row in cfg['roles'].items()],
                master=dict(gain=cfg['masterTrimDb']))


def key_checks(wl,scratch,picks,needs):
    """Check playability after selection without playing any reserved phrase.

    A fresh stem per key and velocity prevents a ringing neighbour from hiding a hole.
    This is a safety check only and never contributes to the selection distances.
    """
    coverage={}
    for k,row in picks.items():
        checks=[(key,vel) for key in needs[k]['requiredKeys'] for vel in (.40,.85)]
        failed={}
        for i in range(0,len(checks),16):
            tracks=[track(f'{k}_{key}_{round(vel*100)}',row['sound'],
                          [dict(key=key,beat=0,vel=vel,dur=.8)]) for key,vel in checks[i:i+16]]
            audio,errors,_=audition(wl,scratch,120,.6,tracks)
            for t in tracks:
                name=t['name']
                if name not in audio or rms(audio[name])<1.e-7:
                    failed[name]=errors.get(name,'Silent key')
        coverage[k]=dict(tested=len(checks),failed=failed)
    return coverage


def check_setup(wl,scratch,clips,picks,goals):
    """Reopen the chosen sounds as an ensemble on each audition. No looping or writing a mix."""
    reports=[]
    for c,ref in zip(clips,_metrics(clips)):
        tracks=build_tracks(picks,c['notes'])
        if not tracks:
            continue
        audio,failed,warnings=audition(wl,scratch,c['bpm'],c['info']['seconds'],tracks)
        item=dict(section=c['info']['section'],seconds=c['info']['seconds'],failed=failed,
                  warnings={k:v for k,v in warnings.items() if v},hashes={})
        for k,x in audio.items():
            item['hashes'][k]=hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
        if audio and not failed:
            mix=sum(x*gain(picks[k]['gainDb']) for k,x in audio.items())
            require(np.isfinite(mix).all() and rms(mix)>1e-8,'Invalid ensemble preview')
            item.update(context=context(mix,ref,goals),profile=production41.profile(mix,SR,goals['span']),
                        peakDb=round(20*np.log10(float(abs(mix).max())),4))
        reports.append(item)
    return reports


def qualify(folder,wl,scratch,bank,results,needs,catalog):
    """Filter unusable mappings before either the first choice or a future swap."""
    from studio_assets import pins
    options={}
    for k,rows in results.items():
        sounds={identity(k,i):v for i,v in enumerate(bank[k])}
        usable=[]
        for row in rows:
            spec=sounds[row['id']]
            if 'loss' not in row:
                # No sound selection evidence for a role heard only outside the auditions.
                # Keep the synthesized default fixed. Never rank on a reserved passage.
                if spec['kind']!='generated' or row['errors']!=['No active training evidence for this role']:
                    continue
                row.update(loss=1.,gainDb=-12.,fallback=True)
            check=key_checks(wl,scratch,{k:spec},needs)[k]
            row['coverage']=check
            try:
                require(not check['failed'],'Missing keys at test velocities')
                assets=pins({k:spec},catalog)
            except (OSError,ValueError) as exc:
                row['errors'].append(str(exc))
                del row['loss']
                continue
            usable.append(dict(**spec,id=row['id'],gainDb=row['gainDb'],fx=[],
                               loss=row['loss'],assets=assets))
        options[k]=usable
        rows.sort(key=lambda r:r.get('loss',1e5))
    dump(folder/'auditions.json',results)
    return options


def propose_sounds(folder,wl,source,plan,catalog,goals,scratch,live):
    """Generate a proposal for a production trial. No ranking occurs in inventory."""
    live.update('Audition','Separating non-reserved excerpts and building sound requirements.')
    spans=windows(plan,source)
    clips=[prepare(plan,source,w) for w in spans]
    needs=requirements(plan,clips)
    candidates=shortlist(catalog,needs)
    built=generated(folder,plan,source)
    bank={k:list(candidates[k])+([built[k]] if k in built else []) for k in needs}
    dump(folder/'bank.json',bank)
    def say(detail):
        live.update('Audition',detail)
    results=listen(folder,wl,scratch,bank,clips,say)
    say('Checking candidate assets and MIDI key coverage before ranking.')
    options=qualify(folder,wl,scratch,bank,results,needs,catalog)
    say('Comparing shortlisted kick and bass pairs at matched stem levels.')
    picks,pairs=choose(bank,results,clips,scratch,goals)
    dump(folder/'pairs.json',pairs)
    changes=evaluate_fx(wl,scratch,clips,picks,goals,say)
    # Keep the role's processing and matched-level adjustment across replacements.
    for k,pick in picks.items():
        base=next(r for r in options[k] if r['id']==pick['id'])
        offset=pick['gainDb']-base['gainDb']
        for r in options[k]:
            r['fx']=pick['fx']
            r['gainDb']=round(float(np.clip(r['gainDb']+offset,-48,12)),4)
    dump(folder/'options.json',options)
    dump(folder/'effects.json',changes)
    live.update('Audition','Checking individual MIDI keys at soft and strong velocities.')
    coverage=key_checks(wl,scratch,picks,needs)
    live.update('Audition','Checking that the selected instruments reopen and play together.')
    checks=check_setup(wl,scratch,clips,picks,goals)
    # One shared trim protects the bus without moving any relative instrument levels.
    peak=max((q['peakDb'] for q in checks if 'peakDb' in q),default=-6.)
    trim=min(0.,-3.-peak)
    problems=[f'{k}: no usable candidate in training passages' for k in needs if k not in picks]
    problems.extend(f'{k}: missing playback on {", ".join(v["failed"])}'
                    for k,v in coverage.items() if v['failed'])
    if not checks or any(r['failed'] for r in checks):
        problems.append('One or more ensemble tests failed')
    counts={k:dict(tried=len(v),usable=sum('loss' in r for r in v)) for k,v in results.items()}
    return dict(version=1,mode='sound-proposal',ready=not problems,issues=problems,
        tempo=plan['bpm'],beatsPerBar=plan['beats_per_bar'],duration=len(source)/SR,
        windows=spans,requirements=needs,roles=picks,counts=counts,masterTrimDb=round(trim,4),
        routes={k:('drums' if r in ('kick','snare') else r) for k,r in roles(plan).items()},
        ensemble=checks,coverage=coverage,targets=goals,proposedLevelLufs=goals['targetLufs'],
        engine=str(wl),engineHash=digest(wl),passCount=0)


def lock(folder,config,catalog):
    from studio_assets import pins
    assets=pins(config['roles'],catalog)
    files=['inputs.json','plan.json','catalog.json','targets.json','bank.json','auditions.json',
           'effects.json','pairs.json','studio.json','studio-template.json']
    dump(folder/'studio.lock.json',dict(created=utc(),assets=assets,files={f:digest(folder/f) for f in files}))


def load_studio(folder,wl=None):
    """Return the private instrument map only if its inputs, assets and targets still match."""
    from studio_assets import pins
    folder=Path(folder).resolve()
    saved=load(folder/'studio.lock.json')
    mandatory={'inputs.json','plan.json','targets.json','studio.json','catalog.json','bank.json',
               'auditions.json','effects.json','pairs.json','studio-template.json'}
    require(set(saved['files'])==mandatory,'Incomplete studio lock')
    for name,h in saved['files'].items():
        require(digest(folder/name)==h,'Studio file changed: '+name)
    cfg=load(folder/'studio.json')
    require(cfg['mode'] in ('setup-only','sound-proposal') and cfg['version']==1,'Unknown setup format')
    require(cfg['targets']==load(folder/'targets.json') and cfg['targets']['scores']==TARGETS,'Changed targets')
    require(cfg['engineHash']==digest(wl or cfg['engine']),'Wavelength binary changed')
    require(template(cfg)==load(folder/'studio-template.json'),'Changed template')
    require(pins(cfg['roles'],load(folder/'catalog.json'))==saved['assets'],'Studio assets changed')
    for item in load(folder/'inputs.json')['files']:
        file=(folder/item['file']).resolve()
        require(file.is_relative_to(folder) and digest(file)==item['sha256'],'Input changed')
    return cfg


def make_job(folder,notes,wl=None):
    """Attach caller-supplied Wavelength notes to a checked setup, without rendering."""
    cfg=load_studio(folder,wl)
    require(cfg['ready'],'Setup still has unresolved roles')
    require(not set(notes).difference(cfg['roles']),'Part is missing from this studio')
    job=template(cfg)
    job['tracks']=build_tracks(cfg['roles'],notes)
    require(job['tracks'],'Supply at least one active part')
    return job


def verify(folder,wl=None):
    cfg=load_studio(folder,wl)
    require(cfg['ready'],'Setup still has unresolved roles')
    source,_,_=unstage(folder)
    plan=load(folder/'plan.json')
    require(windows(plan,source)==cfg['windows'],'Passage selection changed')
    clips=[prepare(plan,source,w) for w in cfg['windows']]
    with TemporaryDirectory(dir=folder) as scratch:
        coverage=key_checks(wl or cfg['engine'],Path(scratch),cfg['roles'],cfg['requirements'])
        require(coverage==cfg['coverage'],'Instrument key coverage changed')
        fresh=check_setup(wl or cfg['engine'],Path(scratch),clips,cfg['roles'],cfg['targets'])
    require([q['hashes'] for q in fresh]==[q['hashes'] for q in cfg['ensemble']] and
            all(not q['failed'] for q in fresh),'One or more probe stems changed')
    print('Verified: input hashes, assets, settings, targets, key coverage and identical ensemble stems.',flush=True)
    return cfg
