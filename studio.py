"""Prepare a Back to Tracks studio. Standalone setup never starts a production pass."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from common import SR, TARGETS, Status, digest, dump, executable, gain, load, require, rms, utc
import production41
from session import stage, transcribe, unstage
from studio_catalog import discover
from studio_plan import generated, prepare, requirements, targets, windows
from studio_probe import audition
from studio_selection import choose, context, evaluate_fx, listen, track, _metrics


def options(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True,help='Empty private setup directory')
    p.add_argument('--source',type=Path)
    p.add_argument('--references',nargs='+',type=Path)
    p.add_argument('--library',type=Path,action='append',default=[],help='Local sample root. Repeat for extra roots.')
    p.add_argument('--state',action='append',default=[],help='Optional trusted preset, e.g. vst3:Name=path.vstpreset')
    p.add_argument('--wavelength',type=Path)
    p.add_argument('--ffmpeg',type=Path)
    p.add_argument('--bpm',type=float)
    p.add_argument('--meter',type=int)
    p.add_argument('--verify',action='store_true',help='Check an existing lock and replay its short tests only')
    a=p.parse_args(argv)
    if a.verify:
        if any([a.source,a.references,a.library,a.state,a.bpm is not None,a.meter is not None]):
            p.error('Verification cannot change the setup')
    else:
        if a.source is None or len(a.references or []) not in (2,3):
            p.error('Supply one source and two or three references')
        if a.bpm is not None and not 30<=a.bpm<=300:p.error('Tempo must be between 30 and 300')
        if a.meter is not None and not 2<=a.meter<=12:p.error('Meter must be between 2 and 12')
    return a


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


def configure(folder,wl,source,plan,catalog,goals,scratch,live):
    live.update('Setup','Separating non-reserved excerpts and building sound requirements.')
    spans=windows(plan,source)
    clips=[prepare(plan,source,w) for w in spans]
    needs=requirements(plan,clips)
    built=generated(folder,plan,source)
    bank={k:list(catalog['candidates'][k])+([built[k]] if k in built else []) for k in needs}
    dump(folder/'bank.json',bank)
    def say(detail):
        live.update('Audition',detail)
    results=listen(folder,wl,scratch,bank,clips,say)
    say('Comparing shortlisted kick and bass pairs at matched stem levels.')
    picks,pairs=choose(bank,results,clips,scratch,goals)
    dump(folder/'pairs.json',pairs)
    changes=evaluate_fx(wl,scratch,clips,picks,goals,say)
    dump(folder/'effects.json',changes)
    live.update('Setup','Checking individual MIDI keys at soft and strong velocities.')
    coverage=key_checks(wl,scratch,picks,needs)
    live.update('Setup','Checking that the selected instruments reopen and play together.')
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
    return dict(version=1,mode='setup-only',ready=not problems,issues=problems,
        tempo=plan['bpm'],beatsPerBar=plan['beats_per_bar'],duration=len(source)/SR,
        windows=spans,requirements=needs,roles=picks,counts=counts,masterTrimDb=round(trim,4),
        routes=dict(lead='lead',pad='pad',bass='bass',kick='drums',snare='drums',hats='hats'),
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
    require(cfg['mode']=='setup-only' and cfg['version']==1,'Unknown setup format')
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


def main(a):
    folder=a.out.resolve()
    if a.verify:
        return verify(folder,a.wavelength)
    require(not folder.exists() or not any(folder.iterdir()),'Choose an empty studio directory')
    wl=executable('wavelength',a.wavelength)
    folder.mkdir(parents=True,exist_ok=True)
    live=Status(folder,a.source.stem)
    live.update('Setup','Preparing project. Production disabled.',mode='setup-only')
    try:
        manifest=stage(folder,a.source,a.references,a.ffmpeg,a.bpm,a.meter)
        plan=transcribe(folder)
        source,pros,_=unstage(folder)
        live=Status(folder)
        live.update('Setup','Measuring mix reference ranges and freezing targets.')
        goals=targets(pros,plan,manifest)
        del pros
        dump(folder/'targets.json',goals)
        with TemporaryDirectory(dir=folder) as temp:
            scratch=Path(temp)
            live.update('Setup','Scanning local instruments and trusted sample folders.')
            catalog=discover(wl,a.library,a.state,scratch)
            dump(folder/'catalog.json',catalog)
            cfg=configure(folder,wl,source,plan,catalog,goals,scratch,live)
        dump(folder/'studio.json',cfg)
        dump(folder/'studio-template.json',template(cfg))
        lock(folder,cfg,catalog)
        load_studio(folder,wl)
        from studio_report import report
        report(folder)
        live.update('Setup complete' if cfg['ready'] else 'Setup incomplete',
                    'Stopped before production. No passes created.',finished=True,ready=cfg['ready'],
                    instruments={k:v['name'] for k,v in cfg['roles'].items()})
        print(folder/'studio.json')
        return cfg
    except (Exception,KeyboardInterrupt) as exc:
        Status(folder).update('Setup interrupted',str(exc) or 'Interrupted',ready=False)
        raise


if __name__=='__main__':
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ.setdefault(key,'1')
    if not main(options())['ready']:
        raise SystemExit(2)
