"""Create an input-only snapshot. The actual controller only sees the staged WAV files."""
from common import *
def stage(folder,source,refs,ffmpeg=None,bpm=None,meter=None,pass_limit=None):
    folder,source=Path(folder),Path(source)
    require(len(refs) in (2,3),'Select two or three production references')
    require(not (folder/'inputs.json').exists() and not (folder/'passes').exists(),'Use a new output directory')
    live=Status(folder,source.stem)
    origins=[source]+list(map(Path,refs))
    ids=[digest(f) for f in origins]
    require(len(set(ids))==len(ids),'Repeated recording')
    specs=[]; names=[]; seen=set()
    for i,f in enumerate(origins):
        live.update('Inputs','Checking recording '+str(i+1)+' of '+str(len(origins)))
        z=read(f,ffmpeg)
        require(len(z)>=SR*4 and rms(z)>1.e-6 and np.std(z,axis=0).max()>1.e-6,'Need four seconds or more of non-silent music per file')
        key=hashlib.sha256(np.round(z/rms(z),3).astype('<f4').tobytes()).hexdigest()
        require(key not in seen,'Duplicate normalized recording')
        seen.add(key)
        peak=float(np.max(np.abs(z)))
        trim=min(1.,.99999/peak)
        dest='source.wav' if not i else f'inputs/reference-{i}.wav'
        snapshot=write(folder/dest,z*trim)
        row=dict(name=f.name,inputHash=ids[i],file=dest,sha256=snapshot,duration=len(z)/SR,gain=trim)
        specs.append(row)
        if not i:
            live.update('Inputs','Source verified',source=dest,duration=len(z)/SR,spectrum=spectrum(z))
        else:
            names.append(f.stem)
            live.data.setdefault('proSpectra',[]).append(spectrum(z))
    manifest=dict(files=specs,bpm=bpm,beats_per_bar=meter)
    if pass_limit is not None:
        manifest['passLimit']=pass_limit
    if (folder/'inventory.json').is_file():
        manifest['inventoryHash']=digest(folder/'inventory.json')
        # Opt in at staging so older saved projects replay with their original score.
        manifest['orchestrationVersion']=1
    dump(folder/'inputs.json',manifest)
    live.update('Inputs','Audio snapshot complete. Only the source and professional recordings enter the analysis.',references=names)
    return manifest

def unstage(folder):
    m=load(folder/'inputs.json')
    require(len(m['files']) in (3,4),'Unexpected input count')
    batch=[]
    for item in m['files']:
        file=(folder/item['file']).resolve()
        require(file.is_relative_to(folder.resolve()) and digest(file)==item['sha256'],'Input changed')
        batch.append(read(file))
    return batch[0],batch[1:],m

def training_grid(plan,duration):
    """Non-overlapping passages, including pickup and release, reserved before rendering."""
    beat=60./plan['bpm']
    span=beat*plan['beats_per_bar']*4
    first=plan['origin']
    cuts=[0.]
    mark=first+span
    while mark<=duration-max(3.25,span*.5):
        if mark-cuts[-1]>=3.25:cuts.append(mark)
        mark+=span
    if len(cuts)==1 and duration>=8:cuts.append(duration/2)
    cuts.append(duration)
    windows=[]
    for j,(u,v) in enumerate(zip(cuts,cuts[1:])):
        section=max(plan['sections'],key=lambda s:min(v,s['end'])-max(u,s['start']),default={})
        windows.append(dict(start=u,end=v,label=str(section.get('label','Phrase'))+' · '+str(j+1),holdout=False))
    # Reserve a passage near the final third and then every fourth one.
    if len(windows)>=2:
        for j in range(min(len(windows)-1,2),len(windows),4):windows[j]['holdout']=True
    return windows

def performance(x,bpm,meter,version=None):
    """Share transcription and training boundaries between preview and production."""
    from analysis import analyze
    plan=analyze(x,bpm,meter)
    require(set(plan['notes'])==set(ROLES) and sum(map(len,plan['notes'].values()))>0,'No instrument notes recovered')
    plan['structure']=plan['sections']
    plan['sections']=training_grid(plan,len(x)/SR)
    if version is not None:
        require(version==1,'Unknown orchestration version')
        import arrangement
        arrangement.attach(x,plan)
    return plan

def transcribe(folder):
    x,_,m=unstage(folder)
    live=Status(folder)
    live.update('Analysis','Fitting pulse, meter, downbeat, sections and instrument notes from the stereo WAV.')
    plan=performance(x,m['bpm'],m['beats_per_bar'],m.get('orchestrationVersion'))
    counts={k:len(v) for k,v in plan['notes'].items()}
    plan['counts']=counts
    plan['analyzerHash']=digest(HERE/'analysis.py')
    dump(folder/'plan.json',plan)
    meta={k:v for k,v in plan.items() if k not in ('notes','diagnostics','orchestration')}
    if 'orchestration' in plan:
        import arrangement
        meta['tracks']=arrangement.summary(plan['orchestration'])
    meta['warnings']=plan.get('diagnostics',{}).get('warnings',[])
    meta['confidence']=plan.get('diagnostics',{}).get('confidence')
    tracks=f" · {len(meta['tracks'])} instrument tracks" if 'tracks' in meta else ''
    live.update('Transcription',f"{plan['bpm']:.2f} BPM · {plan['beats_per_bar']}/4 · {sum(counts.values())} note events{tracks}. Performance map saved.",plan=meta)
    return plan
