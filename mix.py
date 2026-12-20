"""Continuous render, safety limiter and adaptive production goals."""
from common import *
from grader import meters
import production41

def goal(pros,plan):
    span=4*plan['beats_per_bar']*60/plan['bpm']
    ps=[production41.profile(x,SR,span) for x in pros]
    loudness=[meters(z)['lufs'] for z in pros]
    return dict(bands=[p['bandsDb'] for p in ps],bass=[p['lowRatioDb'] for p in ps],
                sustain=[p['persistentDb'] for p in ps],loudness=loudness,
                targetLufs=float(np.clip(np.median(loudness)-.65,-21,-12.75)),span=span)

def master(stems,target):
    """One linked gain curve, with lookahead. Guard the return and all isolated files."""
    require(np.isfinite(target),'Invalid target level')
    require(set(stems)==set(ALL) and len({check(x).shape for x in stems.values()})==1,'Invalid stem dimensions')
    y=sum(stems.values())
    check(y)
    require(rms(y)>1.e-7,'Silent native mix')
    level=meters(y)['lufs']
    volume=float(gain(np.clip(target-level,-30,30)))
    n=len(y)
    absmax=np.max(abs(y),1)/gain(-1.65)
    for track in stems.values():absmax=np.maximum(absmax,np.max(abs(track),1)/.996)
    pk=np.maximum.reduceat(absmax,np.arange(0,n,48))*volume
    initial=1/np.maximum(1,pk)
    ctrl=initial.copy()
    for j in range(1,min(6,len(pk))):ctrl[:-j]=np.minimum(ctrl[:-j],initial[j:])
    for j in range(1,min(57,len(pk))):
        ctrl[j:]=np.minimum(ctrl[j:],1+(initial[:-j]-1)*(1-(j-1)/56)**2)
    shape=np.interp(np.arange(n),48*np.arange(len(pk))+24,ctrl)
    scale=volume*np.minimum(shape,1/np.maximum(1.,absmax*volume))
    peak=meters(y*scale[:,None])['truePeakDb']
    if peak>-1.01:scale*=gain(-1.01-peak)
    return {k:a*scale[:,None] for k,a in stems.items()}

def native(folder,wl):
    from instruments import render
    from session import unstage
    source,pros,info=unstage(folder)
    plan=load(folder/'plan.json')
    require(plan['analyzerHash']==digest(HERE/'analysis.py'),'Transcription code changed. Repeat analysis.')
    live=Status(folder)
    live.update('Sound design','Selecting generated instruments and velocity layers. Exporting MIDI and rendering native stems in Wavelength.')
    native_folder=folder/'Wavelength'
    parts=render(native_folder,source,plan,wl)
    choices=load(native_folder/'choices.json')
    live.update('Render','Wavelength recorded the full continuous take. Measuring the professional references.',instruments=choices['settings']['voices'])
    goals=goal(pros,plan)
    dump(folder/'targets.json',goals)
    print_stems(folder/'passes/1',master(parts,goals['targetLufs']))
    native_files=['job.json','Song.mid','choices.json']
    dump(folder/'native.json',dict(assets={k:digest(native_folder/k) for k in native_files},instrumentCode=digest(HERE/'instruments.py'),
                                  wav=digest(folder/'passes/1/render.wav'),analysis=digest(folder/'plan.json'),exe=digest(wl)))
    live.update('Baseline','Native take ready. Checking transcription, performance, timbre and production.')
