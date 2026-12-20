"""Instrument-aware comparison and phrase shapes. Inputs are time-aligned stereo at 48 kHz."""
import json
from pathlib import Path

import numpy as np
import engine, production, separate4

SR = engine.SR
ROLES = separate4.ROLES
LABELS = dict(zip(ROLES, ("Lead", "Pad / backing", "Bass", "Kick and snare", "Hats")))
# Source overlap is greatest in the broad pad residual. Compare it conservatively.
WEIGHTS = dict(lead=1., pad=.40, bass=.85, drums=1., hats=.7)
MAXIMA = dict(stemBalance=10, instruments=10, progression=10, transitions=8)
EDGES = [20,60,100,160,250,400,630,1000,1600,2500,4000,6300,10000,16000,20000]


def db(x):
    return 10*np.log10(np.maximum(x,1.e-12))


def credit(error, half):
    return np.exp2(-np.square(np.minimum(np.abs(error)/half, 20.)))


def native(folder, sha, audio, reader):
    """Check every stem and residual against the master. No external filenames from JSON."""
    if (audio.ndim != 2 or audio.shape[1] != 2 or not len(audio)
            or not np.isfinite(audio).all() or np.max(np.abs(audio)) > 1.):
        raise ValueError("Invalid stereo master or samples above full scale")
    folder = Path(folder)
    meta = json.loads((folder/'manifest.json').read_text('utf8'))
    if meta["renderSha256"]!=sha or set(meta['parts'])!=set(ROLES):
        raise ValueError("Stem set attached to another render or incomplete")
    pieces, hashes = {}, {}
    for key in [*ROLES, "residual"]:
        x,sr,h=reader(folder/(key+".wav"))
        want=meta["residualSha256"] if key=="residual" else meta["parts"][key]["sha256"]
        if (sr!=SR or x.shape!=audio.shape or h!=want
                or not np.isfinite(x).all() or np.max(np.abs(x)) > 1.):
            raise ValueError("Invalid stem "+key)
        pieces[key],hashes[key]=x,h
    if np.max(np.abs(sum(pieces.values())-audio))>2.e-6:
        raise ValueError("Stem sum differs from master")
    residual=pieces.pop("residual")
    if np.mean(residual**2)>.1*np.mean(audio**2):
        raise ValueError("Excessive unassigned stem signal")
    return pieces,hashes


def _profile(x, rms):
    """Relative role energy, 300 ms levels, and log-frequency band envelopes."""
    if not np.isfinite(rms) or rms < 0 or not np.isfinite(x).all():
        raise ValueError("Expected finite role audio and a nonnegative mix RMS")
    if rms == 0 or len(x) < 14400:
        # No complete level window or no audible master. An empty observation
        # must not earn agreement, even when both inputs are silent.
        return dict(level=-120., levels=np.empty(0), shapes=[])
    x=x/max(rms,1.e-9)
    blocks=len(x)//14400
    levels=db(np.mean(x[:blocks*14400].reshape(blocks,-1)**2,axis=1))
    n=6000
    win=np.hanning(n)
    frames=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::3000]
    rows=[]
    for idx in range(0,len(frames),32):
        power=np.mean(np.abs(np.fft.rfft(frames[idx:idx+32]*win,axis=-1))**2,axis=1)
        rows.append(production._bands(power,SR,EDGES))
    spectra=np.vstack(rows)
    strength=spectra.sum(axis=1)
    spectrum=spectra.sum(axis=0)
    shape=np.sqrt(spectrum/max(float(spectrum.sum()),1.e-12))
    # Compare the sound of the early and sustained parts even if two spectra average out.
    p=np.pad(strength,(1,0))[:-1]
    onset=strength>1.6*p
    mask=strength>max(1.e-12,.01*strength.max())
    shapes=[]
    for use in (onset,~onset):
        mass=spectra[mask & use].sum(axis=0)
        shapes.append(np.sqrt(mass/mass.sum()) if mass.sum()>0 else shape)
    return dict(level=float(db(np.mean(x*x))), levels=levels, shapes=[shape,*shapes])


def _compare(left,right):
    if not left['levels'].size or not right['levels'].size:
        return 0.,0.,0.
    active=(left['levels']>-40)|(right['levels']>-40)
    if not np.any(active):
        return 0.,0.,0.
    delta=np.abs(np.maximum(left['levels'][active],-50)-np.maximum(right['levels'][active],-50))
    amount=abs(left['level']-right['level'])
    level=.45*credit(amount,4)+.35*np.mean(credit(delta,5))+.2*credit(np.percentile(delta,90),7)
    # Hellinger distance of relative power distributions, averaged over attack/body/whole.
    diff=[np.linalg.norm(a-b)/np.sqrt(2) for a,b in zip(left["shapes"],right["shapes"])]
    color=credit(np.dot(diff,[.5,.25,.25]),.35)
    if min(left['level'],right['level']) < -55 and amount > 12:
        return 0.,0.,float(np.percentile(delta,90))
    return float(level),float(color),float(np.percentile(delta,90))


def roles(ref,cand,reference,estimated,known=None,hashes=None):
    """Symmetric estimates control for separation bias. Verified captures also contribute."""
    if ref.raw.shape != cand.raw.shape or any(
            group[k].shape != ref.raw.shape for group in (reference,estimated,known)
            if group is not None for k in ROLES):
        raise ValueError("Role estimates and mixes must be aligned and equal length")
    evaluation=separate4.validate(known,estimated) if known is not None else {}
    meta=dict(method="Offline harmonic and percussive separation with pitch tracking",
              candidateMethod="Provided stereo stems" if known is not None else "Estimated from stereo",
              roles=[], hashes=hashes or {}, validation=evaluation,
              note="Confidence measures recovery from this render. Source parts are estimates.")
    if known is not None:
        meta['residualDb']=(round(float(db(np.mean((cand.raw-sum(known.values()))**2)/(cand.rms**2))),2)
                            if cand.rms > 0 else None)
    rows=[]
    for k in ROLES:
        l=_profile(reference[k],ref.rms)
        r=_profile(estimated[k],cand.rms)
        a,b,tail=_compare(l,r)
        sdr=evaluation.get(k,{}).get('siSdrDb')
        confidence='Unknown' if sdr is None else ('High' if sdr>=10 else 'Moderate' if sdr>=5 else 'Low')
        actual=r
        if known is not None:
            actual=_profile(known[k],cand.rms)
            v,w,_=_compare(l,actual)
            blend=.35*WEIGHTS[k]
            a=(1-blend)*a+blend*v
            b=(1-blend)*b+blend*w
        meta['roles'].append(dict(id=k,label=LABELS[k],confidence=confidence,siSdrDb=sdr,
              sourceDb=round(l['level'],2),candidateDb=round(actual['level'],2),
              estimatedDb=round(r['level'],2), balancePct=round(a*100,1), characterPct=round(b*100,1)))
        if l["level"] < -45 and r["level"] < -45 and actual["level"] < -45:
            continue
        rows.append(dict(id=k,label=LABELS[k],weight=WEIGHTS[k],balance=a,color=b,
                         deltaDb=round(actual['level']-l['level'],2),p90Db=round(tail,2)))
    pts,why={},{}
    for name,col,metric in [('stemBalance','balance','level and movement'),('instruments','color','spectral shape')]:
        # The lead already has a dedicated harmonic check. Focus the color score on the backing.
        used=[v for v in rows if name=='stemBalance' or v['id']!='lead']
        if not used:
            pts[name]=0.
            why[name]=dict(summary='No active comparable roles.',parts=[])
            continue
        weights=[row['weight'] for row in used]
        value=np.average([row[col] for row in used],weights=weights)
        weakest=min(used,key=lambda row:row[col])
        pts[name]=round(float(value*10),3)
        why[name]=dict(summary=f"Weakest {metric} match in {weakest['label'].lower()} ({weakest[col]:.0%}).",
                       parts=[dict(role=v['id'],credit=round(v[col],4),deltaDb=v['deltaDb'],p90Db=v['p90Db']) for v in used])
    return pts,why,meta


def phrase(ref,cand,*,origin,bpm,beats_per_bar):
    """Local trajectories and bar-boundary contrasts. Descriptive proxies for expression."""
    if (not np.isfinite(bpm) or bpm <= 0 or not np.isfinite(origin) or origin < 0
            or ref.raw.shape != cand.raw.shape):
        raise ValueError("Expected aligned mixes, positive tempo and nonnegative origin")
    # Round the position of each sixteenth independently. Rounding its length
    # first accumulates drift and can discard the last complete bar.
    units = 4*beats_per_bar
    half = units//2
    span=15*SR/bpm
    if not np.isfinite(span) or span < 12:
        raise ValueError("Unsupported tempo for transient analysis")
    step=int(span)
    start=round(origin*SR)
    count=int((len(ref.raw)-start+.5)//(span*units))
    if count<2:
        return dict(progression=0.,transitions=0.),{k:dict(summary="Fewer than two complete bars.") for k in ('progression','transitions')}
    stop=start+round(count*units*span)
    if any(p.rms <= 0 or not np.any(p.raw[start:stop]) for p in (ref,cand)):
        return dict(progression=0.,transitions=0.),{k:dict(summary="No audible complete bars in one or both mixes.") for k in ('progression','transitions')}
    def features(profile):
        if step == span:
            x=profile.raw[start:stop].reshape(-1,step,2)
        else:
            starts=start+np.rint(np.arange(count*units)*span).astype(int)
            x=profile.raw[starts[:,None]+np.arange(step)]
        x=x/profile.rms
        w=np.hanning(step)
        band=[]
        for i in range(0,len(x),32):
            t=np.abs(np.fft.rfft(x[i:i+32]*w[None,:,None],axis=1))**2
            band.append(production._bands(t.mean(2),SR,[20,150,500,2000,6000,18000]))
        z=np.vstack(band)
        power=np.mean(x*x,axis=(1,2))
        # Reference-relative layer occupation, brightness and power per half bar.
        h=z.reshape(-1,half,5).mean(1)
        q=h/np.maximum(h.sum(axis=1,keepdims=True),1.e-10)
        bright=q@np.log2([70,270,1000,3400,9500])
        layers=(db(h)>db(np.percentile(h,90,axis=0))-9).sum(axis=1)
        curve=np.c_[db(power.reshape(-1,half).mean(1)).clip(-48),bright,layers]
        transient=db(np.mean(x[:,:step//12*12].reshape(len(x),12,-1)**2,2).max(axis=1)/np.maximum(power,1.e-10))
        boundaries=[]
        for j in range(units,len(x),units):
            contrast=db(z[j:j+2].mean(0))-db(z[j-2:j].mean(0))
            changes=transient[j:j+2].mean()-transient[j-2:j].mean()
            boundaries.append(np.r_[contrast.clip(-36,36),changes])
        return curve,np.array(boundaries)
    a,x=features(ref)
    b,y=features(cand)
    # Compare musical changes across short and long time intervals.
    quality=[]
    for lag in (1,2,8):
        if len(a)>lag:
            err=(a[lag:]-a[:-lag])-(b[lag:]-b[:-lag])
            quality.append(float(np.mean(credit(err,[3.,.75,2.]))))
    diff=np.abs(y-x)
    fit=np.mean(credit(diff,[5.,5.,5.,6.,6.,3.]),axis=1)
    i=int(fit.argmin())
    at=round((start+(i+1)*units*span)/SR,3)
    return (dict(progression=round(10*np.mean(quality).item(),3),
                 transitions=round(8*(.65*float(fit.mean())+.35*float(fit.min())),3)),
            dict(progression=dict(summary=f"{count} bars. "+("Local arc only." if count<8 else "Multiple phrase lengths.")+
                 " Energy, brightness and activity.",bars=count,localOnly=count<8,agreement=[round(q,4) for q in quality]),
                 transitions=dict(summary=f"{len(fit)} bar boundaries. Weakest at {at:.2f} s ({fit[i]:.0%}).",
                    boundaries=len(fit),worstTime=at,agreement=fit.round(4).tolist())))
