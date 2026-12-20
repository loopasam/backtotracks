"""Audio-only sketch of a performance at 48 kHz, stereo.

All event times are absolute seconds on the input clock. The grid is an
estimate, never a command to insert notes. Pitched and percussion events are
detected independently, including events before the first downbeat.
"""
import numpy as np

import common
import pitched

SR = 48000
STEP = .005
KEYS = pitched.KEYS
ROLES = ("lead","pad","bass","drums","hats")


def _db(power):
    return 10*np.log10(np.maximum(power,1e-14))


def _clip(x):
    return np.clip(x,0.,1.)


def _scale(x):
    peak = max(np.percentile(x,98), .15*np.max(x), 1.e-10)
    return np.minimum(x / peak,1.6)


def _spectrum(audio):
    """Band energy, positive spectral flux and presence of broadband noise."""
    n = 1920
    w = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(audio, ((n//2,n//2),(0,0))), n, axis=0)[::240]
    edges = np.searchsorted(np.fft.rfftfreq(n,1/SR), [25,145,385,2200,6200,18000])
    power, attack, noise = [], [], []
    prev = np.zeros((3,n//2+1))
    for first in range(0,len(frames),64):
        spec = np.fft.rfft(frames[first:first+64]*w,axis=-1)
        p = (abs(spec)**2).sum(1)/(n*(w@w))
        power.append(np.add.reduceat(p,edges,axis=1)[:,:-1])
        compressed = np.sqrt(p)
        delta = np.maximum(0.,compressed-np.vstack((prev,compressed))[:-3])
        attack.append(np.add.reduceat(delta**2,edges,axis=1)[:,:-1])
        prev = compressed[-3:]
        # Flatness measured in two independent regions. A strong, narrow
        # harmonic attack alone is insufficient evidence of a snare or hat.
        ratios = []
        for r in (slice(16,112),slice(160,680)):
            env = compressed[:,r]
            ratios.append(env.mean(1)**2/(p[:,r].mean(1)+1e-12))
        noise.append(np.column_stack(ratios))
    return np.vstack(power),np.vstack(attack),np.vstack(noise)


def _peaks(v, gap, threshold):
    radius = max(1,round(gap/STEP))
    local = np.lib.stride_tricks.sliding_window_view(np.pad(v,radius),2*radius+1)
    peaks = np.flatnonzero((v == local.max(1)) & (v > threshold))
    if len(peaks): peaks=peaks[np.r_[True,np.diff(peaks)>radius]]
    return peaks


def _rhythm(power, flux, noise):
    low, mid, body, bright, top = power.T
    bass, stick, chord, air, tick = flux.T
    lows = np.sqrt(bass) * np.sqrt(_scale(low))
    broad = np.sqrt(stick+chord)*np.sqrt(noise[:,0])
    hats = np.sqrt(tick+air)*np.sqrt(noise[:,1])
    grid = .75*_scale(lows) + .65*_scale(broad) + .25*_scale(hats)
    # A dry pitched instrument may have no percussion at all.
    grid += .3*_scale(np.sqrt(flux.sum(1)))
    strikes = _peaks(grid,.075,max(.07*grid.max(), np.median(grid)*2.3))
    return strikes,grid


def _pulse(times, weights, duration):
    """Measure pulse coherence using the first four harmonics of onset times."""
    if len(times)<3 or duration<.7:
        return 120.,0.
    frames = np.rint(times/STEP).astype(int)
    pulse = np.bincount(frames,weights)
    n = 1 << (max(16384,len(pulse)*4)-1).bit_length()
    freq = np.fft.rfftfreq(n,STEP)*60
    amp = abs(np.fft.rfft(pulse,n))/max(weights.sum(),1e-12)
    tempos = np.arange(48,211,.05)
    strengths = np.stack([np.interp(tempos*k,freq,amp) for k in (1,2,3,4)])
    vote = np.array([1.,.60,.34,.22])@strengths
    # Weak metrical prior to disambiguate very fast subdivisions.
    score = vote*np.exp(-.18*np.log2(tempos/110.)**2)
    best = int(score.argmax())
    conf = vote[best]/2.16 * min(1,len(times)/9)
    return float(tempos[best]),float(_clip(conf))


def _clock(times, weights, bpm, duration):
    proposed, confidence = _pulse(times,weights,duration)
    period = 60/(proposed if bpm is None else bpm)
    if len(times)==0:
        return period,0.,0.,0.,0.
    phase = np.angle(np.sum(weights*np.exp(2j*np.pi*times/period)))*period/(2*np.pi)
    for _ in range(3):
        index = np.rint((times-phase)/period)
        delta = times-phase-index*period
        keep = np.abs(delta)<min(.085,period*.18)
        if not keep.any(): break
        q = weights[keep]
        ids, y = index[keep],times[keep]
        x = ids - np.average(ids,weights=q)
        if bpm is None and np.ptp(ids)>=4:
            fitted = np.sum(q*x*(y-np.average(y,weights=q)))/np.sum(q*x*x)
            if abs(fitted/period-1)<.04: period=fitted
        phase = np.average(y-ids*period,weights=q)
    # Return the time of the attack rather than the center of the flux peak.
    phase = (phase-.007+period/2)%period-period/2
    if bpm is None and abs(60/period-round(60/period)) < min(.18,2/max(duration,1)):
        period = 60/round(60/period)
    errors = (times-phase-.005+period/2)%period-period/2
    on = abs(errors)<.18*period
    jitter = float(np.median(abs(errors[on]))*1000) if np.any(on) else 0.
    spread = []
    for a in np.arange(0,duration,8*period):
        use = (times>=a)&(times<a+8*period)
        if use.sum()<4: continue
        val,c = _pulse(times[use]-a,weights[use],8*period)
        if c>.15:
            spread.append(min((val*.5,val,val*2),key=lambda x:abs(x-60/period)))
    variation = (float(np.percentile(spread,90)-np.percentile(spread,10))
                 if len(spread)>1 else 0.)
    return period,phase,confidence,jitter,variation


def _kit(power,flux,noise):
    """Require an isolated attack with evidence of a low thump or noisy burst."""
    lo,mid,body,bright,hi = power.T
    attacks, hits = _rhythm(power,flux,noise)
    drum, hat = [], []
    for j in attacks:
        past = slice(max(0,j-17),max(1,j-5))
        now = slice(j,min(j+9,len(power)))
        late = slice(min(j+12,len(power)-1),min(j+24,len(power)))
        a,b,c,d,f = power[now].mean(0)
        before = power[past].mean(0) if j>4 else np.zeros(5)
        after = power[late].mean(0)
        air = f+d
        width, hiss = noise[now].mean(0)
        # Reject stable bass onsets unless the attack has an additional click.
        low_hit = (a>.055 and a>1.65*before[0] and a>2.7*after[0] and a>1.3*b)
        sharp = (d>.00008 and d>2.0*before[3] and d>1.5*after[3])
        snare = sharp and b+c+d>.025 and (
            (b>1.6*after[1] and b>.045 and d>.22*f) or
            (width>.25 and c>d*.12 and d>.45*f))
        if low_hit:
            drum.append((max(0.,j*STEP-.010),36,np.sqrt(a)))
        elif snare:
            drum.append((max(0.,j*STEP-.005),38,np.sqrt(b+c+d)))
        if (not snare and air>.000007 and air>2.*sum(before[3:]) and air>1.45*sum(after[3:])
              and (hiss>.15 or f>.0002) and f>.5*d):
            hat.append((max(0.,j*STEP-.004),44 if f>d*2.5 else 42,np.sqrt(air)))
    return drum,hat


def _meter(power, grid, phase, period, drums, bass, requested):
    offset = phase if phase>=-.024 else phase+period
    offset = max(0.,offset)
    pulses = np.arange(offset,len(power)*STEP,period)
    if len(pulses)<2:
        return requested or 4,offset,0.
    accent = np.zeros(len(pulses))
    for j,pulse in enumerate(pulses):
        center = round(pulse/STEP)
        win = slice(max(0,center-9),center+17)
        accent[j]=.18*grid[win].max()+.13*np.sqrt(power[win,0].max())
    for start, strength in [(v[0],1.45 if v[1]==36 else .15) for v in drums]+[(v[0],.65) for v in bass]:
        k = round((start-offset)/period)
        if 0<=k<len(accent) and abs(start-pulses[k]) < period*.24:
            accent[k]+=strength
    def grade(m):
        means = np.array([np.mean(accent[j::m]) if j<len(accent) else 0 for j in range(m)])
        # Break ties on the earliest well-supported strong beat.
        return float(np.std(means)/max(np.mean(accent),.01)),means
    triple,t3 = grade(3)
    four,t4 = grade(4)
    meter = requested or (3 if len(pulses)>=8 and triple>four+.15 and triple>.22 else 4)
    contrast,mean = grade(meter)
    strong = np.flatnonzero(mean>=mean.max()*.9)
    first = max(float(np.max(accent))*.25,.01)
    entry = np.flatnonzero(accent>=first)
    origin = int(entry[0]) if len(entry) else 0
    j = min(strong,key=lambda k:(k-origin)%meter)
    index = int(j)
    while index+meter<=origin: index+=meter
    if index>=len(pulses): index=0
    return meter,float(pulses[index]),float(_clip(contrast))


def _pitches(x):
    raw, cents = pitched._ridges(x)
    clean = raw.copy()
    for interval, ratio in ((12,.39),(19,.24),(24,.17),(28,.12),(31,.10)):
        above=clean[:,interval:]
        above[:] = np.where(above<ratio*raw[:,:-interval],0.,above)
    lead = pitched._melody(clean,cents)
    bass = pitched._bass(*pitched._ridges(x,low=True))
    return clean,lead,bass


def _harmony(level,lead,bass,edges):
    """Infer sustained chord voices independently of the melody and beat labels."""
    bed=level.copy()
    for start,end,midi,amp in lead:
        j=round(midi)-pitched.LO
        bed[max(0,round(start*100)-2):round(end*100)+3,j]*=.12
    weight=np.interp(KEYS,[44,49,64,72,79],[0.,1.,1.,.58,0.])
    chords=[]
    for a,b in zip(edges,edges[1:]):
        block=bed[max(0,round(a*100)):round(b*100)]
        if len(block)<10: continue
        stable=np.mean((block>.075)*np.sqrt(block),axis=0)*weight
        energy=np.zeros(12)
        np.maximum.at(energy,KEYS%12,stable)
        low=[(max(0.,min(end,b)-max(start,a)),round(midi)%12)
             for start,end,midi,_ in bass if end>a and start<b]
        root=max(low)[1] if low and max(low)[0]>.2*(b-a) else None
        if np.count_nonzero(energy>.085)<2:
            continue
        chroma=energy.copy()
        if root is not None: chroma[root]=max(chroma[root],.38)
        # Prefer a complete triad over a partial one. A seventh must be audible.
        options=[]
        for pc in range(12):
            for kind,intervals in enumerate(pitched._TYPES):
                notes=[(pc+d)%12 for d in intervals]
                tones=chroma[notes]
                if np.count_nonzero(tones>.085)<3 or (len(notes)>3 and min(tones)<.14):
                    continue
                strength=float(tones.sum()/len(tones)**.77)
                if root==pc: strength+=.12
                if kind<2: strength+=.045
                options.append((strength,pc,kind,notes))
        if not options:continue
        _,pc,kind,notes=max(options)
        voices=[]
        for tone in notes:
            cand=np.flatnonzero((KEYS%12==tone)&(KEYS>=48)&(KEYS<=73))
            j=cand[np.argmax(stable[cand])]
            if stable[j]<.045 and tone!=root: continue
            if stable[j]<.045: j=cand[0]
            voices.append((int(KEYS[j]),float(max(.10,stable[j]))))
        if len(voices)<2:continue
        if chords and chords[-1][2:4]==[pc,kind] and abs(chords[-1][1]-a)<.02:
            chords[-1][1]=b
        else:chords.append([a,b,pc,kind,sorted(voices)])
    return chords


def _rows(values,duration,period,origin,role):
    """Convert envelope estimates to bounded MIDI events without filling rests."""
    if not len(values):return []
    peak=max(np.percentile([v[-1] for v in values],93),1.e-6)
    notes=[]
    for start,stop,key,value in values:
        near=origin+round((start-origin)*4/period)*period/4
        if abs(near-start)<min(.032,period*.09):start=.18*start+.82*near
        start=max(0.,float(start))
        end=min(float(stop),duration)
        if end-start<.025:continue
        lo,hi={"lead":(.42,.95),"pad":(.30,.68),"bass":(.62,.95),
               "drums":(.52,.95),"hats":(.20,.9)}[role]
        vel=lo+(hi-lo)*min(1.,value/peak)**.68
        notes.append(dict(start=round(start,6),duration=round(end-start,6),
                          key=int(round(key)),velocity=round(float(vel),5)))
    return sorted(notes,key=lambda n:(n["start"],n["key"]))


def _structure(power,notes,origin,period,meter,duration):
    bar=period*meter
    starts=np.arange(origin,duration,bar).tolist()
    if not starts or starts[0]>.035: starts.insert(0,0.)
    else: starts[0]=0.
    edges=starts+[duration]
    energy=[]
    for a,b in zip(edges,edges[1:]):
        v=power[int(a/STEP):max(int(a/STEP)+1,int(b/STEP))].mean(0)
        active=sum(any(a<=n['start']<b for n in seq) for seq in notes.values())
        energy.append(dict(start=round(a,6),end=round(b,6),levelDb=round(float(_db(v.sum())),2),
                           brightness=round(float(v[3:].sum()/max(v.sum(),1e-12)),5),roles=active))
    first=1 if origin>.035 and len(starts)>1 else 0
    cuts=[0,first] if first else [0]
    for i in range(first+1,len(starts)):
        left,right=energy[i-1],energy[i]
        if right['end']-right['start']<bar*.55:continue
        if i-cuts[-1]>=2 and (abs(right['levelDb']-left['levelDb'])>4.5
            or abs(right['roles']-left['roles'])>=2 or i-cuts[-1]>=8):
            cuts.append(i)
    sections=[]
    for i,j in zip(cuts,cuts[1:]+[len(starts)]):
        label="Pickup" if i<first else f"Phrase {len(sections)+1-first}"
        sections.append(dict(start=round(starts[i],6),end=round(edges[j],6),label=label))
    return sections,energy


def analyze(source,bpm=None,beats_per_bar=None):
    """Return JSON-safe performance data. Tempo hints are quarter notes/minute."""
    x=np.asarray(source,dtype=float)
    if x.ndim!=2 or x.shape[1]!=2 or len(x)<SR//4 or not np.isfinite(x).all():
        raise ValueError("Expected at least 250 ms of finite stereo audio at 48 kHz")
    if bpm is not None and (isinstance(bpm,bool) or not isinstance(bpm,(int,float)) or
                            not np.isfinite(bpm) or not 30<=bpm<=300):
        raise ValueError("Expected a tempo in 30–300 BPM")
    if beats_per_bar is not None and (type(beats_per_bar) is not int or not 2<=beats_per_bar<=12):
        raise ValueError("Expected 2–12 beats per bar")
    rms=np.sqrt(np.mean(x*x))
    if not np.isfinite(rms) or rms<1.e-8 or np.std(x,axis=0).max()<1.e-8:
        raise ValueError("No audible changing signal to transcribe")
    x=x/rms
    duration=len(x)/SR
    energy,flux,noise=_spectrum(x)
    ix,grid=_rhythm(energy,flux,noise)
    drum,hat=_kit(energy,flux,noise)
    # Prefer detected kit pulses over pitched subdivisions. Retain the
    # pitched attacks when a section or the complete piece lacks a drum kit.
    weights=grid[ix].copy()
    if len(drum)>=4:
        for pos,key,_ in drum:
            i=int(np.argmin(abs(ix*STEP-pos)))
            weights[i]+=2.5
    times=ix*STEP
    if len(drum)>=6 and drum[-1][0]-drum[0][0]>.45*duration:
        pulses=np.array([s+.007 for s,_,_ in drum])
        emphasis=np.ones(len(pulses))
        _,strength=_pulse(pulses,emphasis,duration)
        if strength>.56:
            times,weights=pulses,emphasis
    period,phase,confidence,jitter,spread=_clock(times,weights,bpm,duration)
    level,lead,bass=_pitches(x)
    meter,origin,mc=_meter(energy,grid,phase,period,drum,bass,beats_per_bar)
    edges=np.arange(origin,duration,period)
    edges=np.unique(np.r_[0.,edges,duration])
    chords=_harmony(level,lead,bass,edges)
    pad=[(a,b-.025,k,v) for a,b,_,_,voices in chords for k,v in voices]
    drums=[(s,s+period*.36,k,v) for s,k,v in drum]
    hats=[(s,s+period*.15,k,v) for s,k,v in hat]
    notes={k:_rows(v,duration,period,origin,k) for k,v in
           zip(ROLES,(lead,pad,bass,drums,hats))}
    sections,contour=_structure(energy,notes,origin,period,meter,duration)
    warnings=[]
    if confidence<.18 and bpm is None:warnings.append("Weak pulse. Tempo and bar placement are uncertain.")
    if spread>5:warnings.append("Tempo may vary. The output uses one fitted grid.")
    if not len(lead):warnings.append("No confident upper melody was recovered.")
    if not len(chords):warnings.append("Sustained chords could not be distinguished.")
    return dict(bpm=round(float(60/period),5),origin=round(origin,6),beats_per_bar=meter,
                sections=sections,notes=notes,diagnostics=dict(
                    duration=round(duration,6),confidence=round(confidence,4),meterConfidence=round(mc,4),
                    tempoVariationBpm=round(spread,3),medianPulseErrorMs=round(jitter,2),
                    tempoSupplied=bpm is not None,meterSupplied=beats_per_bar is not None,
                    warnings=warnings,feel=contour,roleCounts={k:len(v) for k,v in notes.items()},
                    limitations=["Optimized for sparse instrumental music with a stable pulse.",
                                 "Singing, dense polyphony, effects and expressive timing may be misidentified."]))
