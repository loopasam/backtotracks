"""Reference-aligned music and performance analysis at 48 kHz."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np
import pitched

SR=48000
HOP=240                     # 5 ms


@dataclass(frozen=True)
class Grid:
    bpm: float
    origin: float
    beats_per_bar: int

    @property
    def beat(self):
        return 60. / self.bpm

    @property
    def bar(self):
        return self.beat*self.beats_per_bar


NAMES=('low','body','high')
LIMITS=dict(melody=30,drums=20,bass=15,harmony=15,arrangement=15,tempo=5,
            energy=25,accents=20,articulation=15,groove=15,tension=15,density=10)
EPS=1e-12

def db(power):
    return 10*np.log10(np.maximum(power,EPS))

def regions(n, step, start):
    """Include pickup and tail. No rescaling to fit a candidate's duration."""
    cuts=np.rint(np.arange(start,n/SR,step)*SR).astype(int)
    cuts=np.unique(np.r_[0,cuts[(cuts>0)&(cuts<n)],n])
    return cuts

def reduce_means(power,cuts):
    totals=np.add.reduceat(power,cuts[:-1],axis=0)
    return totals/np.diff(cuts).reshape((-1,)+(1,)*(totals.ndim-1))

def fit(x,n,shift):
    """A positive shift removes a late start, never circularly wraps samples."""
    first=max(0,shift)
    dst=max(0,-shift)
    count=max(0,min(n-dst,len(x)-first))
    if dst==0 and count==n:
        return x[first:first+n]
    out=np.zeros((n,2))
    out[dst:dst+count]=x[first:first+count]
    return out

def alignment(a,b):
    """Only compensate a small constant onset lag supported by the whole file."""
    aa,bb=a.rise,b.rise
    if min(len(aa),len(bb))<36:return 0,0.
    norm=float(np.linalg.norm(aa)*np.linalg.norm(bb))
    if norm<EPS:return 0,0.
    def corr(k):
        start=max(0,-k)
        stop=min(len(aa),len(bb)-k)
        return float(np.sum(aa[start:stop]*bb[start+k:stop+k]))/norm
    offsets=[0]+[s*n for n in range(1,17) for s in (-1,1)]
    values=[corr(k) for k in offsets]
    best=int(np.argmax(values))
    if values[best]<.17 or values[best]<values[0]+.025:best=0
    return offsets[best]*HOP,values[best]

def _events(flux):
    smoothed=np.convolve(flux,[.12,.22,.32,.22,.12],'same')
    high=np.percentile(smoothed,98)
    # A fixed floor in RMS-normalized units prevents tiny leakage looking like hits.
    cutoff=max(.21*high,np.median(smoothed)*1.75,1.e-4)
    neighborhood=np.lib.stride_tricks.sliding_window_view(np.pad(smoothed,11),23)
    peaks=np.flatnonzero((smoothed>=cutoff)&(smoothed==neighborhood.max(axis=1)))
    if len(peaks)>1:peaks=peaks[np.r_[True,np.diff(peaks)>10]]
    return peaks

def spectro(x,grid):
    """Power from both channels. No summing to mono or polarity-sensitive FFT."""
    size=1920
    window=np.hanning(size)
    view=np.lib.stride_tricks.sliding_window_view(np.pad(x,((size//2,size//2),(0,0))),size,axis=0)[::HOP]
    frames=len(view)
    borders=[25,150,400,1600,5000,10000,18000]
    f=np.fft.rfftfreq(size,1/SR)
    band_ix=np.searchsorted(f,borders)
    # Finer band boundaries avoid assigning every lead attack to the snare band.
    flux=np.zeros((frames,4))
    powers=np.zeros((frames,6))
    semitones=np.zeros((frames,12))
    hz=(f>=125)&(f<=2000)
    chroma=np.eye(12)[np.rint(69+12*np.log2(f[hz]/440)).astype(int)%12]
    prev=None
    for start in range(0,frames,64):
        part=view[start:start+64]*window
        p=(np.abs(np.fft.rfft(part,axis=-1))**2).sum(axis=1)/(size*np.sum(window**2))
        end=start+len(part)
        powers[start:end]=np.add.reduceat(p,band_ix,axis=1)[:,:-1]
        comp=p**.35
        # Half-rectified spectral flux across 15 ms with continuity across batches.
        block=np.concatenate([prev if prev is not None else np.zeros_like(comp[:3]),comp])
        rises=np.maximum(block[3:]-block[:-3],0)
        prev=block[-3:]
        flux[start:end,0]=rises[:,1:6].sum(axis=1)
        flux[start:end,1]=rises[:,6:16].sum(axis=1)+.35*rises[:,64:160].sum(axis=1)
        flux[start:end,2]=rises[:,200:720].sum(axis=1)
        flux[start:end,3]=rises[:,1:400].sum(axis=1)
        semitones[start:end]=np.sqrt(p[:,hz])@chroma
    hits=[]
    totalPower=powers.sum(axis=1)
    for i in range(3):
        t=_events(flux[:,i])
        power=powers[:,i] if i<2 else powers[:,4:].sum(axis=1)
        loud=np.array([db(power[k:k+9].mean()) for k in t])
        total=np.array([db(totalPower[k:k+9].mean()) for k in t])
        # Flux alone fires on spectral leakage. Require actual band energy as
        # well as an onset. Compare its share of local power in both mixes.
        keep=loud>=(-18,-18,-38)[i]
        t,loud,share=t[keep],loud[keep],(loud-total)[keep]
        phrase=np.maximum(0,np.floor((t*HOP/SR-grid.origin)/(grid.bar*4)).astype(int))
        for j in np.unique(phrase):
            loud[phrase==j]-=np.median(loud[phrase==j])
        hits.append((t,loud,share))
    return powers,semitones,hits,_events(flux[:,3])

def f1(n,m,hits):
    return 2*hits/max(n+m,1)

def match(a,b,tol):
    """Time-ordered one-to-one maximum-cardinality matching on a line."""
    i=j=0
    result=[]
    while i<len(a) and j<len(b):
        d=b[j]-a[i]
        if d>tol:i+=1
        elif d< -tol:j+=1
        else:
            result.append((i,j))
            i+=1
            j+=1
    return result

def activity(p):
    loud=db(p)
    peak=np.percentile(loud,90,axis=0)
    # Relative thresholds prevent uniformly brighter timbre adding layers everywhere.
    return (loud>np.maximum(peak-6,-52)).astype(int)

def phrase_events(p,beats,cuts):
    # Quarter-beat states per band. Majority filtering rejects isolated flicker.
    # Compare one beat of local context at each quarter-beat step. This avoids
    # treating the envelope of every single pitched note as a section change.
    avg=np.pad(p,((2,1),(0,0)),mode='edge')
    mask=activity(np.lib.stride_tricks.sliding_window_view(avg,4,axis=0).mean(axis=-1))
    extended=np.pad(mask,((1,1),(0,0)),mode='edge')
    mask=(extended[:-2]+extended[1:-1]+extended[2:]>=2).astype(int)
    delta=np.diff(mask,axis=0,prepend=np.zeros((1,6)),append=np.zeros((1,6)))
    entries=[np.flatnonzero(x>0) for x in delta.T]
    exits=[np.flatnonzero(x<0) for x in delta.T]
    # Deviations from the surrounding local attack pattern, including stops.
    count=np.histogram(beats*HOP,bins=cuts*HOP)[0]
    layer_count=mask.sum(axis=1)
    local=np.lib.stride_tricks.sliding_window_view(np.pad(layer_count,8,mode='edge'),17)
    changes=np.abs(layer_count-np.median(local,axis=1))>=2
    # A slow pickup may have fewer than four sixteenths.
    busy=np.convolve(np.pad(count,(2,1)),[1,1,1,1],'valid')>=4
    quiet=db(p.sum(axis=1))<-19
    marks=changes|busy|quiet
    boundaries=np.flatnonzero(np.diff(marks.astype(int),prepend=0)!=0)
    return entries,exits,[boundaries]

def contours(p,chroma):
    centers=np.array([70,245,800,2800,7250,13500])
    level=db(p.sum(axis=1))
    brightness=(p@np.log2(centers))/np.maximum(EPS,p.sum(axis=1))
    cu=chroma/np.maximum(EPS,np.linalg.norm(chroma,axis=1,keepdims=True))
    motion=1-np.sum(cu[1:]*cu[:-1],axis=1)
    return np.column_stack([np.diff(np.maximum(level,-30)),np.diff(brightness),motion])

@dataclass
class Profile:
    raw:np.ndarray
    power:np.ndarray
    rms:float
    rise:np.ndarray
    grid:Grid

    @cached_property
    def features(self):
        y=self.raw/self.rms
        g=self.grid
        bars=regions(len(y),g.bar,g.origin)
        levels=db(reduce_means(self.power,bars)/self.rms**2)
        power,chroma,hits,broadband=spectro(y,g)
        beats=np.unique(np.r_[regions(len(y),g.beat,g.origin%g.beat)[:-1]//HOP,len(power)])
        fine=np.unique(np.r_[np.rint(np.arange(0,len(power)-1,g.beat*SR/(4*HOP))).astype(int),len(power)])
        p=reduce_means(power,beats)
        pulses=regions(len(y),g.beat/4,g.origin % (g.beat/4))
        pulse=db(reduce_means(self.power,pulses)/self.rms**2)
        return dict(length=len(y),grid=g,notes=pitched.extract(y,bpm=g.bpm,origin=g.origin),hits=hits,all=broadband,pulse=pulse,
                    levels=levels,barEdges=bars,active=activity(p).sum(axis=1),
                    form=phrase_events(reduce_means(power,fine),broadband,fine),
                    arcs=contours(p,reduce_means(chroma,beats)))

def extract(x, grid):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or x.shape[1]!=2 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite N by 2 stereo audio at 48 kHz')
    power=(x[:,0]**2+x[:,1]**2)*.5
    rms=float(np.sqrt(power.mean()))
    blocks=power[:len(power)//HOP*HOP].reshape(-1,HOP)
    env=np.sqrt(blocks.mean(axis=1))
    return Profile(x,power,rms,np.maximum(np.diff(env,prepend=0),0),grid)

def _rhythm(a,b):
    g=a["grid"]
    evidence={}
    drum=groove=drum_acc=0.
    details=[]
    for label,budget,(rt,ra,rs),(ct,ca,cs) in zip(NAMES,(8,8,4),a['hits'],b['hits']):
        pairs=match(rt,ct,10)
        # Full event credit within a 6 dB change in band prominence, then a
        # straight taper to zero at 15 dB. Do not reward an unrelated pulse.
        credit=sum(max(0.,min(1.,(15.-abs(rs[i]-cs[j]))/9.)) for i,j in pairs)
        hit=f1(len(rt),len(ct),credit)
        drum+=budget*hit
        errors=np.array([abs(int(ct[j])-int(rt[i]))*5 for i,j in pairs])
        tight=f1(len(rt),len(ct),int(np.count_nonzero(errors<=15)))
        groove+=budget*tight/20
        accents=sum(abs(ra[i]-ca[j])<=2 for i,j in pairs)
        drum_acc+=budget*f1(len(rt),len(ct),int(accents))/20
        details.append(dict(band=label,reference=len(rt),candidate=len(ct),matched=len(pairs),weightedMatches=round(float(credit),2),
                            medianOffsetMs=round(float(np.median(errors)),1) if len(errors) else None,
                            within15ms=int(np.count_nonzero(errors<=15)),accentMatches=int(accents)))
    active=sum(w for w,u in zip((8,8,4),details) if u['reference'] or u['candidate'])
    if active:
        drum,groove,drum_acc=[x*20/active for x in (drum,groove,drum_acc)]
    evidence['drums']=dict(method='Attack bands, one-to-one within 50 ms',bands=details)
    evidence['groove']=dict(within15ms=[d['within15ms'] for d in details],weightedF1=round(groove,4))
    left,right=a['notes']['melody'],b['notes']['melody']
    lead_pairs=pitched.pairs(left,right)
    def rel(notes):
        phrase=np.maximum(0,np.floor((notes[:,0]-g.origin)/(g.bar*4)).astype(int))
        strength=db(notes[:,3]**2)
        for j in np.unique(phrase):
            strength[phrase==j]-=np.median(strength[phrase==j])
        return strength
    ra,ca=rel(left),rel(right)
    leads=sum(abs(ra[i]-ca[j])<=2 for i,j in lead_pairs)
    lead_acc=f1(len(left),len(right),int(leads))
    if not len(left) and not len(right):
        lead_acc=drum_acc
    if not active:
        drum_acc=lead_acc
    evidence['accents']=dict(leadF1=round(lead_acc,4),drumF1=round(drum_acc,4),toleranceDb=2)
    grid=np.arange(g.origin,a['length']/SR,g.bar)
    def downbeats(x):
        raw=x['all']*.005
        return [(float(raw[k]) if abs(raw[k]-pos)<=.075 else None)
                for pos in grid for k in ([np.argmin(abs(raw-pos))] if len(raw) else [])]
    at,bt=downbeats(a),downbeats(b)
    deviations=[round(1000*(c-r),1) if c is not None and r is not None else None for r,c in zip(at,bt)]
    agree=sum(v is not None and abs(v)<=30 for v in deviations)
    verified=sum(v is not None for v in at)
    tempo=agree/max(verified,1)
    evidence['tempo']=dict(downbeats=len(grid),referenceAttacks=verified,within30ms=agree,offsetMs=deviations)
    return dict(drums=drum,groove=15*groove,accents=10*(lead_acc+drum_acc),tempo=5*tempo),evidence

def _structure(a,b):
    form=[]
    for name,aa,bb in zip(('entrances','exits','fillsBreaks'),a['form'],b['form']):
        count=sum(len(match(ta,tb,1)) for ta,tb in zip(aa,bb))
        n,m=sum(map(len,aa)),sum(map(len,bb))
        form.append(dict(type=name,reference=n,candidate=m,matched=count,F1=round(f1(n,m,count),5)))
    usable=[v['F1'] for v in form if v['reference']+v['candidate']]
    arrangement=15*sum(usable)/max(len(usable),1)
    # RMS relative to each track's global RMS. Grounding includes quiet intro and tail.
    diff=b['levels']-a['levels']
    bar_match=float(np.mean(np.abs(diff)<=1.5))
    pulse_match=float(np.mean(abs(b['pulse']-a['pulse'])<=1.5))
    density=float(np.mean(a['active']==b['active']))
    diff_arcs=np.abs(a['arcs']-b['arcs'])
    proximity=np.clip(1-diff_arcs/[5,1.25,.25],0,1).mean(axis=0) if len(diff_arcs) else np.zeros(3)
    pts=dict(energy=15*bar_match+10*pulse_match,density=density*10,tension=float(5*proximity.sum()),arrangement=arrangement)
    evidence=dict(arrangement=form,
                  density=dict(equalBeats=int((a['active']==b['active']).sum()),beats=len(a['active']),
                               meanBandCountError=round(float(np.mean(abs(a['active']-b['active']))),3)),
                  tension=dict(zip(('intensity','brightness','chromaMotion'),np.round(proximity*5,3).tolist())),
                  energy=dict(within1_5dB=int((np.abs(diff)<=1.5).sum()),bars=len(diff),windowMatch=round(pulse_match,4),
                              startSeconds=np.round(a['barEdges'][:-1]/SR,3).tolist(),errorDb=np.round(diff,2).tolist()))
    return pts,evidence

def compare(ref,candidate):
    """The original twelve measurements, on their original scales."""
    points,evidence,_,_=compare_aligned(ref,candidate)
    return points,evidence

def compare_aligned(ref,candidate):
    """Share a single global alignment and duration penalty with lead analysis."""
    if ref.grid != candidate.grid: raise ValueError('Profiles use different grids')
    if ref.rms<1e-7 or len(ref.raw)<SR:raise ValueError('Reference too short or silent')
    ratio=min(len(ref.raw),len(candidate.raw))/max(len(ref.raw),len(candidate.raw))
    if candidate.rms<1.e-7 or len(candidate.raw)<SR//4:
        return {k:0. for k in LIMITS},{k:'Silent or shorter than 250 ms' for k in LIMITS},None,0.
    shift,corr=alignment(ref,candidate)
    a=ref.features
    aligned=extract(fit(candidate.raw,len(ref.raw),shift),ref.grid) if shift or ratio!=1 else candidate
    if aligned.rms<1e-7:
        return {k:0. for k in LIMITS},{k:'No audible overlap' for k in LIMITS},None,0.
    b=aligned.features
    pp,pe=pitched.compare(a['notes'],b['notes'])
    rp,re=_rhythm(a,b)
    fp,fe=_structure(a,b)
    raw={**pp,**rp,**fp}
    if raw.keys()!=LIMITS.keys() or not all(np.isfinite(x) for x in raw.values()):
        raise ValueError('Invalid component score')
    # Prevent a short excerpt or extra music scoring like a complete arrangement.
    coverage=1. if abs(len(candidate.raw)-len(ref.raw))<=SR*.08 else ratio
    points={k:round(float(np.clip(raw[k]*coverage,0,cap)),3) for k,cap in LIMITS.items()}
    evidence={**pe,**re,**fe}
    evidence['arrangement']={'events':fe['arrangement'],'durationFactor':round(coverage,5)}
    evidence['tempo'].update(globalDelayMs=round(1000*shift/SR,1),onsetCorrelation=round(corr,4))
    return points,evidence,aligned,coverage
