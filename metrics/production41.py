"""Three additional production requirements for stereo renders.

All low-frequency and tonal quantities are power ratios. Width, gain and
transients keep the v4 scoring functions. No reference audio is synthesized.
"""
import numpy as np
import rules4, production

EDGES=(20,120,250,500,1200,2000,6000,16000)
LABELS=("20–120 Hz","120–250 Hz","250–500 Hz","500–1200 Hz","1.2–2 kHz","2–6 kHz","6–16 kHz")
TOLERANCES=(3.,2.5,4.,4.,4.,5.,6.)
RATIO_ALLOWANCE=1.5
PITCH_ALLOWANCE=3.
MIN_RICHNESS=7.5
MAX_NOISE=3.

def db(x):
    return 10*np.log10(np.maximum(x,1e-14))

def profile(x,sr,span):
    """Use the median of phrase-length windows spanning each recording."""
    if sr<32000 or sr>96000 or x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():
        raise ValueError("Expected finite 32 to 96 kHz stereo")
    n=2*round(.060*sr)
    hop=round(.015*sr)
    if len(x)<n+4*hop or np.mean(x*x)<1e-14:raise ValueError("No measurable audio")
    window=np.hanning(n)
    seq=np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::hop]
    freq=np.fft.rfftfreq(n,1/sr)
    high=(freq>=1150)&(freq<6050)
    energy=[]
    tones=[]
    for j in range(0,len(seq),40):
        spec=np.mean(np.abs(np.fft.rfft(seq[j:j+40]*window,axis=-1))**2,axis=1)
        energy.append(production._bands(spec,sr,EDGES))
        tones.append(spec[:,high])
    b=np.vstack(energy)
    t=np.vstack(tones)
    # Narrow maxima surviving five frames with >=3 dB prominence on both
    # sides. Sum central bins of persistent peaks, using no instrument labels.
    m=np.lib.stride_tricks.sliding_window_view(t,5,axis=0).min(axis=2)
    z=m[:,2:-2]
    peaks=(z>m[:,1:-3])&(z>=m[:,3:-1])&(z>2*np.maximum(m[:,:-4],m[:,4:]))
    power=(z*peaks).sum(axis=1)
    # Use overlapping phrases on the same musical grid as the candidate.
    length=min(len(seq),1+(round(max(.5,span)*sr)-n)//hop)
    count=max(1,1+int(np.ceil((len(seq)-length)*hop/(.9*max(.5,span)*sr)-.001)))
    metrics=[]
    for first in np.rint(np.linspace(0,len(seq)-length,count)).astype(int):
        p=b[first:first+length].mean(0)
        if p.sum()<b.sum(1).mean()*1e-4:continue
        stable=power[first:first+length-4].mean()
        metrics.append(np.r_[db(p/max(p.sum(),1e-15)),db(stable/max(p.sum(),1e-15))])
    if not metrics:raise ValueError("No active measurement windows")
    rows=np.array(metrics)
    center=np.median(rows,axis=0)
    ratio=np.median(rows[:,0]-rows[:,1])
    return dict(bandsDb=center[:7].round(4).tolist(),lowRatioDb=round(float(ratio),4),
                persistentDb=round(float(center[7]),4),windows=len(rows))

def checks(report):
    data=report["productionChecks"]
    pros=data["references"]
    if len(pros) not in (2,3):raise ValueError("Expected two or three references")
    def vector(d):
        row=np.array([*d["bandsDb"],d["lowRatioDb"],d["persistentDb"]],float)
        if row.shape!=(9,) or not np.isfinite(row).all():raise ValueError("Bad band data")
        return row
    a=vector(data["render"])
    lo,hi=np.asarray([vector(q) for q in pros]).min(0),np.asarray([vector(q) for q in pros]).max(0)
    deviation=a-np.clip(a,lo,hi)
    margins=np.abs(deviation[:7])-TOLERANCES
    j=int(np.argmax(margins[2:]))+2
    rich=report["scores"]["richness"]
    noise=report["evidence"]["richness"]["excessFloorDb"]
    if not np.isfinite([rich,noise]).all() or not 0<=rich<=10 or noise<0:
        raise ValueError("Invalid richness data")
    return [
        dict(id="toneRange",label="Tonal balance",passed=bool(margins[j]<=1e-8),
             value=f"{LABELS[j]} · {deviation[j]:+.2f} dB",
             rule="Outside pro range ≤ 4 dB in low mids and mids, ≤ 5 dB in presence, ≤ 6 dB in treble",
             summary="Largest departure relative to allowance across five bands from 250 Hz to 16 kHz. The professional range uses each track’s median band share."),
        dict(id="lowBalance",label="Bass distribution",
             passed=bool(abs(deviation[7])<=RATIO_ALLOWANCE+1e-8 and max(margins[0:2])<=1e-8),
             value=f"{a[7]:+.2f} dB low / upper bass",
             rule=f"{lo[7]-RATIO_ALLOWANCE:.2f} to {hi[7]+RATIO_ALLOWANCE:.2f} dB, plus individual band limits",
             summary="20–120 Hz and 120–250 Hz levels must stay within 3 and 2.5 dB of their ranges. The ratio must be within 1.5 dB of the professional range."),
        dict(id="sustain",label="Harmonic richness",
             passed=bool(a[8]>=lo[8]-PITCH_ALLOWANCE-1e-8 and rich>=MIN_RICHNESS and noise<=MAX_NOISE),
             value=f"{a[8]:.2f} dB · {rich:.2f}/10",
             rule=f"Persistent peaks ≥ {lo[8]-PITCH_ALLOWANCE:.2f} dB, richness ≥ 7.5, excess noise ≤ 3 dB",
             summary=f"Persistent 1.2–6 kHz peaks relative to mix energy. Also check pitch agreement with the source and its relative noise floor. Excess noise {noise:.2f} dB.")
    ]

def evaluate(r):
    return rules4.evaluate(r)+checks(r)

def passed(r,targets):
    return all(r["totals"][k]>=target for k,target in targets.items()) and all(
        gate["passed"] is True for gate in evaluate(r))
