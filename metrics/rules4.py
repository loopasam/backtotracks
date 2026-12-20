"""Non-compensating checks for v4. No bonus points for passing a check."""
import numpy as np


def local(ref, cand):
    """Largest 150 ms shortfall in an active passage after global RMS matching."""
    def levels(mix):
        n=2400  # 50 ms at 48 kHz
        x=mix.raw[:len(mix.raw)//n*n].reshape(-1,n*2)
        p=np.mean(x*x,axis=1)/max(mix.rms**2,1.e-14)
        return 10*np.log10(np.maximum(np.convolve(p,[1/3]*3,'valid'),1.e-12))
    a,b=levels(ref),levels(cand)
    eligible=a>=-15.
    if not np.any(eligible):
        return dict(lossDb=None, time=None)
    i=int(np.argmax(np.where(eligible,a-b,-np.inf)))
    return dict(lossDb=round(max(0.,float(a[i]-b[i])),3),time=round(i*.05,3))


def evaluate(r):
    e,prod=r["evidence"],r["productionMeasurements"]
    checks=[]
    def add(key,label,passed,value,rule,summary):
        checks.append(dict(id=key,label=label,passed=bool(passed) if passed is not None else None,
                           value=value,rule=rule,summary=summary))
    delta=r["matchedGain"]["delta"]
    add("gain","Level-matched improvement",delta>0,f"{delta:+.3f} pts","> 0 pts",
        "Compare both mixes at source loudness against the same professional references.")
    peak=prod["meters"]["truePeakDb"]
    add("delivery","Peak and integrity",peak<=-1 and prod["clips"]==prod["jumps"]==0,
        f"{peak:.1f} dBTP · {prod['clips']} rail samples · {prod['jumps']} jumps",
        "≤ −1 dBTP, zero rail samples and jumps","Inspect the original render before loudness matching.")
    losses=[b["monoLossDb"] for b in e["bandWidth"]["bands"] if b["monoLossDb"] is not None]
    add("phase","Mono compatibility",max(losses)<=6 if losses else None,
        f"{max(losses):.2f} dB" if losses else "Unavailable","≤ 6 dB loss",
        "Use the largest loss in any measured frequency band when folded to mono.")
    melody=e["melody"]
    count=melody["reference"]+melody["candidate"]
    f1=2*melody["matched"]/count if count else None
    coverage=e["arrangement"]["durationFactor"]
    add("lead","Lead and duration",f1>=.90 and coverage>=.98 if f1 is not None else None,
        f"{100*f1:.1f}% F1 · {100*coverage:.1f}% duration" if f1 is not None else "Unavailable",
        "≥ 90% F1 and ≥ 98% duration","Check lead pitch and onset matches, omissions and extra notes.")
    for key,label,row,field,when,limit,summary in [
        ("kick","Weakest kick",e["interplay"],"worstDropDb","worstTime",6,
         "Measure the worst loss of low-end impact at a reference kick."),
        ("drop","Local dropout",r["localLoss"],"lossDb","time",12,
         "Compare active 150 ms windows every 50 ms after RMS matching.")]:
        loss=row[field]
        add(key,label,loss<=limit if loss is not None else None,
            f"{loss:.2f} dB at {row[when]:.3f} s" if loss is not None else "Unavailable",
            f"≤ {limit} dB loss",summary)
    keys=("stemBalance","instruments","timbre","bassWeight","bassCharacter","richness",
          "fullness","interplay","attack","depth")
    keys=[k for k in keys if k not in r.get("inactive",())]
    weak=min(keys,key=r["scores"].get)
    score=r["scores"][weak]
    add("soundFloor","Weakest sound measure",score>=5,f"{score:.3f}/10",
        "Each ≥ 5/10",f"Lowest sound design result is {weak}. Stronger parts cannot compensate for a severe deficit.")
    return checks


def passed(r,targets):
    return all(r["totals"][k]>=target for k,target in targets.items()) and all(
        gate["passed"] is True for gate in evaluate(r))
