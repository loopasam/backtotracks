"""Optional pitch repairs on a native stereo performance, at 48 kHz.

The guide contributes only quantized relative note strengths. Neither its
audio, phases, fine tuning nor spectral bins enter the synth or the filter.
The only time references are the transcribed notes. No section is privileged.
"""
import numpy as np

if __package__:
    from . import common
else:
    import common
import pitched

SR = common.SR
HOP = round(pitched.HOP*SR)
KEYS = pitched.KEYS


def _events(plan, n):
    events = []
    for role in ("lead", "pad"):
        seen = set()
        for event in plan["notes"].get(role, []):
            start, duration, key = event["start"], event["duration"], event["key"]
            vel = float(event.get("velocity", .75))
            if not (np.isfinite([start, duration, key, vel]).all() and start >= 0 and
                    duration > 0 and 0 <= vel <= 1 and 0 <= key <= 127 and key == int(key)):
                raise ValueError("Expected a valid MIDI note in seconds")
            a, b = round(start*SR), min(n, round((start+duration)*SR))
            if not (pitched.LO <= key <= pitched.HI and b-a >= 5*HOP and vel):
                continue
            ident = (a,b,int(key))
            if ident not in seen:
                events.append((role, a,b,int(key),vel))
                seen.add(ident)
    return events


def _pitch_map(audio):
    # Peak strengths relative to whole-recording RMS, at semitone resolution.
    levels, _ = pitched._ridges(audio)
    return levels


def _strength(levels):
    # Median activity eliminates brief drum overtones. Resolution is 1.5 dB.
    v = np.median(levels, axis=0)
    return np.where(v < .055, 0., common.gain(np.rint(common.db(v)/1.5)*1.5))


def _repair(role, a, b, key, velocity, guide, rendered, occupied):
    """Compute one soft voice and a slow strength contour from the event."""
    lead = role == "lead"
    length = b-a
    frames = max(1, round(length/(SR*(.15 if lead else .24))))
    edges = np.linspace(a,b,frames+1).round().astype(int)
    col = key-pitched.LO
    oct_col = col+12
    controls = []
    for lo, hi in zip(edges, edges[1:]):
        region = slice(lo//HOP, max(lo//HOP+1, hi//HOP))
        goal = _strength(guide[region])
        current = _strength(rendered[region])
        # A lead takes priority when both roles request the same missing note.
        blocked = not lead and np.mean(occupied[region,col]) > .25
        note = goal[col]
        missing = max(0., note-2*current[col])
        amp = 0.
        if note >= (.15 if lead else .09) and not blocked:
            amp = min(.68 if lead else .27, (.76 if lead else .59)*missing)
        # Add a second harmonic only with separate support for that octave.
        overtone = 0.
        if amp and oct_col < len(KEYS):
            overtone = min(.16*amp, .25*max(0.,goal[oct_col]-2*current[oct_col]))
        controls.append((amp,overtone))
        if lead and amp:
            occupied[region,col] = True
    if not np.any(controls):
        return None
    centers = .5*(edges[1:]+edges[:-1])-a
    t = np.arange(length)/SR
    hz = 440*2**((key-69)/12)
    angle = t*(2*np.pi*hz)
    # Oscillators start at phase zero, with a smooth articulation on each end.
    y = np.zeros(length)
    for harmonic, magnitudes in enumerate(np.array(controls).T,1):
        if magnitudes.any():
            y += np.interp(t*SR, centers, magnitudes)*np.sin(angle*harmonic)
    ramp = np.minimum(t/(.008 if lead else .043),
                      (t[-1]-t)/(.038 if lead else .080))
    envelope = .5-.5*np.cos(np.pi*np.clip(ramp,0.,1.))
    return y*envelope*(.67+.33*velocity)


def _thin(pad, guide, rendered, pad_levels, active):
    """Attenuate stable pad pitches absent from the guide using the pad's own phase.

    Adjacent notes are protected by narrow notches. Decisions need ~200 ms
    of support and are applied with smoothly overlapping Hann windows.
    """
    size, step = 8192, 2048
    win = np.hanning(size)
    frequency = np.fft.rfftfreq(size,1/SR)
    hz = 440*2**((KEYS-69)/12)
    widths = np.maximum(6., .016*hz)
    masks = np.exp(-.5*((frequency[None,:]-hz[:,None])/widths[:,None])**2)
    correction = np.zeros_like(pad)
    for center in range(0,len(pad),step):
        i = min(len(active)-1, center//HOP)
        if not active[i]:
            continue
        region = slice(max(i-10,0),i+11)
        goal = _strength(guide[region])
        voice = np.minimum(_strength(pad_levels[region]), _strength(rendered[region]))
        excess = np.clip((voice-2.75*goal-.09)/.17,0.,1.)
        # Most prominent excess notes only, never a broad level ride.
        cuts = np.flatnonzero(excess > 0.)
        if not len(cuts):
            continue
        cuts = cuts[np.argsort(voice[cuts])[-3:]]
        mask = np.max(masks[cuts]*excess[cuts,None],axis=0)
        offset = center-size//2
        lo,hi = max(0,offset),min(len(pad),offset+size)
        region = slice(lo-offset,hi-offset)
        frame = np.zeros((size,2))
        frame[region] = pad[lo:hi]*win[region,None]
        band = np.fft.irfft(np.fft.rfft(frame,axis=0)*mask[:,None],axis=0)
        # Four overlapping squared Hann windows sum to approximately 1.5.
        correction[lo:hi] += (.35/1.5)*band[region]*win[region,None]
    return correction


def process(x, source, plan, amount=1.):
    """Return independent copies. Only lead and pad may change. Amount is 0–2."""
    if not isinstance(amount,(int,float)) or not np.isfinite(amount) or not 0<=amount<=2:
        raise ValueError("Expected amount in 0–2")
    source = np.asarray(source,dtype=float)
    common.check(source)
    out = {role:np.array(stem,dtype=float,copy=True) for role,stem in x.items()}
    if not {"lead","pad"} <= out.keys() or any(
            v.shape != source.shape or not np.isfinite(v).all() for v in out.values()):
        raise ValueError("Expected matching finite stereo stems with lead and pad")
    if not amount:
        return out
    events = _events(plan,len(source))
    if not events or common.rms(source)<1.e-8:
        return out
    mix = sum(out.values())
    rms = common.rms(mix)
    if rms < 1.e-8:
        return out
    guide, rendered = _pitch_map(source), _pitch_map(mix)
    active = np.zeros(len(guide),bool)
    occupied = np.zeros_like(guide,dtype=bool)
    for role,a,b,key,velocity in events:
        if role == "pad":
            active[a//HOP:b//HOP] = True
    pad = out["pad"]
    if active.any() and common.rms(pad) > 1.e-8:
        own = _pitch_map(pad)*(common.rms(pad)/rms)
        pad -= amount*_thin(pad,guide,rendered,own,active)
    for row in events:
        role,a,b,_,_ = row
        signal = _repair(*row,guide,rendered,occupied)
        if signal is not None:
            out[role][a:b] += (amount*rms)*signal[:,None]
    return out
