"""Note-level bass articulation and kick contrast on a 48 kHz stereo take.

Only discrete times, octave and scalar level ratios leave the source analysis.
All sample shifting, period extension and overtone filtering operate on the
played bass. Octave reinforcement uses a new, fixed-phase oscillator.
"""
import numpy as np

SR = 48000
HOP = .010


def _meter(audio):
    # Reduce to low-rate stereo for event measurements. A 144 ms Hann
    # window resolves the octave of deep bass even on relatively short notes.
    u = audio[:len(audio)//24*24].reshape(-1, 24, 2).mean(1)
    u = np.pad(u, ((144, 144), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(u, 288, axis=0)[::20]


def _tracks(frames, f):
    # Keep three level readings, one octave apart. Ignore stereo phase.
    times = np.arange(288) / 2000.
    w = np.hanning(288)
    phases = 2*np.pi*f*np.outer([.5, 1., 2.], times)
    bank = np.vstack((np.cos(phases), np.sin(phases))) * w / w.sum()
    levels = np.einsum('ijk,lk->ilj', frames, bank)
    return np.sqrt((levels.reshape(len(frames), 2, 3, 2)**2).sum((1, 3)))


def _event(levels, times, start, end, reach):
    # Decide pitch from the body rather than a transient. Suppress a weak
    # subharmonic or an overtone that only briefly exceeds the fundamental.
    body = (times >= start + min(.06, .23*(end-start))) & (times <= end - .015)
    if body.sum() < 4:
        return None
    powers = np.percentile(levels[body], 65, axis=0)
    if powers.max() < .018:
        return None
    idx = 1
    winner = int(np.argmax(powers))
    if (winner != 1 and powers[winner] > 3.7*powers[1]
            and np.mean(levels[body, winner] > .4*powers[winner]) >= .55):
        idx = winner
    line = levels[:, idx]
    # Follow the contiguous sustained region with the most voiced frames
    # inside the planned note. Avoid counting a lone preceding kick.
    active = line > .51*powers[idx]
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    intervals = edges.reshape(-1, 2)
    if not len(intervals):
        return None
    overlaps = [body[i:j].sum() for i, j in intervals]
    i, j = intervals[np.argmax(overlaps)]
    if max(overlaps) < max(4, .30*body.sum()):
        return None
    on = times[i] if abs(times[i]-start) <= reach else None
    off = times[j-1]+HOP if abs(times[j-1]+HOP-end) <= reach else None
    ratio = round(20*np.log10(max(powers[2], .001)/max(powers[1], .001)))
    return on, off, idx, ratio


def _ramp(t):
    return .5-.5*np.cos(np.pi*np.clip(t, 0., 1.))


def _moving(a, width):
    pad = np.pad(a, (width//2, (width-1)//2), mode='edge')
    c = np.cumsum(np.r_[0., pad])
    return (c[width:]-c[:-width])/width


def _octave(note, f, src, got, strength):
    if src[2] != got[2]:
        # Reduce the wrong octave, keeping some of the original instrument
        # attack and character. Envelope belongs solely to the native stem.
        hz = f * 2.**(src[2]-1)
        if not 25 <= hz <= 260:
            return note
        rms = np.sqrt(np.maximum(0., _moving((note**2).mean(1), round(2*SR/hz))))
        p = np.arange(len(note))*(2*np.pi*hz/SR)
        voice = rms * (1.36*np.sin(p)+.21*np.sin(2*p))
        return (1-.79*strength)*note + .91*strength*voice[:, None]
    difference = src[3]-got[3]
    if src[2] != 1 or abs(difference) < 3 or max(src[3], got[3]) < -27:
        return note
    # A fixed, pitch-following bandpass on the native bass adjusts H2
    # by at most 4 dB. There is no equalization curve from the reference.
    t = np.arange(len(note))*(4*np.pi*f/SR)
    width = round(3*SR/f)
    result = note.copy()
    gain = 10**(strength*np.clip(.45*difference, -4., 4.)/20) - 1
    for c in range(2):
        for basis in (np.cos(t), np.sin(t)):
            v = _moving(note[:, c]*basis, width)
            result[:, c] += 2*gain*basis*_moving(v, width)
    return result


def _retime(bass, guide, notes, beat, amount):
    bscale = np.sqrt(np.mean(bass**2))
    if bscale < 1.e-10:
        return bass.copy()
    played, target = _meter(bass/bscale), _meter(guide)
    result = bass.copy()
    total = len(bass)/SR
    events = sorted((float(n['start']), float(n['start'])+float(n['duration']),
                     int(n['key'])) for n in notes)
    for k, (a, b, key) in enumerate(events):
        f = 440.*2**((key-69)/12.)
        if b-a < .10 or not 25 <= f <= 260 or b <= 0 or a >= total:
            continue
        reach = min(.155, .27*beat, .45*(b-a))
        left = max(0, round((a-reach-.04)/HOP))
        right = min(len(played), round((b+reach+.04)/HOP))
        times = np.arange(left, right)*HOP
        src = _event(_tracks(target[left:right], f), times, a, b, reach)
        got = _event(_tracks(played[left:right], f), times, a, b, reach)
        if src is None or got is None:
            continue
        # Fades may use adjacent silence, never move the following note.
        prev = events[k-1][1] if k else 0.
        following = events[k+1][0] if k+1 < len(events) else total
        if prev > a+.015 or following < b-.015:
            continue  # ambiguous polyphony
        lo = max(0, round(max(prev, a-reach-.04)*SR))
        hi = min(len(bass), round(min(following, b+reach+.04)*SR))
        if hi-lo < .065*SR:
            continue
        delta = 0.
        if src[0] is not None and got[0] is not None:
            diff = src[0]-got[0]
            if .015 <= abs(diff) <= reach:
                delta = round(diff/HOP)*HOP * amount
        idx = np.arange(lo, hi)
        t = idx/SR
        offset = idx-round(SR*delta)
        note = bass[np.clip(offset, lo, hi-1)].copy()
        if delta:
            # A shifted note may hit a neighbouring event at a nonzero
            # sample. Fade both sides of the exposed splice without
            # reading any audio outside the native event's allowed range.
            splice = offset-lo if delta > 0 else hi-1-offset
            note *= _ramp(splice/(.008*SR))[:, None]
        # Trim an overlong sustain, or crossfade to a short periodic loop
        # of the played note. Skip tails with no audible articulation gap.
        if src[1] is not None and got[1] is not None:
            old = got[1]+delta
            goal = got[1]+amount*(src[1]-got[1])
            if old-goal > .019 and old-goal <= 2*reach and goal > a+.065:
                note *= (1-.96*_ramp((t-goal+.023)/.046))[:, None]
            elif .019 < goal-old <= 2*reach and old > a+.11:
                period = round(SR/(f*2.**(got[2]-1)))
                length = max(1, round(.054*SR/period))*period
                end = round((old-.033)*SR)-lo
                if end-length > 0 and end < len(note):
                    loop = note[end-length + (idx-lo-end) % length]
                    blend = _ramp((t-old+.060)/.026) * _ramp((goal-t+.024)/.048)
                    note = note*(1-blend[:, None])+loop*blend[:, None]
        note = _octave(note, f, src, got, amount)
        wet = _ramp((idx-lo)/(.016*SR))*_ramp((hi-1-idx)/(.016*SR))
        result[lo:hi] += wet[:, None]*(note-bass[lo:hi])
    return result


def _pulse(audio):
    # 3 ms block RMS of a boxcar low-pass, used only for kick contrast.
    step = 144
    v = audio[:len(audio)//step*step].reshape(-1, step, 2).mean(1)
    return (v*v).mean(1)


def _contrast(curve, edge, span):
    i, j, k = [round((edge+u*span)/.003) for u in (0, .35, 1.)]
    r = round((edge+.54*span)/.003)
    if i < 0 or k > len(curve) or j <= i or r >= k:
        return None
    onset, bed = curve[i:j].mean(), curve[r:k].mean()
    if min(onset, bed) <= 1.e-12:
        return None
    return np.clip(10.*np.log10(onset/bed), -15., 18.)


def _pocket(out, guide, kicks, beat, amount):
    target = _pulse(guide)
    current = _pulse(sum(out.values()))
    drums = _pulse(out['drums'])
    if not len(drums) or not drums.max():
        return
    for k, start in enumerate(kicks):
        span = min(.23, beat*.40)
        if k+1 < len(kicks):
            span = min(span, .85*(kicks[k+1]-start))
        if span < .09:
            continue
        want, got = [_contrast(c, start, span) for c in (target, current)]
        if want is None or got is None or abs(want-got) < .65:
            continue
        peak = drums[round(start/.003):round((start+.35*span)/.003)]
        if not len(peak) or peak.max() < .0025*drums.max():
            continue
        diff = np.clip(round(2*(want-got))*.5, -6., 6.) * amount
        i = max(0, round((start-.009)*SR))
        j = min(len(guide), round((start+span)*SR))
        u = np.arange(i, j)/SR-start
        attack = _ramp((u+.009)/.009)*_ramp((.68-u/span)/.41)
        out['drums'][i:j] *= 10**(attack[:, None]*.54*diff/20)
        if diff > 0:
            duck = _ramp((u+.003)/.016)*_ramp((.82-u/span)/.63)
            out['bass'][i:j] *= 10**(-duck[:, None]*.23*diff/20)


def process(x, source, plan, amount=1.):
    """Return an independent stem dictionary. Strength ranges from 0 to 1."""
    guide = np.asarray(source, dtype=float)
    if guide.ndim != 2 or guide.shape[1] != 2 or not len(guide) or not np.isfinite(guide).all():
        raise ValueError('Expected finite stereo source')
    out = {k: np.array(v, dtype=float, copy=True) for k, v in x.items()}
    if any(v.shape != guide.shape or not np.isfinite(v).all() for v in out.values()):
        raise ValueError('Expected finite, aligned stereo stems')
    if not 0 <= amount <= 1 or not np.isfinite(plan['bpm']) or plan['bpm'] <= 0:
        raise ValueError('Invalid controller amount or tempo')
    scale = np.sqrt(np.mean(guide**2))
    if not amount or scale < 1.e-10:
        return out
    guide = guide/scale
    beat = 60./plan['bpm']
    notes = plan['notes']
    if notes.get('bass'):
        out['bass'] = _retime(out['bass'], guide, notes['bass'], beat, amount)
    kicks = sorted(float(e['start']) for e in notes.get('drums', []) if int(e['key']) == 36)
    if kicks:
        _pocket(out, guide, kicks, beat, amount)
    return out
