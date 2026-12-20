"""Audio-only pitch estimates for the aligned 48 kHz stereo mixes.

At 10 ms intervals we pick stable spectral ridges in the stereo sum of powers.
This estimates prominent parts in a sparse synth mix. It cannot identify a
player, recover inaudible notes or separate pedal/reverb tails from note-offs.
Public note rows are [onset s, end s, fractional MIDI pitch, attack amplitude].
"""
import numpy as np


HOP = .01
LO = 27
HI = 90
KEYS = np.arange(LO, HI + 1)


def _ridges(x, low=False):
    # Downsample for pitch only. A short anti-alias filter precedes decimation.
    rms = np.sqrt(np.mean(np.square(x)))
    count = (len(x) + 479) // 480
    level = np.zeros((count, len(KEYS)))
    cents = np.zeros_like(level)
    if not rms:
        return level, cents
    u = np.arange(-32, 33)
    kernel = np.hanning(65) * np.sinc(.09375*u)
    kernel /= kernel.sum() * rms
    signal = np.stack([np.convolve(ch, kernel, 'full')[32:32+len(x):8] for ch in x.T])
    width = 1200 if low else 720
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(signal, ((0, 0), (width//2, width//2))), width, axis=1)[:, ::60, :]
    win = np.hanning(width)
    for start in range(0, count, 96):
        z = np.fft.rfft(frames[:, start:min(count, start+96)] * win, 2048)[:, :, :(108 if low else 545)]
        power = np.abs(z[0])**2 + np.abs(z[1])**2
        t, k = np.nonzero((power[:, 1:-1] > power[:, :-2]) &
                          (power[:, 1:-1] >= power[:, 2:]) & (power[:, 1:-1] > 45))
        k += 1
        a,b,c = [np.log(power[t, k+i] + 1e-15) for i in (-1, 0, 1)]
        shift = .5*(a-c)/(a-2*b+c)
        pitch = 69 + 12*np.log2((k+shift)*(6000/2048/440))
        col = np.rint(pitch).astype(int) - LO
        ok = (col >= 0) & (col < len(KEYS))
        row, col = t[ok]+start, col[ok]
        strength = np.sqrt(np.exp((b-.25*(a-c)*shift)[ok])*.5) * (2/win.sum())
        np.maximum.at(level, (row, col), strength)
        keep = level[row, col] == strength
        cents[row[keep], col[keep]] = (pitch[ok]-LO-col)[keep]
    return level, cents


def _frames(x, n):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((n//2,n//2),(0,0))), n, axis=0)


def _bass(level, detune):
    # Combine octave-related peaks. Persistence through a 350 ms window
    # downweights the kick's sweep and the snare's pitched resonance.
    low, high = level[:,:12], level[:,12:24]
    total = np.maximum(low,high)
    confidence = _frames(np.minimum(total,.38),35).mean(2)
    labels = np.where(confidence.max(1) > .095,confidence.argmax(1),-1)
    quiet = _frames(total.max(1, keepdims=True),5).max(2)[:,0] < .09
    labels[quiet] = -1
    cuts = np.r_[0,1+np.flatnonzero(np.diff(labels)),len(labels)]
    events = []
    for start, stop in zip(cuts[:-1],cuts[1:]):
        j = labels[start]
        if j < 0 or stop-start < 14:
            continue
        lo, hi = low[start:stop,j], high[start:stop,j]
        if np.count_nonzero(np.maximum(lo,hi) > .095) < max(15,.44*(stop-start)):
            continue
        col = j if np.mean(lo) >= .20*np.mean(hi) and np.sum(lo > .05) >= .4*(stop-start) else j+12
        amplitude = level[start:stop,col]
        stable = amplitude > .35*amplitude.max()
        key = KEYS[col]+np.median(detune[start:stop,col][stable])
        strength = total[start:stop,j]
        active = np.flatnonzero(strength >= max(.08,.24*np.percentile(strength,85)))
        if not active.size:
            continue
        onset, end = start, stop
        if start == 0 or labels[start-1] < 0:
            onset = start + active[0]
        if stop == len(labels) or labels[stop] < 0:
            end = start + active[-1]+1
        if events and abs(key-events[-1][2]) <= .55 and onset-events[-1][1] <= 15:
            a,b = events[-1][1],onset
            if b == a or not quiet[a:b].any():
                events[-1][1] = end
                continue
        events.append([onset,end,key,strength.max()])
    notes = np.asarray(events,dtype=float).reshape(-1,4)
    notes[:,:2] *= HOP
    return notes


def _melody(level, detune):
    region = (KEYS >= 60) & (KEYS <= 87)
    keys = KEYS[region]
    raw = level[:, region]
    data = np.sort(_frames(raw,7), axis=2)[:,:,3]
    weight = np.interp(keys, [60, 67, 77, 84], [.69, .87, 1., 1.28])
    data *= weight
    floor = max(.11, np.percentile(data.max(1), 96) * .45)
    padded = np.pad(data, ((8,8),(0,0)))
    past = np.lib.stride_tricks.sliding_window_view(padded, 6, axis=0)[:len(data)].min(2)
    rise = data - past
    # First pronounced rise per attack. Strength favours established partials
    # over isolated spikes, and the larger rise breaks simultaneous ties.
    salience = rise * np.sqrt(data)
    peak = np.lib.stride_tricks.sliding_window_view(
        np.pad(salience, ((7,7),(0,0))), 15, axis=0).max(axis=(1,2))
    ix, cols = np.nonzero((salience == peak[:,None]) & (data >= floor) &
                          (rise >= .30*data) & (rise >= .62*floor))
    bends = detune[:,region]
    events = []
    for t, j in zip(ix, cols):
        key = keys[j]
        strength = data[t:t+6,j].max()
        on = t
        while on > max(0, t-9) and data[on-1,j] > past[t,j]+.30*rise[t,j]:
            on -= 1
        if events and on < events[-1][0]+8:
            continue
        off = t+1
        gate = max(.30*strength, .35*floor)
        while off < len(data) and data[off,j] >= gate:
            off += 1
        if off-on < 5:
            continue
        phase = slice(on, min(off,t+8))
        stable = raw[phase,j] >= .42*strength/weight[j]
        if not np.any(stable):
            continue
        pitch = float(key + np.median(bends[phase,j][stable]))
        for old in reversed(events):
            if abs(pitch-old[2]) < .65:
                old[1] = min(on, old[1])
                break
        events.append([on, off, pitch, strength/weight[j]])
    notes = np.asarray(events, dtype=float).reshape(-1, 4)
    notes[:, :2] *= HOP
    return notes


_TYPES = ((0,4,7), (0,3,7), (0,3,6), (0,4,8), (0,5,7),
          (0,4,7,10), (0,4,7,11), (0,3,7,10))
_TEMPLATES = np.array([[int((pc-root)%12 in kind) for pc in range(12)]
                       for root in range(12) for kind in _TYPES], dtype=float)


def _chords(level, bpm, origin):
    # Round independent beat positions to avoid accumulating timing error.
    step = 60 / bpm
    beats = np.arange(origin % step, len(level)*HOP, step)
    cuts = np.unique(np.r_[0, np.rint(beats/HOP).astype(int), len(level)])
    blocks = []
    for i, stop in zip(cuts[:-1], cuts[1:]):
        segment = level[i:stop]
        # Downweight high melody and short passing tones.
        tones = np.mean(np.sqrt(segment) * (segment > .10), axis=0)
        tones *= np.interp(KEYS, [27, 58, 67, 77, 90], [.90, 1, .95, .58, .25])
        active = tones > max(.065, .16*max(tones))
        chroma = np.zeros(12)
        np.maximum.at(chroma, KEYS[active]%12, tones[active])
        label = bottom = -1
        # A single melody arpeggiating through a triad is insufficient.
        together = np.count_nonzero(segment[:,active] > .10,axis=1)
        if np.count_nonzero(chroma) >= 3 and np.mean(together >= 3) >= .15:
            bottom = int(KEYS[active][0]%12)
            # Penalize unsupported chord tones and require all template tones.
            fit = (_TEMPLATES @ chroma) / _TEMPLATES.sum(1)**.67
            fit[_TEMPLATES @ (chroma==0) > 0] = 0
            if fit.max() > 0:
                label = int(fit.argmax())
        blocks.append((label, bottom, stop-i))
    return np.array(blocks, dtype=int)


def extract(x, *, bpm=None, origin=0.):
    """Return lead, bass and chord features. Input is stereo at 48 kHz."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError('Expected a nonempty finite stereo array')
    level, detune = _ridges(x)
    # An overtone of a strong lower partial is weak evidence for a new pitch.
    cleaned = level.copy()
    for interval, ratio in ((12,.39), (19,.24), (24,.17), (28,.12), (31,.10)):
        above = cleaned[:, interval:]
        above[:] = np.where(above < ratio*level[:, :-interval], 0., above)
    return {'melody': _melody(cleaned, detune),
            'bass': _bass(*_ridges(x,low=True)), 'chords': (_chords(cleaned, bpm, origin) if bpm is not None else np.empty((0,3), dtype=int))}


def pairs(a, b):
    """Ordered one-to-one matches within 50 cents and 50 ms, octaves retained."""
    i = j = 0
    matches = []
    while i < len(a) and j < len(b):
        delta = a[i,0] - b[j,0]
        if abs(delta) <= .0500001 and abs(a[i,2]-b[j,2]) <= .5000001:
            matches.append((i,j))
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return matches


def compare(ref, candidate):
    """Return unrounded rubric points and JSON-safe counts, without editing inputs."""
    points, evidence = {}, {}
    for part, scale in (('melody',10), ('bass',5)):
        a,b = ref[part],candidate[part]
        matches = pairs(a,b)
        ended = sum(abs(a[i,1]-b[j,1]) <= max(.05,.2*(a[i,1]-a[i,0]))+1e-8
                    for i,j in matches)
        den = max(1, len(a)+len(b))
        points[part] = float(scale*(4*len(matches)+2*ended)/den)
        evidence[part] = dict(reference=len(a), candidate=len(b),
                              matched=len(matches), with_ending=int(ended))
        if part == 'melody':
            durations = sum(abs((a[i,1]-a[i,0])-(b[j,1]-b[j,0])) <= .0400001
                            for i,j in matches)
            gaps = sum(k == i+1 and l == j+1 and
                       abs((a[k,0]-a[i,1])-(b[l,0]-b[j,1])) <= .0400001
                       for (i,j),(k,l) in zip(matches,matches[1:]))
            points['articulation'] = float(10*durations/den + 20*gaps/max(1,den-2))
            evidence['articulation'] = dict(matched_lengths=int(durations),
                matched_signed_gaps=int(gaps), reference_gaps=max(0,len(a)-1),
                candidate_gaps=max(0,len(b)-1))
    a,b = ref['chords'],candidate['chords']
    if len(a) != len(b) or np.any(a[:,2] != b[:,2]):
        raise ValueError('Profiles must cover the same aligned time span')
    occupied = (a[:,0] >= 0) | (b[:,0] >= 0)
    same = occupied & (a[:,0] == b[:,0])
    inversion = same & (a[:,1] == b[:,1])
    durations = [int(a[mask,2].sum()) for mask in (occupied,same,inversion)]
    total, roots, inversions = durations
    points['harmony'] = (10*roots+5*inversions)/max(total,1)
    evidence['harmony'] = dict(occupied_s=round(total*HOP,2),
        same_chord_s=round(roots*HOP,2), same_inversion_s=round(inversions*HOP,2))
    return points, evidence
