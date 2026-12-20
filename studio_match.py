"""Audition distances for aligned 48 kHz stereo instrument excerpts.

Only the returned fader adjustment depends on absolute level. The distances are
heuristics for ranking candidates for one role within one project. Estimated
stems can contain spill, so they are not interchangeable with isolated tracks.
"""

from numbers import Real

import numpy as np

SR = 48000
HOP = 240  # 5 ms
WEIGHTS = {
    "lead":  dict(spectrum=25, envelope=20, harmonics=26, pitch=15, attack=10, width=4),
    "pad":   dict(spectrum=30, envelope=21, harmonics=24, pitch=8, attack=7, width=10),
    "bass":  dict(spectrum=22, envelope=20, harmonics=23, pitch=25, attack=8, width=2),
    "kick":  dict(spectrum=26, envelope=19, attack=18, decay=12, bassTail=25),
    "snare": dict(spectrum=34, envelope=25, attack=20, decay=16, width=5),
    "hats":  dict(spectrum=34, envelope=23, attack=19, decay=18, width=6),
}


def _normalize(x):
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != 2
            or len(x) < HOP or x.dtype.kind not in "fiu" or not np.isfinite(x).all()):
        raise ValueError("Expected finite stereo audio at 48 kHz")
    x = x.astype(np.float64, copy=False)
    peak = float(np.max(abs(x)))
    if peak < 1.e-10:
        raise ValueError("Silent audition")
    x = x / peak
    if np.ptp(x, axis=0).max() < 1.e-9:
        raise ValueError("No changing signal in audition")
    level = np.sqrt(np.mean(x*x))
    return x / level, 20*(np.log10(peak) + np.log10(level))


def _events(notes, bpm, seconds):
    if not isinstance(bpm, Real) or isinstance(bpm, bool) or not 1 <= bpm <= 1000:
        raise ValueError("Invalid tempo")
    if not isinstance(notes, (list, tuple)):
        raise ValueError("Expected notes in beat units")
    events = []
    for n in notes:
        if not isinstance(n, dict):
            raise ValueError("Invalid note")
        key, beat, dur = (n.get(k) for k in ("key", "beat", "dur"))
        if (any(not isinstance(z, Real) or isinstance(z, bool) or not np.isfinite(z)
                for z in (key, beat, dur)) or not 0 <= key <= 127 or dur <= 0):
            raise ValueError("Invalid note key, beat or duration")
        start, length = beat*(60./bpm), dur*(60./bpm)
        if start < seconds and start+length > 0:
            events.append((max(0., start), min(seconds, start+length), key))
    return sorted(events)


def _distance(a, b):
    """Hellinger distance between two distributions of energy."""
    total_a, total_b = a.sum(), b.sum()
    if min(total_a, total_b) <= 0:
        return float(max(total_a, total_b) > 0)
    delta = np.sqrt(a/total_a) - np.sqrt(b/total_b)
    return float(np.sqrt(.5*np.sum(delta*delta)))


def _features(x, kick):
    # Frequency bands use both channel powers, including anti-phase signals.
    size = 2400 if kick else 4800
    hop = HOP if kick else size//2
    padded = np.pad(x, ((size//2, size//2), (0, 0)))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
    win = np.hanning(size)
    frequencies = np.fft.rfftfreq(size, 1./SR)
    bins = np.unique(np.searchsorted(frequencies, np.r_[0., np.geomspace(30., 18000., 42)]))
    power = np.zeros(len(frequencies))
    low = np.empty(len(blocks)) if kick else None
    for i in range(0, len(blocks), 48):
        z = np.fft.rfft(blocks[i:i+48]*win, axis=-1)
        p = (np.abs(z)**2).sum(1)
        power += p.sum(0)
        if kick:
            low[i:i+len(p)] = p[:, (frequencies >= 30) & (frequencies <= 140)].sum(1)
    env = np.add.reduceat((x*x).sum(axis=1), np.arange(0, len(x), HOP))
    width = float(np.sqrt(np.mean((x[:, 0]-x[:, 1])**2))*.5)
    return np.add.reduceat(power, bins), env, low, width


def _time_errors(a, b, events, bpm, drums):
    # Measure the first 10% and 90% of energy from each actual attack.
    # Limit sustain observations at the next hit to avoid measuring its tail.
    starts = sorted({int(round(t*SR/HOP)) for t, _, _ in events})
    window = round(min(.5, 60/bpm)*SR/HOP) if drums else 40
    errors = []
    for i, j in zip(starts, starts[1:]+[len(a)]):
        stop = min(j, i+window, len(a))
        if stop-i < 4:
            continue
        aa, bb = a[i:stop].cumsum(), b[i:stop].cumsum()
        if aa[-1] < 1.e-5*a.sum():
            continue
        if bb[-1] < 1.e-5*b.sum():
            errors.append([stop-i, stop-i])
            continue
        q = np.array([.1, .9])
        errors.append(abs(np.searchsorted(aa, q*aa[-1])-np.searchsorted(bb, q*bb[-1])))
    if not errors:
        return None
    return np.mean(errors, axis=0)*(1000*HOP/SR)


def _tone(x, y, events, bass):
    # Inspect individual MIDI events rather than matching peaks in a whole
    # phrase. An octave error must not pass simply because pitch classes agree.
    distances, tuning, weights = [], [], []
    for index in np.linspace(0, len(events)-1, min(len(events), 48), dtype=int):
        start, stop, key = events[index]
        f0 = 440*2**((float(key)-69)/12)
        start += min(.065 if bass else .016, .18*(stop-start))
        i = round(start*SR)
        j = round(min(stop, start+(.22 if bass else .14))*SR)
        if (j-i) < max(720, 3.5*SR/f0):
            continue
        frames = np.stack([x[i:j], y[i:j]], axis=0)
        n = 1 << ((j-i)*2-1).bit_length()
        z = np.fft.rfft(frames*np.hanning(j-i)[None, :, None], n=n, axis=1)
        p = np.sum(np.abs(z)**2, axis=2)
        if p[0].sum() < 1.e-8*n*(j-i):
            continue
        f = np.fft.rfftfreq(n, 1/SR)
        # Include the energy outside harmonic peaks so broadband noise
        # cannot pass as a pitched instrument by matching a few bins.
        center = f0*np.arange(1, 9)
        width = np.minimum(.43*f0, np.maximum(1.35*SR/(j-i), center*.023))
        lows, highs = np.searchsorted(f, [center-width, center+width])
        total = np.cumsum(np.pad(p, ((0, 0), (1, 0))), axis=1)
        partials = total[:, highs]-total[:, lows]
        rest = np.maximum(0., total[:, -1]-partials.sum(axis=1))
        a, b = np.column_stack((partials, rest))
        distances.append(_distance(a, b))

        # Interpolate the local fundamental only where the reference has
        # enough evidence. A missing fundamental in the candidate is a miss.
        ratios = partials[:, 0]/np.maximum(total[:, -1], 1.e-16)
        lo, hi = np.searchsorted(f, [f0*.78, f0*1.22])
        if ratios[0] < .04 or hi-lo < 2:
            continue
        peaks = lo+p[:, lo:hi].argmax(1)
        u, v, w = np.log(p[np.arange(2)[:, None], peaks[:, None]+[-1, 0, 1]]+1.e-15).T
        delta = np.clip(.5*(u-w)/np.minimum(u-2*v+w, -1.e-12), -.5, .5)
        hz = (peaks+delta)*SR/n
        if abs(1200*np.log2(hz[0]/f0)) > 100:
            continue
        error = abs(1200*np.log2(hz[1]/hz[0]))
        tuning.append(1. if ratios[1] < .015 else min(1., error/125))
        weights.append(min(1., ratios[0]/.35))
    return (np.mean(distances) if distances else None,
            np.average(tuning, weights=weights) if tuning else None)


def compare(role: str, reference: np.ndarray, candidate: np.ndarray, notes: list[dict], bpm: float):
    """Rank one audition against a separated guide. Note times are probe-local beats.

    loss and component distances range from 0 (closest) to 1 (furthest).
    Extra metrics ending in Ms give absolute timing errors in milliseconds.
    Unavailable event measurements are omitted and their weights redistributed.
    Add gainDb to the candidate to match the guide's stereo RMS before mixing.
    """
    if role not in WEIGHTS:
        raise ValueError("Unknown audition role")
    x, level_x = _normalize(reference)
    y, level_y = _normalize(candidate)
    if len(x) != len(y):
        raise ValueError("Audition lengths differ")
    events = _events(notes, bpm, len(x)/SR)
    kick = role == "kick"
    drums = role in ("kick", "snare", "hats")
    px, ex, lx, wx = _features(x, kick)
    py, ey, ly, wy = _features(y, kick)
    smooth = np.ones(2 if drums else 6)
    metrics = dict(spectrum=_distance(px, py),
                   envelope=_distance(np.convolve(ex, smooth), np.convolve(ey, smooth)),
                   width=abs(wx-wy))
    timing = _time_errors(ex, ey, events, bpm, drums)
    if timing is not None:
        attack, decay = timing
        metrics.update(attackMs=attack, attack=min(1., attack/(45 if drums else 90)))
        if drums:
            metrics.update(decayMs=decay, decay=min(1., decay/150))
    if kick:
        tail = _time_errors(lx, ly, events, bpm, True)
        if tail is not None:
            metrics.update(bassTailMs=tail[1], bassTail=min(1., tail[1]/140))
    if not drums:
        harmonics, pitch = _tone(x, y, events, role == "bass")
        if harmonics is not None:
            metrics["harmonics"] = harmonics
        if pitch is not None:
            metrics["pitch"] = pitch
    weights = WEIGHTS[role]
    used = [k for k in weights if k in metrics]
    loss = sum(weights[k]*metrics[k] for k in used)/sum(weights[k] for k in used)
    return dict(loss=round(float(loss), 7), gainDb=round(float(level_x-level_y), 5),
                metrics={k: round(float(v), 6) for k, v in metrics.items()})
