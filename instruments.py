"""Native 48 kHz Wavelength orchestration from an absolute-time note plan.

Only low-dimensional measurements guide selection. The instrument generators
accept a voice configuration, a MIDI pitch and a seed, never recording data.
The returned stems are after faders. The native files remain pre-fader.
"""

from pathlib import Path
import json
import math
import os
import struct
import subprocess
import tempfile
import wave

import numpy as np

SR = 48000
ROLES = ("lead", "pad", "bass", "drums", "hats")
TONAL = ROLES[:3]

# Each voice starts with seven upper partials in dB, attack, decay constant,
# held fraction, key-up release (seconds), unison detune (cents) and vibrato.
# The spectrum brightens on stronger strikes and relaxes during each note.
VOICES = {
    "felt keys": ((-10, -21, -25, -31, -33, -42, -44), .008, .38, .25, .12, 1.6, .25),
    "glass mallet": ((-14, -17, -31, -24, -40, -30, -39), .003, .145, .06, .13, .9, .1),
    "wire pluck": ((-6, -12, -15, -20, -22, -24, -27), .004, .21, .13, .082, 1.3, .32),
    "round pipe": ((-23, -13, -28, -20, -33, -27, -42), .021, .34, .72, .095, 2.1, 2.3),
    "sine flute": ((-26, -33, -46, -49, -54, -54, -58), .016, .45, .70, .10, .85, 1.4),
    "bowed silk": ((-8, -13, -17, -19, -22, -26, -27), .094, .7, .81, .39, 6.3, 2.8),
    "soft organ": ((-11, -20, -15, -31, -33, -42, -35), .041, .61, .85, .22, 2.7, .3),
    "brass swell": ((-3, -8, -10, -12, -15, -18, -21), .063, .5, .66, .18, 4.4, 1.7),
    "shimmer": ((-16, -21, -24, -32, -34, -39, -48), .128, .73, .83, .52, 5.8, .6),
    "sub": ((-21, -29, -39, -46, -52, -54, -57), .013, .29, .86, .058, .0, .0),
    "finger bass": ((-5, -12, -21, -24, -27, -30, -39), .006, .27, .41, .067, .0, .0),
    "octave bass": ((2, -11, -9, -20, -21, -33, -28), .008, .22, .70, .048, .0, .0),
    "reed bass": ((-13, -5, -20, -15, -27, -24, -33), .004, .19, .57, .052, .0, .0),
    "saw bass": ((-4, -8, -10, -15, -18, -21, -23), .007, .24, .61, .055, .0, .0),
}
LIBRARY = {
    "lead": tuple(VOICES)[:8],
    "pad": ("shimmer", "bowed silk", "soft organ", "brass swell",
            "round pipe", "felt keys", "sine flute"),
    "bass": tuple(VOICES)[9:],
    "kick": ("rounded", "punch", "deep"),
    "snare": ("brush", "oak", "snap"),
    "hats": ("dust", "nickel", "steel"),
}

# Drum voice controls are independent of the input audio. Pitch in Hz for
# membranes, high-pass corner in Hz for cymbals. Durations are e-folding times.
KIT = {
    "rounded": (56, .115, .10), "punch": (68, .077, .21), "deep": (45, .187, .07),
    "brush": (189, .102, .85), "oak": (157, .071, .43), "snap": (216, .055, .66),
    "dust": (5100, .042, .17), "nickel": (7500, .029, .27), "steel": (9800, .059, .37),
}
DEFAULT_SEED = 1729


def _db(a):
    return 20*np.log10(np.maximum(a, 1.e-10))


def _gain(db):
    return 10**(np.asarray(db)/20)


def _freq(key):
    return 440.*2**((key-69)/12.)


def _rms(v):
    return float(np.sqrt(np.mean(v*v)))


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               allow_nan=False)+"\n", encoding="utf8")


def _clean(source, plan, settings):
    if (not isinstance(source, np.ndarray) or source.ndim != 2 or source.shape[1] != 2
            or not len(source) or not np.isfinite(source).all()):
        raise ValueError("Expected nonempty finite stereo at 48 kHz")
    bpm = float(plan["bpm"])
    meter = float(plan["beats_per_bar"])
    origin = float(plan["origin"])
    if not (math.isfinite(bpm) and 0 < bpm <= 1000 and math.isfinite(origin)
            and meter.is_integer() and 1 <= meter <= 64):
        raise ValueError("Expected a positive tempo and whole beats per bar")
    if set(settings) - {"seed", "voices", "gains"}:
        raise ValueError("Available controls are seed, voices and gains")
    seed = settings.get("seed", DEFAULT_SEED)
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    for kind, name in settings.get("voices", {}).items():
        if kind not in LIBRARY or name not in LIBRARY[kind]:
            raise ValueError(f"Unknown voice {kind}: {name}")
    for kind, db in settings.get("gains", {}).items():
        if kind not in ROLES or not -60 <= float(db) <= 12:
            raise ValueError("Invalid fader setting")
    notes = {}
    for role in ROLES:
        part = []
        for row in plan["notes"].get(role, []):
            start, dur, key, vel = (float(row[k]) for k in ("start", "duration", "key", "velocity"))
            if not (0 <= start < len(source)/SR and 0 < dur < math.inf
                    and 0 <= vel <= 1 and key.is_integer() and 0 <= key <= 127):
                raise ValueError(f"Invalid {role} event: {row}")
            if not vel:
                continue
            part.append(dict(start=start, duration=min(dur, len(source)/SR-start),
                             key=int(key), velocity=vel))
        # MIDI cannot distinguish two voices holding the same channel/key.
        # Keep the strongest simultaneous strike and release before a retrigger.
        merged = []
        last = {}
        for ev in sorted(part, key=lambda n: (n["start"], n["key"])):
            prev = last.get(ev["key"])
            if prev is not None:
                gap = ev["start"] - prev["start"]
                if gap < max(1/SR, 60/bpm/960):
                    prev["velocity"] = max(prev["velocity"], ev["velocity"])
                    prev["duration"] = max(prev["duration"], gap+ev["duration"])
                    continue
                prev["duration"] = min(prev["duration"], gap)
            last[ev["key"]] = ev
            merged.append(ev)
        notes[role] = merged
    return bpm, int(meter), origin, notes, int(seed)


def _spread(rows, maximum=64):
    """Keep the time coverage of long performances while bounding analysis."""
    if len(rows) <= maximum:
        return rows
    return [rows[i] for i in np.linspace(0, len(rows)-1, maximum).astype(int)]


def _window(x, seconds, duration):
    start, size = round(seconds*SR), round(duration*SR)
    y = np.zeros((size, 2))
    lo, hi = max(0, start), min(start+size, len(x))
    if hi > lo:
        y[lo-start:hi-start] = x[lo:hi]
    return y


def _components(x, start, size, hz):
    """Stereo RMS of spectral peaks. Discard phase and neighbouring notes."""
    v = _window(x, start, size)
    win = np.hanning(len(v))
    n = 1 << (len(v)*2-1).bit_length()
    spectrum = np.fft.rfft(v*win[:, None], n, axis=0)
    power = (abs(spectrum)**2).mean(axis=1)
    bins = np.rint(np.asarray(hz)*n/SR).astype(int)
    idx = np.clip(bins[:, None]+np.arange(-1, 2), 0, n//2)
    peaks = np.sqrt(power[idx].max(1))*2/win.sum()
    return np.where(np.asarray(hz) < SR*.46, peaks, 0.)


def _observe_tone(x, rows, role, others):
    """Pool measurements across keys. Downweight partials masked by other voices."""
    measured, weights, levels, rises, tails, spans = [], [], [], [], [], []
    for note in _spread(rows):
        onset, length, key = (note[k] for k in ("start", "duration", "key"))
        f = _freq(key)
        window = float(np.clip(7/f, .065, .155))
        if length < window*.46:
            continue
        hold = min(.42, length*.71)
        hz = f*np.arange(1, 9)
        # Start the bass measurement beyond a simultaneous kick where practical.
        lag = min(length*.25, .09) if role == "bass" else min(.028, length*.17)
        harmonic = _components(x, onset+lag, window, hz)
        fundamental = harmonic[0]
        if fundamental < .018:
            continue
        confidence = np.ones(8)
        for other in others:
            if other is note or other["start"] > onset+lag+window:
                continue
            if other["start"]+other["duration"] < onset+lag:
                continue
            adjacent = _freq(other["key"])*np.arange(1, 6)
            overlap = (abs(hz[:, None]-adjacent) < 1.45/window).any(axis=1)
            confidence[overlap] *= .35
        confidence[hz>=SR*.46] = 0
        measured.append(np.clip(_db(harmonic[1:]/fundamental), -49., 6.))
        weights.append(confidence[1:]*max(.18, confidence[0]))
        early = _components(x, onset, max(.026, window*.45), [f])[0]
        rises.append(float(np.clip(_db(early/fundamental), -18., 3.)))
        if hold > lag+.67*window and onset+hold+.5*window < len(x)/SR:
            late = _components(x, onset+hold-.5*window, window, [f])[0]
            tails.append(float(np.clip(_db(late/fundamental), -24., 6.)))
            spans.append(hold-lag-.5*window)
        levels.append(fundamental/max(note["velocity"], .29))
    if measured:
        values, weight = np.asarray(measured), np.asarray(weights)
        order = np.argsort(values, axis=0)
        mass = np.take_along_axis(weight, order, axis=0).cumsum(0)
        # Slightly below the median to limit positive bias from crowded harmonics.
        idx = np.argmax(mass >= mass[-1]*.42, axis=0)
        spectrum = values[order[idx, np.arange(7)], np.arange(7)]
        reliability = np.clip(weight.mean(0)*1.7, .04, 1.)
    else:
        spectrum = np.array([-11, -18, -24, -28, -33, -35, -39], float)
        reliability = np.zeros(7)
    default = {"lead": -.8, "bass": -.6, "pad": -4.5}[role]
    return dict(observations=len(measured), harmonicsDb=spectrum.round(1).tolist(),
                confidence=reliability.round(2).tolist(),
                riseDb=round(float(np.median(rises)) if rises else default, 2),
                tailDb=round(float(np.median(tails)) if tails else default, 2),
                tailSeconds=round(float(np.median(spans)) if spans else .18, 3),
                strength=round(float(np.median(levels)) if levels else .4, 3))


def _pick_tone(role, measurement, pin):
    target = np.array(measurement["harmonicsDb"])
    weight = np.array(measurement["confidence"])*np.array([1., .84, .73, .6, .5, .4, .32])
    # The response of a short pluck and a held keyboard differs even for the
    # same spectrum. Search both spectral tilt and envelope speed.
    winners = []
    for name in LIBRARY[role]:
        upper, attack, decay, sustain, release, detune, vibrato = VOICES[name]
        for tilt in (-3., 0., 3.):
            partials = np.array(upper)+tilt*np.log2(np.arange(2, 9))
            for speed in (.68, 1., 1.55):
                d = decay*speed
                a = attack*math.sqrt(speed)
                rise = 20*math.log10((1-math.exp(-.018/a))/(1-math.exp(-.075/a)))
                tail = 20*math.log10(sustain+(1-sustain)*math.exp(-measurement["tailSeconds"]/d))
                err = np.average(np.minimum(19., abs(partials-target)), weights=weight+.013)
                loss = err+.8*abs(tail-measurement["tailDb"])+.7*abs(rise-measurement["riseDb"])
                loss += .10*abs(tilt)+.26*abs(math.log(speed))
                if role == "pad":
                    loss += (1-sustain)*2.5
                winners.append((float(loss), name, a, d, sustain, release, detune,
                                vibrato, tilt, speed, partials))
    winners.sort(key=lambda q: q[0])
    win = next(r for r in winners if not pin or r[1] == pin)
    loss, name, attack, decay, sustain, release, detune, vib, tilt, speed, partials = win
    # Restrained trims stop bleed from other notes turning into a new partial.
    trims = np.clip(target-partials, -5., 5.)*weight*.85
    result = dict(name=name, loss=round(loss, 3), trials=len(winners),
                  alternatives={k: round(next(v[0] for v in winners if v[1] == k), 3)
                                for k in LIBRARY[role]},
                  partialsDb=np.clip(partials+trims, -60, 4).round(2).tolist(),
                  tiltDb=tilt, decayScale=speed, attack=round(attack, 5),
                  decay=round(decay, 5), sustain=sustain, release=release,
                  detune=detune, vibrato=vib)
    return result


def _voice(cfg, key, seconds, soft, rng):
    """Additive strings, keys and pipes with velocity-sensitive harmonic damping."""
    t = np.arange(math.ceil(seconds*SR))/SR
    f = _freq(key)
    a, d, s = cfg["attack"], cfg["decay"], cfg["sustain"]
    envelope = (1-np.exp(-t/(a*(1.28 if soft else 1.))))*(s+(1-s)*np.exp(-t/d))
    # Small, delayed vibrato. Oscillators start afresh with the generator's seed.
    drift = cfg["vibrato"]*math.log(2)/1200
    phase = (2*np.pi*f*t + (f*drift/5.1)*(1-np.exp(-t/.16))*np.sin(2*np.pi*5.1*t))
    out = np.zeros((len(t), 2))
    for k, level in enumerate([0., *cfg["partialsDb"]], 1):
        if f*k >= .46*SR:
            break
        angle = rng.uniform(-np.pi, np.pi) if k > 1 else 0.
        bright = 1-(1-np.exp(-t/max(.06, d*.61)))*min(.76, .11*(k-1))
        value = _gain(level-(2.15*math.log2(k) if soft else 0.))*bright
        detune = cfg["detune"]*math.log(2)/1200
        if detune:
            v = k*phase
            # The centered oscillator protects the fundamental in mono.
            spread = (.26 if k == 1 else .42)
            center = (1-spread)*np.sin(v+angle)
            out[:,0] += value*(center+spread*np.sin(v*(1-detune)+angle))
            out[:,1] += value*(center+spread*np.sin(v*(1+detune)+angle))
        else:
            out += (value*np.sin(k*phase+angle))[:,None]
    out *= envelope[:,None]
    return _finish(out, .7)


def _finish(x, peak):
    n = min(len(x)//4, 1100)
    if n:
        x[-n:] *= np.cos(np.linspace(0, np.pi/2, n))[:, None]**2
    return x*(peak/max(1.e-10, np.abs(x).max()))


def _noise(rng, n, low, high):
    f = np.fft.rfftfreq(n, 1/SR)
    # Gentle slopes leave a broad shimmer rather than a bank of pure tones.
    band = (1+(low/np.maximum(f, 1.))**6)**-.5 * (1+(f/high)**8)**-.5
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n))*band, n)
    return x/max(_rms(x), 1.e-8)


def _drum(kind, cfg, seed, key):
    freq, decay, texture = cfg["frequencyHz"], cfg["decay"], cfg["texture"]
    if kind == "hats" and key in (44, 46):
        decay *= 1.95 if key == 44 else 4.2
    rng = np.random.default_rng([seed, key, 1])
    t = np.arange(math.ceil(SR*min(2.6, max(.19, 7*decay))/240)*240)/SR
    n = len(t)
    if kind == "kick":
        # Falling membrane, slight asymmetry and a short wood beater.
        phase = 2*np.pi*(freq*t+1.46*(1-np.exp(-t/.010))+.56*(1-np.exp(-t/.0028)))
        body = (np.sin(phase)+.13*np.sin(2*phase+.17))*np.exp(-t/decay)
        snap = _noise(rng, n, 1100, 6300)*np.exp(-t/.005)
        value = np.tanh(1.5*body+texture*snap)
        v = np.column_stack((value, value))
    elif kind == "snare":
        phase = 2*np.pi*freq*(t+.0037*(1-np.exp(-t/.013)))
        shell = (.87*np.sin(phase)+.37*np.sin(1.54*phase+.2)*np.exp(-t/.047)
                 +.16*np.sin(2.34*phase+.6)*np.exp(-t/.026))*np.exp(-1.13*t/decay)
        wire = _noise(rng, n, 1450, 11300)
        stick = _noise(rng, n, 870, 7200)*np.exp(-t/.0055)
        body = shell+.21*stick+texture*wire*np.exp(-t/decay)
        reflection = .16*texture*_noise(rng, n, 1990, 13000)*np.exp(-t/(decay*1.42))
        v = np.tanh(np.column_stack((body+reflection, body-reflection)))
    else:
        alloy = _noise(rng, n, freq, 15800)
        # Inharmonic bell modes flutter against two differently filtered washes.
        ring = sum(np.sin(2*np.pi*f*t+rng.uniform(0., 2*np.pi))
                   for f in freq*np.array([.73, .93, 1.17, 1.319, 1.61, 1.786]))/2.
        diff = .22*_noise(rng, n, freq, 18200)
        body = (.85*alloy+texture*ring)*np.exp(-t/decay)
        side = diff*np.exp(-t/(decay*1.18))
        v = np.column_stack((body+side, body-side))
    v *= (1-np.exp(-t/(.0005 if kind == "kick" else .00024)))[:, None]
    return _finish(v, .84)


def _pulse(v):
    """Broad body, click, snare-wire and air levels in four short windows."""
    power = []
    for t, duration in ((.0, .018), (.012, .052), (.054, .065), (.115, .081)):
        a = _window(v, t, duration)
        w = np.hanning(len(a))
        p = np.mean(abs(np.fft.rfft(a*w[:,None], axis=0))**2, axis=1)
        cuts = np.searchsorted(np.fft.rfftfreq(len(a), 1/SR),
                               [25, 117, 255, 750, 2300, 6600, 11500, 18800])
        power.append(np.add.reduceat(p, cuts)[:-1]*2/(len(a)*np.sum(w*w)))
    return np.asarray(power)


def _hit_stats(power, kind):
    # Restrict the fit to the register of each strike. A bass note should
    # influence a hat decision as little as possible.
    mask = {"kick": [1., .9, .45, .28, .12, .05, .02],
            "snare": [.08, .74, .64, .93, 1., .8, .28],
            "hats": [0., 0., .02, .1, .45, 1., 1.]}[kind]
    b = power*np.asarray(mask)
    strength = float(np.sqrt(max(b[:2].sum(1))))
    tone = np.sqrt((b[0]+b[1])/max(float(b[:2].sum()), 1.e-18))
    shape = np.clip(_db(np.sqrt(b.sum(1))/max(strength, 1.e-9)), -32., 0.)
    return strength, tone, shape


def _pick_drum(kind, x, rows, pin, seed):
    observations = []
    # Reject quiet events and discount sustained energy already present.
    for note in _spread(rows):
        t = note["start"]
        before = _pulse(_window(x, t-.216, .20)).mean(0)
        after = _pulse(_window(x, t, .20))
        strength, tone, shape = _hit_stats(np.maximum(after-.75*before, 0.), kind)
        if strength > .00012:
            observations.append((strength/max(note["velocity"], .2), tone, shape))
    if observations:
        level, spectra, shapes = zip(*observations)
        goal = np.median(spectra, axis=0)
        tail = np.median(shapes, axis=0)
        gain = float(np.median(level))
    else:
        goal, tail, gain = np.zeros(7), np.zeros(4), 0.
    winners = []
    key = dict(kick=36, snare=38, hats=42)[kind]
    for name in LIBRARY[kind]:
        freq, decay, texture = KIT[name]
        for tune in (.86, 1., 1.15):
            for damping in (.69, 1., 1.36):
                cfg = dict(name=name, frequencyHz=round(freq*tune, 2),
                           decay=round(decay*damping, 5), texture=texture)
                sample = _drum(kind, cfg, seed, key)
                level, bands, shape = _hit_stats(_pulse(sample), kind)
                loss = .10*(abs(tune-1)+abs(damping-1))
                if observations:
                    loss += np.linalg.norm(goal-bands)+.029*np.mean(abs(shape-tail))
                winners.append((float(loss), cfg, level))
    winners.sort(key=lambda item: item[0])
    score, chosen, rendered = next(row for row in winners if not pin or row[1]["name"] == pin)
    chosen.update(loss=round(score, 4), trials=len(winners),
                  alternatives={k: round(next(v[0] for v in winners if v[1]["name"] == k), 4)
                                for k in LIBRARY[kind]})
    evidence = dict(observations=len(observations), tone=goal.round(3).tolist(),
                    contourDb=tail.round(1).tolist(), strength=round(gain, 4))
    return chosen, evidence, gain/max(rendered, .001)


def _pcm24(path, x):
    if not np.isfinite(x).all() or np.max(abs(x)) >= 1:
        raise ValueError("Unsafe generated sample")
    raw = np.rint(x*8388608).astype("<i4").view("u1").reshape(-1, 4)[:, :3]
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 3, SR, len(x), "NONE", ""))
        w.writeframes(raw.tobytes())


def _multisample(media, role, rows, cfg, seed, training_keys, *, track=None):
    """Use one stereo sample per played pitch and velocity layer.

    Adjacent regions meet at key midpoints, so notes added by hand will
    transpose the nearest root. Soft and hard velocity zones never overlap.
    """
    lengths = {}
    for ev in rows:
        key = ev["key"]
        lengths[key] = max(lengths.get(key, 0.), ev["duration"])
    keys = sorted(lengths) or [36 if role == "bass" else 60]
    zones = []
    scale = []
    root_index = ROLES.index(role)
    prefix = track or role
    for i, key in enumerate(keys):
        low = 0 if i == 0 else (keys[i-1]+key)//2+1
        high = 127 if i+1 == len(keys) else (key+keys[i+1])//2
        seconds = max(1.25, lengths.get(key, 0.)+cfg["release"]+.19)
        for soft, begin, end in ((True, 1, 78), (False, 79, 127)):
            rng = np.random.default_rng([seed, root_index, key, 7])
            v = _voice(cfg, key, seconds, soft, rng)
            name = f"{prefix}-{key:03d}-{'soft' if soft else 'bright'}.wav"
            _pcm24(media/name, v)
            zones.append(f"<region> sample={name} pitch_keycenter={key} lokey={low} hikey={high} "
                         f"lovel={begin} hivel={end} amp_veltrack=65 ampeg_attack=0 "
                         f"ampeg_release={cfg['release']} note_polyphony=1")
            if not soft and key in training_keys:
                scale.append(float(_components(v, .025, .102, [_freq(key)])[0]))
    name = f"{prefix}.sfz"
    (media/name).write_text("\n".join(zones)+"\n", encoding="ascii")
    return dict(sfz=f"media/{name}", retrigger="cut"), float(np.median(scale)) if scale else .45


def _kit(media, role, notes, patches, seed):
    keys = {36, 38} if role == "drums" else {42, 44, 46}
    keys.update(ev["key"] for ev in notes)
    files = {}
    for key in sorted(keys):
        kind = "hats" if role == "hats" else ("kick" if key in (35, 36) else "snare")
        sample = _drum(kind, patches[kind], seed, key)
        name = f"{kind}-{key:03d}.wav"
        _pcm24(media/name, sample)
        files[str(key)] = "media/"+name
    return dict(kit=files, oneShot=True, retrigger="cut", choke=[[42, 44, 46]] if role == "hats" else [])


def _fader(estimate, nominal):
    # A conservative blend with a role prior avoids extreme faders when the
    # source is sparse, very quiet, or dominated by another instrument.
    if estimate <= .001:
        return nominal
    return round(float(nominal+.65*np.clip(_db(.16*estimate)-nominal, -10., 8.)), 3)


def _fx(role, width, bpm):
    if role == "bass":
        return []
    amount = min(.38, width)
    mix = {"lead": .045, "pad": .10, "drums": .025, "hats": .032}[role]
    decay = min(2.25, 60/bpm*{"lead": 2.1, "pad": 3.2, "drums": .67, "hats": .81}[role])
    fx = [dict(type="reverb", decay=round(decay, 3), highpass=210, damping=.62,
               predelay=12., width=.87, mix=round(mix*(.67+2.9*amount), 4))]
    if role == "lead" and width > .065:
        fx.insert(0, dict(type="delay", time=.75, feedback=.19, pingpong=True,
                          highpass=380, lowpass=4250, filterEchoes=True,
                          mix=round(min(.12, .021+width*.32), 4)))
    return fx


def _wav(path, frames):
    """Read 32-bit float Wavelength WAV, including files with a fact chunk."""
    raw = path.read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a WAV file: {path.name}")
    offset, fmt = 12, None
    while offset + 8 <= len(raw):
        name, size = struct.unpack_from("<4sI", raw, offset)
        offset += 8
        if offset+size > len(raw):
            raise ValueError("Truncated audio")
        if name == b"fmt " and size >= 16:
            fmt = struct.unpack_from("<HHIIHH", raw, offset)
        if name == b"data":
            if fmt != (3, 2, SR, 8*SR, 8, 32) or size != 8*frames:
                raise ValueError(f"Expected {frames} native stereo float frames in {path.name}")
            out = np.frombuffer(raw, dtype="<f4", count=frames*2, offset=offset).reshape(-1, 2)
            if not np.isfinite(out).all():
                raise ValueError(f"Nonfinite audio in {path.name}")
            return out.astype(np.float64)
        offset += size+(size % 2)
    raise ValueError(f"No waveform in {path.name}")


def _native(wl, directory, frames, tracks):
    with tempfile.TemporaryDirectory(prefix="settings-", dir=directory) as sandbox:
        env = dict(os.environ, APPDATA=sandbox, LOCALAPPDATA=sandbox, XDG_CONFIG_HOME=sandbox)
        # Do not load machine-specific mappings over this project's SFZ voices.
        for key in ("WAVELENGTH_DEFAULTS", "WAVELENGTH_SOUNDS"):
            env.pop(key, None)
        def run(*args):
            result = subprocess.run([str(wl), *args, "--json"], cwd=directory, env=env,
                                    capture_output=True, timeout=420, check=False)
            if result.returncode:
                detail = (result.stderr or result.stdout).decode("utf8", "replace")[-1600:]
                raise RuntimeError(f"Wavelength {args[0]} failed: {detail}")
            report = json.loads(result.stdout)
            if not report.get("ok"):
                raise RuntimeError(f"Wavelength {args[0]} failed: {str(report)[:1200]}")
            return report

        midi = run("export", "job.json", "--out", "Song.mid")
        if not (directory/"Song.mid").is_file() or midi.get("notes") != sum(len(t["notes"]) for t in tracks):
            raise RuntimeError("Incomplete Wavelength MIDI export")
        report = run("render", "job.json", "--out", "render", "--no-png",
                     "--stems", "float", "--deliver", "wav:24", "--jobs", "0")

    if (report.get("failedTracks") or report.get("defaultsApplied")
            or [r["name"] for r in report["tracks"]] != list(ROLES)):
        raise RuntimeError("Unexpected Wavelength overrides or missing parts")
    out = directory/"render"
    mix = _wav(out/"mix.wav", frames)
    stems = {}
    for i, track in enumerate(tracks, 1):
        role = track["name"]
        x = _wav(out/"stems"/f"{i:02d}-{role}.wav", frames)
        stems[role] = x*_gain(track["gain"])
        if track["notes"] and not x.any():
            raise RuntimeError(f"Active {role} instrument rendered silence")
    # Report gains are rounded to tenths of a decibel. Estimate the exact
    # shared normalization from the native mix itself, never the recording.
    premix = sum(stems.values())
    if not premix.any() or not mix.any():
        raise RuntimeError("Native render is silent")
    scale = float(np.sum(premix*mix)/np.sum(premix*premix))
    for v in stems.values():
        v *= scale
    stems["residual"] = mix-sum(stems.values())
    fraction = _rms(stems["residual"])/_rms(mix)
    if not 0 < scale < math.inf or fraction > 1.e-5:
        raise RuntimeError("Native mix does not reconstruct from isolated parts")
    return stems, dict(normalizeGainDb=round(float(_db(scale)), 6),
                       relativeResidualRms=fraction, noteCount=midi["notes"],
                       warnings=report.get("warnings", []), dropouts=report.get("dropouts", []))


def _training(source, notes, sections):
    """Exclude reserved samples even at the edges of spectral windows."""
    use = np.ones(len(source), dtype=bool)
    for row in sections:
        if not row.get("holdout"):
            continue
        lo, hi = round(float(row["start"])*SR), round(float(row["end"])*SR)
        if not 0 <= lo < hi <= len(source):
            raise ValueError("Invalid held-out passage")
        use[lo:hi] = False
    count = int(use.sum())
    if not count:
        raise ValueError("No training audio for instrument selection")
    x = np.array(source, dtype=np.float64, copy=True)
    x[~use] = 0.
    rms = math.sqrt(float(np.sum(x*x))/(2*count))
    if not 1.e-10 < rms < math.inf:
        raise ValueError("No measurable training audio")
    x /= rms
    eligible = {k: [ev for ev in rows if use[min(len(use)-1, round(ev["start"]*SR))]]
                for k, rows in notes.items()}
    width = _rms(.5*(x[:,0]-x[:,1]))*math.sqrt(len(use)/count)
    return x, eligible, width, count


def render(directory: Path, source: np.ndarray, plan: dict, wl: Path, settings: dict = None) -> dict:
    """Select instruments, write an editable project and render the five buses.

    Pass a fresh directory, the aligned float stereo source, the transcription
    (absolute seconds), and a Wavelength 0.6 executable. Optional settings:
    seed, voices (library identifiers), gains (absolute track levels in dB).
    Returns float64 arrays summing to the native mix at the source frame count.
    """
    settings = {} if settings is None else settings
    bpm, meter, origin, notes, seed = _clean(source, plan, settings)
    if not any(notes.values()):
        raise ValueError("The transcription has no playable notes")
    x, training, side, training_frames = _training(source, notes, plan.get("sections", []))
    wl = Path(wl).resolve()
    if not wl.is_file():
        raise FileNotFoundError(wl)
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("job.json", "Song.mid", "choices.json", "media", "render", "sounds.json", "defaults.json"):
        if (directory/name).exists():
            raise FileExistsError(directory/name)
    media = directory/"media"
    media.mkdir()
    pins = settings.get("voices", {})
    chosen, measures, samplers, faders = {}, {}, {}, {}
    pitched = [ev for name in TONAL for ev in training[name]]
    for role in TONAL:
        data = _observe_tone(x, training[role], role, pitched)
        patch = _pick_tone(role, data, pins.get(role))
        chosen[role], measures[role] = patch, data
        keys = {ev["key"] for ev in training[role]}
        samplers[role], strength = _multisample(media, role, notes[role], patch, seed, keys)
        prior = dict(lead=-11., pad=-17., bass=-11.)[role]
        faders[role] = _fader(data["strength"]/max(strength, .02), prior)

    drum_levels = {}
    for kind in ("kick", "snare", "hats"):
        strikes = training["hats"] if kind == "hats" else [
            v for v in training["drums"] if (v["key"] in (35, 36)) == (kind == "kick")]
        patch, data, level = _pick_drum(kind, x, strikes, pins.get(kind), seed)
        chosen[kind], measures[kind] = patch, data
        drum_levels[kind] = _fader(level, dict(kick=-7., snare=-11., hats=-18.)[kind])
    faders["drums"], faders["hats"] = drum_levels["kick"], drum_levels["hats"]
    for role in ("drums", "hats"):
        samplers[role] = _kit(media, role, notes[role], chosen, seed)
    snare_gain = round(float(np.clip(drum_levels["snare"]-faders["drums"], -10., 6.)), 3)
    samplers["drums"]["map"] = {"38": {"gain": snare_gain}}

    tracks = []
    for role in ROLES:
        faders[role] = float(settings.get("gains", {}).get(role, faders[role]))
        channel = 9 if role in ("drums", "hats") else ROLES.index(role)
        rows = [dict(beat=ev["start"]*bpm/60, dur=ev["duration"]*bpm/60,
                     vel=ev["velocity"], key=ev["key"], channel=channel)
                for ev in notes[role]]
        tracks.append(dict(name=role, plugin="builtin:sampler", sampler=samplers[role],
                           notes=rows, gain=faders[role], pan=0., harmony=role in TONAL,
                           fx=_fx(role, side, bpm)))

    # Wavelength ceilings fractional frame counts. A hundredth of a frame
    # guards against decimal serialization rounding an exact length upward.
    job = dict(tempo=bpm, sampleRate=SR, timeSignature=[meter, 4], leadIn=0, tail=0,
               length=(len(source)-.01)/SR, normalize=-3., tracks=tracks)
    if 0 <= origin < len(source)/SR:
        job["markers"] = [dict(name="Downbeat", beat=origin*bpm/60)]
    _json(directory/"job.json", job)
    stems, capture = _native(wl, directory, len(source), tracks)
    _json(directory/"choices.json", dict(
        version=1, sampleRate=SR, frames=len(source), seed=seed, tempo=bpm,
        trainingFrames=training_frames, excludedFrames=len(source)-training_frames,
        trainingNotes={k: len(v) for k,v in training.items()},
        beatsPerBar=meter, origin=origin, sideRms=round(side, 5),
        method="Generated additive instruments, membrane drums and noise cymbals. "
               "Lower losses mean closer measured tone and decay within a role.",
        library={k: list(v) for k,v in LIBRARY.items()}, measured=measures,
        choices=chosen, gains=faders, snareTrimDb=snare_gain, capture=capture,
        settings=dict(seed=seed, voices={k: v["name"] for k,v in chosen.items()}, gains=faders)))
    return stems
