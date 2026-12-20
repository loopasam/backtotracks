"""Two audio-only checks for the lead in aligned 48 kHz stereo mixes.

These are measurements of the mix at the detected lead frequency. Chords,
drums and echoes can share those frequencies. They cannot identify a patch
or isolate the dry synth. All dB scales and tolerances are rubric choices.
"""
import numpy as np

if __package__:
    from . import pitched
else:
    import pitched


_RATE = 48000
_TIMES = np.array([22, 50, 78, 106, 140, 175, 210, 250, 300, 360, 420])
_WINDOW = np.hanning(44 * 48)
_WINDOW *= 2 / _WINDOW.sum()
_OFFSETS = (_TIMES[:, None] - 22) * 48 + np.arange(len(_WINDOW))
_PHASE = -2j * np.pi * np.arange(len(_WINDOW)) / _RATE
_HARMONICS = np.arange(1, 6)
_TONE_WEIGHTS = np.array([.34, .34, .18, .14])


def _notes(profile):
    # engine.Profile.features divides by RMS. Never request it for silence.
    if not np.isfinite(profile.rms) or profile.rms <= 0:
        return np.empty((0, 4))
    notes = np.asarray(profile.features["notes"]["melody"], dtype=float)
    if notes.ndim != 2 or notes.shape[1] != 4:
        raise ValueError("Expected lead rows [onset, end, MIDI pitch, strength]")
    if (not np.isfinite(notes).all() or np.any(np.diff(notes[:, 0]) < 0)
            or np.any(notes[:, 0] < 0) or np.any(notes[:, 1] <= notes[:, 0])
            or np.any((notes[:, 2] < 0) | (notes[:, 2] > 127))):
        raise ValueError("Invalid lead rows")
    return notes


def _measure(profile, notes, index, limit):
    onset, _, midi, _ = notes[index]
    start = round(onset * _RATE)
    stop = len(profile.raw)
    if index + 1 < len(notes):
        stop = min(stop, round(notes[index + 1, 0] * _RATE))
    # Stop before the next detected lead. Do not stop at the estimated note
    # end: silence or a continuing tail after that point is useful evidence.
    n = min(limit, int(np.count_nonzero(_OFFSETS[:, -1] < stop - start)))
    if n < 2:
        return None
    audio = profile.raw[start + _OFFSETS[:n]] / profile.rms
    if not np.isfinite(audio).all():
        return None

    # A Hann-windowed Fourier projection at the measured pitch, including
    # fractional semitones. Combine channel powers so wide notes survive.
    freq = 440 * 2 ** ((midi - 69) / 12)
    if freq * 5 >= _RATE / 2:
        return None
    kernels = np.exp(_PHASE * (freq * _HARMONICS[:, None])) * _WINDOW
    early = min(4, n)
    def power(kernel, samples):
        z = np.einsum("hw,twc->thc", kernel, samples)
        return (z.real ** 2 + z.imag ** 2).mean(axis=2)

    attack = power(kernels, audio[:early])
    peak = attack[:, 0].max()
    if not np.isfinite(peak) or peak < .015 ** 2:
        return None
    # Integrate up to 128 ms. Strong fundamentals contribute more than
    # release noise. Ignore differences below -45 dBc and -30 dB of peak.
    ratios = attack[:, 1:].sum(axis=0) / attack[:, 0].sum()
    partials = 10 * np.log10(np.maximum(ratios, 10 ** -4.5))
    fundamental = np.r_[attack[:, 0], power(kernels[:1], audio[early:])[:, 0]]
    contour = 10 * np.log10(np.maximum(fundamental / peak, .001))
    if not np.isfinite(partials).all() or not np.isfinite(contour).all():
        return None
    return partials, contour


def _round(number):
    return round(float(number), 2)


def _result(name, rows, reference, candidate, matched):
    # A matched note occupies one slot whether successfully measured or not.
    # Both omissions and additions consume slots. The union denominator stays
    # fixed if a difficult matched note is dropped, unlike a matched-only mean.
    slots = max(1, reference + candidate - matched)
    half = 6. if name == "timbre" else 4.
    quality = 0.
    coverage = 0.
    worst = []
    errors = []
    for note, delta, fraction in rows:
        if name == "timbre":
            error = float(np.abs(delta) @ _TONE_WEIGHTS)
        else:
            error = float(np.mean(np.abs(delta)))
        # Smooth similarity, half credit at the stated mean absolute error.
        quality += fraction / (1 + (error / half) ** 2)
        coverage += fraction
        errors.append(error)
        k = int(np.argmax(np.abs(delta)))
        location = "H" + str(k + 2) if name == "timbre" else str(_TIMES[k]) + " ms"
        worst.append(dict(time=round(float(note[0]), 3), midi=round(float(note[2])),
                          errorDb=_round(error), at=location, deltaDb=_round(delta[k])))
    mean = _round(np.mean(errors)) if errors else None
    label = "harmonic level" if name == "timbre" else "lead decay"
    summary = (f"Mean {label} error {mean:.2f} dB across {len(rows)} of {reference} reference notes."
               if errors else f"No comparable lead notes for {label}.")
    evidence = dict(summary=summary, reference=reference, candidate=candidate,
                    matched=matched, measured=len(rows), coverage=round(coverage / slots, 4),
                    meanErrorDb=mean, worst=sorted(worst, key=lambda r: -r["errorDb"])[:3])
    if rows and name == "timbre":
        evidence["medianDeltaDb"] = {
            f"H{k + 2}": _round(np.median([d[k] for _, d, _ in rows])) for k in range(4)}
    if rows and name == "envelope":
        early = [np.mean(d[1:4]) for _, d, _ in rows]
        tail = [np.mean(d[4:]) for _, d, _ in rows if len(d) > 4]
        evidence["medianDeltaDb"] = dict(early=_round(np.median(early)),
                                         tail=_round(np.median(tail)) if tail else None)
        evidence["tailNotes"] = len(tail)
    return round(15 * quality / slots, 3), evidence


def compare(ref, candidate):
    """Return points and evidence for timbre and envelope, each worth 15.

    Input Profiles are already aligned. Positive dB deltas mean the candidate
    partial or envelope sample is louder relative to its own fundamental.
    """
    if ref.raw.shape != candidate.raw.shape:
        raise ValueError("Expected equal-length aligned profiles")
    a, b = _notes(ref), _notes(candidate)
    matches = pitched.pairs(a, b)
    rows = {"timbre": [], "envelope": []}
    for i, j in matches:
        left = _measure(ref, a, i, len(_TIMES))
        if left is None:
            continue
        right = _measure(candidate, b, j, len(left[1]))
        if right is None:
            continue
        n, expected = len(right[1]), len(left[1])
        # If a candidate overlap conceals part of the attack, compare only
        # the shared windows and give no credit for the unavailable portion.
        if n < min(4, expected):
            left = _measure(ref, a, i, n)
            if left is None:
                continue
        rows["timbre"].append((a[i], right[0] - left[0], min(n, 4) / min(expected, 4)))
        rows["envelope"].append((a[i], right[1] - left[1][:n], n / expected))
    points, evidence = {}, {}
    for key, observations in rows.items():
        points[key], evidence[key] = _result(key, observations, len(a), len(b), len(matches))
    return points, evidence
