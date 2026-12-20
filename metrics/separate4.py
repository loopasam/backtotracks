"""Deterministic five-way estimates for sparse instrumental synth mixes.

No stems, presets, training or file access are used in separation. The first
pass separates transients at high time resolution. A second, longer analysis
resolves sustained partials. Each mask acts on both original complex channels
and leaves a complementary residual. Shared harmonics and tails are ambiguous:
these are estimates of roles, not independent recordings of the sources.
"""
import numpy as np

if __package__:
    from . import pitched
else:
    import pitched

ROLES = ("lead", "pad", "bass", "drums", "hats")
SR = 48000


def _audio(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite 48 kHz stereo audio")
    return x


def _split(x, size, hop, context, masks):
    """Centered Hann analysis/synthesis and exact overlap normalization.

    Chunking bounds STFT memory. Include context frames across each seam so
    temporal comparisons have the same neighbors as an unchunked analysis.
    """
    half = size // 2
    padded = np.pad(x, ((half, half + hop), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
    win = np.hanning(size)
    freq = np.fft.rfftfreq(size, 1 / SR)
    weight = np.zeros(len(padded))
    first, second = np.zeros_like(padded), np.zeros_like(padded)
    for i in range(0, len(frames), 96):
        end = min(i + 96, len(frames))
        lo, hi = max(0, i - context), min(len(frames), end + context)
        z = np.fft.rfft(frames[lo:hi] * win, axis=-1)
        t = np.arange(lo, hi) * (hop / SR)
        keep = slice(i - lo, end - lo)
        m, n = masks(z, t, freq)
        for mask, out in ((m, first), (n, second)):
            weights = mask[keep, None, :] if mask.ndim == 2 else mask[keep]
            y = np.fft.irfft(z[keep] * weights, axis=-1) * win
            for j, frame in enumerate(y, i):
                out[j*hop:j*hop+size] += frame.T
        for j in range(i, end):
            weight[j*hop:j*hop+size] += win ** 2
    region = slice(half, half + len(x))
    return first[region] / weight[region, None], second[region] / weight[region, None]


def _clip(x):
    return np.clip(x, 0., 1.)


def _percussive(z, t, f, period, origin):
    # Compare each ridge to its local past/future and to neighboring bins.
    # Horizontal persistence indicates a tone. A vertical burst suggests a
    # transient. Median estimates exclude the current attack's immediate tail.
    p = np.sum(np.abs(z) ** 2, axis=1) + 1.e-15
    lags = np.array([-18, -12, -7, 7, 12, 18])
    rows = np.arange(len(t))[:, None] + lags
    rows = np.where(rows < 0, -rows, rows)
    rows = np.where(rows >= len(t), 2*len(t)-2-rows, rows)
    floor = np.median(p[np.clip(rows, 0, len(t)-1)], axis=1)
    rise = _clip(1 - floor / p)
    near = np.pad(p, ((0, 0), (4, 4)), mode="edge")
    vertical = np.sqrt(near[:, :-8] * near[:, 8:])
    noise = vertical / (vertical + .035*p)

    # Use pulse proximity as a prior, never as an instruction to emit a hit.
    # A strong low-frequency event can also occur away from the grid.
    dt = (t - origin + .20*period) % period - .20*period
    beat = _clip((dt + .030) / .025) * _clip((.155 - dt) / .065)
    bottom = f < 195
    low = p[:, bottom].sum(axis=1)
    base = floor[:, bottom].sum(axis=1)
    ratio = low / (base + .02*low + 1.e-10)
    # Offbeat bass pulses can grow several dB without a drum strike. Admit
    # syncopated attacks when their local rise is unambiguous.
    hit = np.maximum(_clip((ratio - 1.1) / 1.7) * beat,
                     _clip((ratio - 5) / 7))[:, None]
    body = _clip((240 - f) / 75)
    low_mask = _clip((1.25*rise + .18) * hit)
    burst = rise * noise
    mid_mask = burst * hit * (.25 + .75 * _clip((f - 330) / 1250))
    drums = low_mask * body + mid_mask * (1-body)

    # Distinguish bright ticks from broad snare noise by spectral color,
    # coincident low attacks and local persistence. Preserve pitched overtones.
    air = p[:, (f >= 10000) & (f < 18500)].mean(axis=1)
    hiss = p[:, (f >= 5200) & (f < 8500)].mean(axis=1)
    bright = air / (air + 1.2*hiss + 1.e-12)
    tonal = _clip((f - 2800) / 3200)
    tick = _clip((f - 2250) / 1900)
    transient = rise * (noise + (1-noise)*tonal)
    hat = _clip(1.85*bright + .34 - .97*hit[:, 0])[:, None]
    hats = transient * tick * hat
    drums = (1 - hats) * (drums * (1-tonal) + tonal * transient * hit)
    return drums, hats


def _ridge(notes, t, f, bass):
    """Soft harmonic combs following each detected pitch, in seconds and Hz."""
    mask = np.zeros((len(t), len(f)))
    for start, end, midi, _ in notes:
        tail = .06 if bass else .58
        if end + tail < t[0] or start - .065 > t[-1]:
            continue
        hz = 440 * 2 ** ((midi - 69) / 12)
        distance = np.maximum(np.maximum(start - t, t - end), 0.)
        time_weight = _clip((tail - distance) / (.06 if bass else .35))
        time_weight *= _clip((t - start + .065) / .045)
        strengths = (1., 1., .24, .40, .10, .12) if bass else (1., .91, .89, .82, .72, .60)
        for multiple, strength in enumerate(strengths, 1):
            center = multiple * hz
            width = (8 if bass else 13) + .014*center
            a, b = np.searchsorted(f, (center - 2*width, center + 2*width))
            if b <= a:
                continue
            shape = _clip(2 - np.abs(f[a:b] - center) / width)
            section = mask[:, a:b]
            np.maximum(section, strength * time_weight[:, None] * shape, out=section)
    return mask


def _pitched(z, t, f, notes):
    low = _ridge(notes["bass"], t, f, True)
    top = _ridge(notes["melody"], t, f, False)
    # Centered, persistent low fundamentals and their first harmonics favor
    # bass. Stereo differences tip ambiguous upper harmonics toward the pad.
    mid = np.abs(z[:, 0]) ** 2
    side = np.abs(z[:, 1]) ** 2
    center = (mid + 1.e-12) / (mid + 3*side + 1.e-12)
    bottom = _clip((153 - f) / 22)
    bass = np.maximum(bottom, low * (.42 + .58*center))
    # Keep the side signal in the low fundamentals. Shared midrange pitch
    # classes are common, so favor the stereo bed for wide upper harmonics.
    bass = np.stack([bass, bass * np.maximum(bottom, .18*center)], axis=1)
    # Let the tracked fundamental override the register prior. High untracked
    # sound includes echoes. The lower, sustained remainder is accompaniment.
    upper = _clip((f - 380) / 210)
    lead = np.maximum(top * (.86 + .14*center), upper * .80)
    return lead[:, None] * (1 - bass), bass


def separate(x, profile=None, *, bpm, origin):
    """Estimate five stereo roles summing to x. BPM and beat origin are hints."""
    x = _audio(x)
    if not np.isfinite(bpm) or bpm <= 0 or not np.isfinite(origin):
        raise ValueError("Expected a positive finite tempo and finite beat origin")
    if profile is not None and profile.raw.shape != x.shape:
        raise ValueError("Audio and profile lengths must agree")
    peak = np.abs(x).max()
    if not peak:
        return {k: np.zeros_like(x) for k in ROLES}
    signal = x / peak
    notes = profile.features["notes"] if profile is not None else pitched.extract(signal,bpm=bpm,origin=origin)
    drums, hats = _split(signal, 2400, 480, 18,
                         lambda z, t, f: _percussive(z, t, f, 60 / bpm, origin))
    residual = signal - drums - hats
    ms = np.column_stack([residual.mean(1), (residual[:, 0] - residual[:, 1]) * .5])
    lead, bass = _split(ms, 6000, 960, 0,
                        lambda z, t, f: _pitched(z, t, f, notes))
    for role in (lead, bass):
        role[:, 0], role[:, 1] = role[:, 0] + role[:, 1], role[:, 0] - role[:, 1]
    pad = residual - lead - bass
    return dict(zip(ROLES, (v * peak for v in (lead, pad, bass, drums, hats))))


def validate(truth, estimated):
    """Compare time-aligned isolates at mix gains, without delay correction.

    SI-SDR uses an orthogonal projection onto the known stereo source. Leakage
    is a cross-correlation proxy: naturally correlated stems can raise it even
    with perfect separation. None indicates no measurable comparison.
    """
    a, b = [[_audio(group[k]) for k in ROLES] for group in (truth, estimated)]
    if any(v.shape != a[0].shape for v in a + b):
        raise ValueError("All isolates must share the same aligned duration")
    def inner(x, y):
        return float(np.einsum("ij,ij->", x, y))
    def db(ratio):
        return round(10 * np.log10(np.clip(ratio, 1.e-12, 1.e12)).item(), 3)
    energy = [inner(x, x) for x in a]
    report = {}
    for i, key in enumerate(ROLES):
        power = inner(b[i], b[i])
        cor = [inner(x, b[i]) / np.sqrt(power * p) if p and power else None
               for x, p in zip(a, energy)]
        c = cor[i]
        others = [(abs(r), j) for j, r in enumerate(cor) if i != j and r is not None]
        leakage, j = max(others) if others else (None, None)
        report[key] = dict(
            correlation=None if c is None else round(float(np.clip(c, -1, 1)), 5),
            siSdrDb=None if c is None else db(c*c / max(1 - c*c, 1.e-12)),
            gainDb=None if c is None else db(power / energy[i]),
            leakageDb=None if j is None else db(leakage ** 2),
            strongestLeak=None if j is None else ROLES[j])
    return report
