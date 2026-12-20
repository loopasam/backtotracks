"""Seven production criteria for a stereo mix, calibrated with two or three reference mixes.

extract() runs on original, unnormalized audio. score() returns two empty
dictionaries if reference or metering is incomplete. File identity,
provenance, and the distinct reference hashes belong to the caller.
"""

from collections.abc import Mapping
import math
from numbers import Real

import numpy as np


VERSION = "production-1"
BANDS = (20, 60, 250, 500, 2000, 6000, 20000)
METER_KEYS = ("lufs", "lra", "truePeakDb")
MAXIMA = dict(balance=20, separation=15, transients=15, dynamics=15,
              artifacts=15, stereo=10, mastering=10)


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-12))


def _finite(v):
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _meters(m):
    if not isinstance(m, Mapping) or not all(_finite(m.get(k)) for k in METER_KEYS):
        return None
    if m["lra"] < 0:
        return None
    return {k: float(m[k]) for k in METER_KEYS}


def _bands(p, rate, edges):
    """Interpolate cumulative one-sided power at band edges in Hz."""
    last = p.shape[1] - 1
    pos = np.clip(np.asarray(edges) * (2 * last / rate) + .5, 0, last + 1)
    pos[np.asarray(edges) >= rate / 2] = last + 1
    i = np.minimum(pos.astype(int), last)
    sums = np.column_stack((np.zeros(len(p)), p.cumsum(axis=1)))
    return np.diff(sums[:, i] + (pos - i) * p[:, i], axis=1).clip(min=0)


def _spectral(x, sr):
    # 125 ms Hann windows every 31.25 ms, stereo energy before summation.
    # Only compact band summaries outlive each FFT block.
    hop = round(sr / 32)
    n = 4 * hop
    w = np.hanning(n)
    windows = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)[::hop]
    coarse, mean = [], np.zeros(n // 2 + 1)
    overlap = np.zeros(2)
    mass = np.zeros(2)
    for j in range(0, len(windows), 32):
        p = np.mean(np.abs(np.fft.rfft(windows[j:j+32] * w, axis=-1)) ** 2, axis=1)
        p[:, 1:-1] *= 2
        mean += p.sum(axis=0)
        coarse.append(_bands(p, sr, BANDS))
        # Neighbouring subbands with similar simultaneous energy leave less
        # spectral space. This is a mix proxy, not source attribution.
        for k, edges in enumerate((np.arange(40, 257, 24), np.arange(256, 4097, 128))):
            v = _bands(p, sr, edges)
            a, b = v[:, 1:], v[:, :-1]
            overlap[k] += 2 * np.minimum(a, b).sum()
            mass[k] += (a + b).sum()
    crowd = np.divide(overlap, mass, out=np.ones(2), where=mass > mean.sum() * 1e-8)

    # Two-second sections, including the tail. Normalize each active section
    # to equal in-band RMS, then compare its distribution, not a song timeline.
    frames = np.concatenate(coarse)
    starts = np.arange(0, len(frames), 64)
    sections = np.add.reduceat(frames, starts, axis=0)
    sections /= np.diff(np.r_[starts, len(frames)])[:, None]
    total = sections.sum(axis=1)
    keep = total > total.max() * 1e-3
    if not keep.any():
        return None
    tone = _db(sections[keep] / total[keep, None]).clip(min=-60)
    tone = np.percentile(tone, [25, 50, 75], axis=0)

    # A persistent narrow high-frequency line or an isolated treble burst.
    # Use relative power so changing the master fader cannot fix either.
    freq = np.fft.rfftfreq(n, 1 / sr)
    high = mean[(freq >= 7000) & (freq <= 15500)]
    neighbors = np.lib.stride_tricks.sliding_window_view(high, 33)
    center = neighbors[:, 16]
    spikes = center[center > 100 * np.median(neighbors, axis=1)]
    line_db = _db(spikes.max(initial=0) / max(float(mean.sum()), 1e-30))
    treble = frames[:, -1]
    bursts = 0
    if len(treble) > 8:
        local = np.lib.stride_tricks.sliding_window_view(treble, 9)
        before_after = np.maximum(local[:, 0], local[:, -1])
        hit = ((local[:, 4] > np.maximum(100 * before_after, total.mean() * .35))
               & (local[:, 4] == local.max(axis=1)))
        bursts = np.count_nonzero(hit & ~np.r_[False, hit[:-1]])
    return tone, crowd, float(line_db), int(bursts)


def _attacks(x, sr):
    """Find prominent local rises, then measure attack peak vs following RMS."""
    step = round(.005 * sr)
    blocks = x[:len(x) // step * step].reshape(-1, step, 2)
    power = np.mean(blocks ** 2, axis=(1, 2))
    peaks = np.max(np.abs(blocks), axis=(1, 2))
    windows = np.lib.stride_tricks.sliding_window_view(power, 28)
    before = windows[:, :6].mean(axis=1)
    after = windows[:, 6:8].mean(axis=1)
    peak_windows = np.lib.stride_tricks.sliding_window_view(peaks, 28)
    prior_peak = peak_windows[:, :6].max(axis=1)
    new_peak = peak_windows[:, 6:8].max(axis=1)
    strength = after - before + .2 * (new_peak ** 2 - prior_peak ** 2)
    maximum = np.lib.stride_tricks.sliding_window_view(np.pad(strength, 8), 17).max(axis=1)
    onset = np.flatnonzero((strength == maximum) & (strength > 0)
                           & ((after > 2 * before) | (new_peak > 1.5 * prior_peak))
                           & (after > np.mean(power) * .01))
    if not len(onset):
        return [0., 0.], 0
    # Select at most one attack per 60 ms, strongest first.
    chosen = []
    suppressed = np.zeros(len(windows), bool)
    for i in onset[np.argsort(-strength[onset], kind="stable")]:
        if not suppressed[i]:
            chosen.append(i)
            suppressed[max(0, i - 11):i + 12] = True
    attack = peak_windows[chosen, 6:11].max(axis=1)
    body = windows[chosen, 12:28].mean(axis=1)
    contrast = _db(attack ** 2 / np.maximum(body, power.mean() * 1e-4))
    return np.percentile(contrast, [50, 85]).tolist(), len(chosen)


def _defects(x, sr):
    """Count both PCM16 rails and isolated large jumps at native resolution."""
    clips = int(np.count_nonzero((x <= -1) | (x >= 32767 / 32768)))
    step = round(.01 * sr)
    block_peaks, block_energy = [], []
    for j in range(0, len(x) - 1, 512 * step):
        dx = np.diff(x[j:j + 512 * step + 1], axis=0)
        q = np.max(abs(dx), axis=1)
        if len(q) % step:
            q = np.pad(q, (0, step - len(q) % step), mode="edge")
        q = q.reshape(-1, step)
        block_peaks.append(q.max(axis=1))
        block_energy.append(np.mean(q * q, axis=1))
    pk = np.concatenate(block_peaks)
    # Include neighbouring blocks so a drum starting at a boundary is measured
    # against its actual attack, not just the quiet block that preceded it.
    neighborhood = np.lib.stride_tricks.sliding_window_view(np.pad(np.concatenate(block_energy), 1), 3)
    hit = (pk > .12) & (pk ** 2 > 81 * neighborhood.max(axis=1))
    jumps = np.count_nonzero(hit & ~np.r_[False, hit[:-1]])
    return clips, int(jumps)


def extract(x, sr, meters):
    """Create a small JSON profile from finite, full-scale float stereo frames."""
    if not _finite(sr) or not 32000 <= sr <= 96000 or sr != int(sr):
        raise ValueError("Production expects an integer rate from 32000 to 96000 Hz")
    sr = int(sr)
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != 2 or x.dtype.kind != "f" or len(x) == 0:
        raise ValueError("Expected a nonempty N x 2 float array")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite audio samples")
    x = np.asarray(x, dtype=np.float64)
    out = {"version": VERSION, "meters": _meters(meters), "usable": False}
    if len(x) < sr // 4:
        return out
    moments = x.T @ x / len(x)
    power = float(np.trace(moments) / 2)
    if not math.isfinite(power):
        raise ValueError("Invalid signal power")
    means = x.mean(axis=0)
    cov = moments - np.outer(means, means)
    if np.trace(cov) < 2e-12:
        return out
    spectral = _spectral(x, sr)
    if spectral is None:
        return out
    tone, crowd, line_db, bursts = spectral
    contrast, attacks = _attacks(x, sr)
    clips, jumps = _defects(x, sr)
    denom = math.sqrt(max(0., cov[0, 0]) * max(0., cov[1, 1]))
    rho = float(np.clip(cov[0, 1] / denom, -1, 1)) if denom else 0.
    mono_share = np.clip((power + moments[0, 1]) / (2 * power), 0, 1)
    width = float(_db(1 - mono_share) - _db(mono_share))
    crest = float(_db(max(abs(x.min()), abs(x.max())) ** 2 / power))
    out.update(usable=True, tone=tone.tolist(), crowd=crowd.tolist(), contrast=contrast,
               attacks=attacks, crest=crest, stereo=[width, rho, -float(_db(mono_share))],
               seconds=len(x) / sr, samples=int(x.size), clips=clips, jumps=jumps,
               lineDb=line_db, bursts=bursts)
    return out


def _validate(p):
    if not isinstance(p, dict) or p.get("version") != VERSION:
        raise ValueError("Unexpected production profile version")
    if p.get("usable") is False or _meters(p.get("meters")) is None:
        return False
    if p.get("usable") is not True:
        raise ValueError("Missing production profile status")
    for k, shape in (("tone", (3, 6)), ("crowd", (2,)), ("contrast", (2,)), ("stereo", (3,))):
        a = np.asarray(p.get(k))
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError("Invalid production field " + k)
    for k in ("seconds", "samples", "attacks", "clips", "jumps", "bursts", "lineDb", "crest"):
        if not _finite(p.get(k)) or (k != "lineDb" and p[k] < 0):
            raise ValueError("Invalid production field " + k)
    if not p["samples"] or not p["seconds"] or p["clips"] > p["samples"]:
        raise ValueError("Invalid production duration or clip count")
    if (np.any(np.abs(p["crowd"]) > 1 + 1e-9) or min(p["crowd"]) < 0
            or not -1 <= p["stereo"][1] <= 1 or p["stereo"][2] < 0):
        raise ValueError("Invalid spectral overlap or stereo data")
    return True


def _outside(value, refs):
    return np.maximum(0., np.maximum(np.min(refs, axis=0) - value, value - np.max(refs, axis=0)))


def _credit(delta, half):
    """Half credit at 'half' units beyond the reference envelope."""
    return np.exp2(-np.square(np.minimum(np.maximum(delta, 0) / half, 50)))


def score(profile, refs):
    """Return raw points and short evidence. Empty dicts indicate no grade."""
    if refs is None or len(refs) not in (2, 3) or profile is None or any(r is None for r in refs):
        return {}, {}
    if not all(_validate(p) for p in [profile, *refs]):
        return {}, {}
    p = profile
    pts, why = {}, {}

    def differences(key):
        return _outside(np.asarray(p[key]), [r[key] for r in refs])

    err = differences("tone")
    pts["balance"] = 20 * np.mean(_credit(err, 4.))
    worst = int(np.argmax(err.mean(axis=0)))
    why["balance"] = (f"Six bands, equal section RMS. Mean outside range {err.mean():.2f} dB"
                      + (f", largest gap at {BANDS[worst]}-{BANDS[worst+1]} Hz." if err.max() else "."))

    crowd = np.array(p["crowd"])
    limit = np.max([r["crowd"] for r in refs], axis=0)
    pts["separation"] = 15 * np.mean(_credit(crowd - limit, .15))
    why["separation"] = (f"Mix masking proxy, no stems. Low/mid overlap {crowd[0]:.0%}/{crowd[1]:.0%}"
                         f", reference maxima {limit[0]:.0%}/{limit[1]:.0%}.")

    pts["transients"] = 15 * np.mean(_credit(differences("contrast"), 3.)) if p["attacks"] else 0.
    why["transients"] = (f'{p["attacks"]} attacks. Median / P85 peak over body '
                         f'{p["contrast"][0]:.1f} / {p["contrast"][1]:.1f} dB.'
                         if p["attacks"] else "No distinct attack rises detected.")

    m = p["meters"]
    lra_diff = _outside(m["lra"], [r["meters"]["lra"] for r in refs])
    pts["dynamics"] = 7.5 * (_credit(differences("crest"), 3.) + _credit(lra_diff, 3.))
    why["dynamics"] = f'Crest {p["crest"]:.1f} dB, loudness range {m["lra"]:.1f} LU.'

    def excess_per_minute(key):
        return 60 * (p[key] / p["seconds"] - max(r[key] / r["seconds"] for r in refs))

    line = p["lineDb"] - max(-35., max(r["lineDb"] for r in refs))
    spectral = min(_credit(line, 6.), _credit(excess_per_minute("bursts"), 4.))
    ppm = p["clips"] * 1e6 / p["samples"]
    pts["artifacts"] = (6 * _credit(ppm, 50.) + 4 * _credit(excess_per_minute("jumps"), 4.)
                        + 5 * spectral)
    why["artifacts"] = (f'{p["clips"]} near-rail samples, {p["jumps"]} jump windows, '
                        f'{p["bursts"]} treble bursts, high line {p["lineDb"]:.0f} dB rel.')

    width, rho, loss = p["stereo"]
    stereo = _credit(differences("stereo"), np.array([5., .25, 1.5]))
    pts["stereo"] = float(stereo @ [4., 3., 3.])
    why["stereo"] = f"Side/mid {width:.1f} dB, L/R correlation {rho:.2f}, mono loss {loss:.1f} dB."

    lufs = [r["meters"]["lufs"] for r in refs]
    loud = 5 * _credit(_outside(m["lufs"], lufs), 2.)
    headroom = 5 * np.clip(-m["truePeakDb"], 0., 1.)
    pts["mastering"] = loud + headroom
    why["mastering"] = (f'{m["lufs"]:.1f} LUFS vs {min(lufs):.1f} to {max(lufs):.1f} ({loud:.1f}/5), '
                        f'{m["truePeakDb"]:.2f} dBTP vs -1 ceiling ({headroom:.1f}/5).')
    return {k: round(float(np.clip(v, 0, MAXIMA[k])), 3) for k, v in pts.items()}, why
