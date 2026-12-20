"""Band-specific stereo checks and loudness-neutral production improvement.

These use the original seven production checks as a fixed baseline. They do
not replace the clipping, discontinuity or delivery checks on the actual WAV.
"""
import math
import numpy as np

if __package__:
    from . import production
else:
    import production


VERSION = "spatial-gain-1"
MAXIMA = {"bandWidth": 10, "matchedGain": 15}
EDGES = production.BANDS
FLOOR_DB = -50.0  # Fraction of total in-band power below which width is unreliable.


def widths(x, sr):
    """Summarize six bands of stereo power at native rate, without normalization."""
    if not production._finite(sr) or not 32000 <= sr <= 96000 or int(sr) != sr:
        raise ValueError("Expected an integer sample rate from 32000 to 96000 Hz")
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] != 2 or not len(x) or x.dtype.kind != "f"
            or not np.isfinite(x).all()):
        raise ValueError("Expected finite N x 2 floating-point audio")
    out = dict(version=VERSION, edgesHz=list(EDGES), usable=False)
    n = 2 * round(sr / 8)  # 250 ms Hann, approximately 4 Hz per bin.
    if len(x) < n:
        return out
    window = np.hanning(n)
    frames = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)
    starts = np.linspace(0, len(frames) - 1, math.ceil((len(frames) - 1) / (n // 2)) + 1,
                         dtype=int)
    energy = np.zeros((4, len(EDGES) - 1))
    for i in range(0, len(starts), 16):
        block = frames[starts[i:i + 16]].astype(float)
        block -= block.mean(axis=-1, keepdims=True)
        left, right = np.fft.rfft(block * window, axis=-1).transpose(1, 0, 2)
        for dest, z in zip(energy, (left, right, (left + right) / 2, (left - right) / 2)):
            power = np.sum(abs(z) ** 2, axis=0)
            power[1:-1] *= 2
            dest += production._bands(power[None], sr, EDGES)[0]
    left, right, mid, side = energy
    total = mid + side
    # Ignore silent data and round-off left by DC removal. Convert the
    # -120 dBFS power floor to the units of the accumulated windowed FFT.
    if not np.isfinite(total.sum()) or total.sum() <= 1e-12 * len(starts) * n * (window @ window):
        return out
    level = 10 * np.log10(np.maximum(total / total.sum(), 1e-12))
    active = level >= FLOOR_DB
    # Normalize within each band. Bound pure mono and pure side at +/-60 dB.
    share = np.divide(mid, total, out=np.ones_like(mid), where=active).clip(0, 1)
    width = 10 * np.log10(np.maximum(1 - share, 1e-6) / np.maximum(share, 1e-6))
    loss = -10 * np.log10(np.maximum(share, 1e-6))
    denom = np.sqrt(left * right)
    rho = np.divide(mid - side, denom, out=np.zeros_like(total),
                    where=active & (denom > total * 1e-6)).clip(-1, 1)
    out.update(usable=True, active=active.tolist(), levelDb=level.round(4).tolist(),
               widthDb=width.round(4).tolist(), monoLossDb=loss.round(4).tolist(),
               correlation=rho.round(5).tolist())
    return out


def _valid(w):
    if (not isinstance(w, dict) or w.get("version") != VERSION or w.get("usable") is not True
            or w.get("edgesHz") != list(EDGES)):
        return False
    flags = w.get("active")
    if not isinstance(flags, list) or len(flags) != 6 or not any(flags) or any(type(v) != bool for v in flags):
        return False
    for key, lo, hi in (("widthDb", -60, 60), ("levelDb", -120, 0),
                        ("monoLossDb", 0, 60), ("correlation", -1, 1)):
        a = w.get(key)
        if not isinstance(a, list) or len(a) != 6 or not all(production._finite(v) and lo <= v <= hi for v in a):
            return False
    return True


def _bands(source, candidate, refs):
    rows, credits = [], []
    for i, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
        values = [r["widthDb"][i] for r in refs if r["active"][i]]
        s = source["widthDb"][i] if source["active"][i] else None
        c = candidate["widthDb"][i] if candidate["active"][i] else None
        rho, loss = candidate["correlation"][i], candidate["monoLossDb"][i]
        low, high = min(values, default=None), max(values, default=None)
        credit = None
        if len(values) >= 2:
            # Mono sub-bass is always acceptable. Above 60 Hz, once a reference
            # is effectively mono, a narrower mix should not lose points.
            lower = -60 if i == 0 or low <= -30 else low
            if c is None:
                credit = 0.0  # Missing a benchmarked band cannot win its points.
            else:
                gap = max(0, lower - c, c - high)
                # Half-credit scales: 5 dB width error, rho -0.25, or 1.5 dB
                # of extra fold-down loss beyond the decorrelated 3.01 dB.
                phase = max(0, -rho / .25, (loss - 3.011) / 1.5)
                credit = 2 ** (-((gap / 5) ** 2 + phase ** 2))
            credits.append(credit)
        rows.append(dict(loHz=lo, hiHz=hi, sourceDb=s, candidateDb=c, proMinDb=low,
                         proMaxDb=high, correlation=rho if c is not None else None,
                         monoLossDb=loss if c is not None else None,
                         credit=None if credit is None else round(credit, 4)))
    if not credits:
        return None
    least = min((r for r in rows if r["credit"] is not None), key=lambda r: r["credit"])
    summary = f"{len(credits)} stereo bands checked."
    if min(credits) < .999:
        summary += f" Lowest agreement at {least['loHz']}–{least['hiHz']} Hz."
    return round(10 * sum(credits) / len(credits), 3), dict(summary=summary, bands=rows)


def _gain(source, candidate, refs):
    """Compare at source LUFS, without credit for a volume change alone.

    Near-rail and jump counts use absolute sample thresholds. They cannot be
    recalculated at a different gain from compact profiles. Neutralize both
    counts and use one common headroom value, avoiding meter rounding effects.
    Keep the adjusted peak for information only. The main production checks
    still use the actual meter readings and raw defect counts.
    """
    a, b = source["meters"], candidate["meters"]
    gain = a["lufs"] - b["lufs"]

    def baseline(profile):
        meters = dict(profile["meters"], lufs=a["lufs"], truePeakDb=-1.)
        points, _ = production.score(dict(profile, meters=meters, clips=0, jumps=0), refs)
        return round(sum(points.values()), 3)

    before, after = baseline(source), baseline(candidate)
    delta = round(after - before, 3)
    summary = (f"At {a['lufs']:.1f} LUFS, source {before:.2f}, render {after:.2f} "
               f"({delta:+.2f} points). Raw peak, rail and jump checks excluded.")
    evidence = dict(summary=summary, sourceScore=before, candidateScore=after, delta=delta,
                    matchedLufs=a["lufs"], gainDb=round(gain, 3), sourceTruePeakDb=a["truePeakDb"],
                    matchedTruePeakDb=round(b["truePeakDb"] + gain, 3))
    return round(3 * min(5., max(0., delta)), 3), evidence


def compare(source, candidate, refs, source_width, candidate_width, ref_widths):
    """Return points and evidence only for two mixes and two or three valid references."""
    if (not isinstance(refs, (list, tuple)) or len(refs) not in (2, 3)
            or not isinstance(ref_widths, (list, tuple)) or len(ref_widths) != len(refs)):
        return {}, {}
    try:
        if not all(production._validate(p) for p in (source, candidate, *refs)):
            return {}, {}
        if not all(_valid(w) for w in (source_width, candidate_width, *ref_widths)):
            return {}, {}
    except (ValueError, TypeError, OverflowError):
        return {}, {}
    spatial = _bands(source_width, candidate_width, ref_widths)
    if spatial is None:
        return {}, {}
    gain, gain_evidence = _gain(source, candidate, refs)
    return (dict(bandWidth=spatial[0], matchedGain=gain),
            dict(bandWidth=spatial[1], matchedGain=gain_evidence))
