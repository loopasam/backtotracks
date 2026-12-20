"""Ten aligned listening proxies. Times are local seconds. No gain or time warping.

All pitch and body spectra use the stereo sum of powers. Separated and native
stems need not have matching fader levels. Only their internal contours and
percussion locations are used. Mono playback is evaluated separately.
"""
import numpy as np

SR = 48000
STEP = .015
BLOCK = 96                             # 2 ms
MAXIMA = dict.fromkeys(("bassWeight", "bassCharacter", "richness", "fullness",
                        "interplay", "depth", "micro", "attack", "smoothness",
                        "translation"), 10)


def _db(p):
    return 10 * np.log10(np.maximum(p, 1e-10))


def _credit(error, half):
    return 1 / (1 + (np.asarray(error) / half) ** 2)


def _round(v):
    return np.asarray(v, dtype=float).round(3).tolist()


def _check(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite stereo frames")
    return x


def _spectrum(x, sr):
    """120 ms Hann frames, 15 ms hop. Power is relative to whole-mix RMS."""
    x = _check(x)
    rms = np.sqrt(np.mean(x * x))
    if rms <= 1e-9 or len(x) < sr / 4:
        raise ValueError("Insufficient audio for detail measurements")
    n, hop = 2 * round(.060 * sr), round(STEP * sr)
    w = np.hanning(n)
    view = np.lib.stride_tricks.sliding_window_view(
        np.pad(x / rms, ((n//2, n//2), (0, 0))), n, axis=0)[::hop]
    freq = np.fft.rfftfreq(n, 1 / sr)
    end = np.searchsorted(freq, 12000)
    f = freq[:end]
    tone = np.empty((len(view), end), dtype=np.float32)
    mono = np.empty((len(view), 3))
    side = np.empty(len(view))
    # Two smooth, band-limited mono playback approximations, plus wideband mono.
    weights = np.array([np.ones(end)] + [
        1 / ((1 + (lo / np.maximum(1, f))**4) * (1 + (f / hi)**4))
        for lo, hi in ((170, 8000), (350, 4100))])
    space = (f >= 400) & (f < 7000)
    scale = 1 / (n * np.sum(w*w))
    for j in range(0, len(view), 24):
        z = np.fft.rfft(view[j:j+24] * w, axis=-1)[:, :, :end]
        sl = slice(j, j + len(z))
        tone[sl] = (abs(z[:, 0])**2 + abs(z[:, 1])**2) * scale
        mid = abs(z[:, 0] + z[:, 1])**2 * (.5 * scale)
        mono[sl] = np.einsum("ij,kj->ik", mid, weights)
        side[sl] = (abs(z[:, 0, space] - z[:, 1, space])**2).sum(1) * (.5 * scale)
    edges = np.searchsorted(f, [20, 65, 150, 400, 2000, 6000])
    bands = np.add.reduceat(tone, edges, axis=1, dtype=float)
    return dict(tone=tone, f=f, bands=bands, time=np.arange(len(view))*hop/sr,
                mono=mono, side=side)


def _summary(s):
    p = s["bands"]
    # Use a robust floor so attacks in near-silence do not dominate the rates.
    live = p.sum(1) > .002
    if not live.any():
        raise ValueError("No usable in-band signal")
    high = s["tone"][:, (s["f"] >= 2300) & (s["f"] < 8500)]
    line = np.max(high[:, :-2] + high[:, 1:-1] + high[:, 2:], axis=1)
    # Concentration must also have a substantial absolute mix level.
    harsh = _db(line ** 2 / np.maximum(.001, high.sum(1)))
    narrow = np.percentile(harsh[live], [95, 99.8])
    # 60 ms relative spectral jumps and broadband reversals over 120 ms.
    levels = _db(p + 1e-5)
    shape = levels - np.median(levels, axis=1, keepdims=True)
    motion = np.abs(shape[4:] - shape[:-4])
    active = (p[4:] + p[:-4]) > .0002
    jump = np.percentile(motion[active], 95) if active.any() else 0.
    loud = _db(p.sum(1) + .001)
    dips = np.maximum(0., np.minimum(loud[8:], loud[:-8]) - loud[4:-4])
    return dict(bassDb=_round([_db(p[:, 0].mean()), np.percentile(_db(p[live, 1]), 40)]),
                speakerDb=_round(_db(s["mono"].mean(0))),
                smoothDb=_round([*narrow, jump, np.percentile(dips, 95)]))


def pro_profile(x, sr):
    """Compact native-rate reference measurements. No dependence on song tempo."""
    if not isinstance(sr, (int, float, np.integer, np.floating)) or not 32000 <= sr <= 96000 or int(sr) != sr:
        raise ValueError("Expected a 32–96 kHz integer sample rate")
    return _summary(_spectrum(x, int(sr)))


def _range(pros, key, reference):
    vals = np.array([p[key] for p in pros] + [reference], dtype=float)
    if not np.isfinite(vals).all():
        raise ValueError("Invalid reference summary")
    return vals.min(0), vals.max(0)


def _outside(v, limits):
    a, b = limits
    return np.maximum(0, np.maximum(a - v, v - b))


def _fast(x):
    """2 ms energy traces. Low-pass, body and difference filters are onset proxies."""
    x = _check(x)
    count = len(x) // BLOCK
    x = x[:count*BLOCK] / max(np.sqrt(np.mean(x*x)), 1e-10)
    def energy(y):
        return np.mean(y.reshape(count, BLOCK, 2)**2, axis=(1, 2))
    def box(n):
        a = np.pad(x, ((n//2+1, n//2-1), (0, 0))).cumsum(0)
        return (a[n:] - a[:-n]) / n
    bass = box(192)
    return np.stack((energy(bass), energy(box(24)-bass), energy(x-box(8))))


def _anchors(signal, span):
    """Locate prominent percussive bursts with a refractory period, including t=0."""
    v = np.convolve(signal, np.ones(6)/6, "same")
    if v.max() < 1e-8:
        return []
    peaks = np.flatnonzero((v >= max(.08*np.percentile(v, 99), .01*v.max()))
                          & (v == np.lib.stride_tricks.sliding_window_view(
                              np.pad(v, 10), 21).max(1)))
    hits = []
    for k in peaks[np.argsort(-v[peaks])]:
        before = v[max(0,k-42):max(0,k-12)]
        if before.size and v[k] < 2.5 * before.mean():
            continue
        pre = np.where(v[max(0,k-45):k] < .12 * v[k])[0]
        start = int(max(0, k-45) + pre[-1] + 1) if len(pre) else max(0, int(k)-4)
        if start + 55 <= len(v) and all(abs(start-h) >= span for h in hits):
            hits.append(start)
    return sorted(hits)


def _percussion(ref, candidate, rp, cp, beat):
    a, b = (_fast(x.raw) for x in (ref, candidate))
    drums = _fast(rp["drums"])
    hats = _fast(rp["hats"])[2]
    low, body = [], []
    # Low snares can fire the low-pass detector. Separate them using the
    # dominant resonance of the first 100 ms of the estimated percussion.
    for k in _anchors(drums[0], 75):
        segment = rp["drums"][k*BLOCK:k*BLOCK+4800] * np.hanning(4800)[:, None]
        power = (abs(np.fft.rfft(segment, axis=0))**2).sum(1)
        (low if power[3:12].max() > power[12:24].max() else body).append(k)
    # A kick may have a click, so avoid counting it again as snare body.
    for k in _anchors(drums[1], 50):
        if not any(abs(k-h)<35 for h in low + body):
            body.append(k)
    sets = [low, sorted(body), _anchors(hats, 35)]
    kicks = np.array(sets[0], dtype=int)
    duration = len(a[0])
    recovery = min(150, max(70, round(beat * 230)))
    kicks = kicks[kicks + recovery < duration]

    def kick_info(y, bass):
        # Compare audible kick level relative to total mix, then recovery and
        # ducking relative to the later part of each individual bass pulse.
        smooth = np.convolve(y, np.ones(16)/16, "same")
        low = _fast(bass)[0]
        data = []
        for k in kicks:
            hit = _db(smooth[max(k-8, 0):k+45].max())
            body = _db(y[k+56:k+recovery].mean())
            duck = _db(low[k+56:k+recovery].mean()+.001) - _db(low[k+8:k+43].mean()+.001)
            data.append([hit, hit-body, np.clip(duck, -18, 18)])
        return np.array(data)

    if len(kicks):
        x, y = kick_info(a[0], rp["bass"]), kick_info(b[0], cp["bass"])
        diff = x-y
        worst = int(np.argmax(diff[:, 0]))
        drop = max(0., float(diff[worst, 0]))
        t = round(float(kicks[worst]*.002), 3)
        mean = np.abs(diff).mean(0)
        punch = .8*np.mean(_credit(mean, [3, 4, 6])) + .2*_credit(drop, 4)
        why = dict(summary=f"{len(kicks)} kicks. Largest loss {drop:.1f} dB at {t:.3f} s.",
                   worstDropDb=round(drop, 3), worstTime=t, kicks=len(kicks),
                   hitErrorDb=_round(mean[0]), punchErrorDb=_round(mean[1]), duckErrorDb=_round(mean[2]))
    else:
        punch, why = 0., dict(summary="0 reliable kicks detected.", kicks=0,
                              worstDropDb=None, worstTime=None)

    def shape(y, k):
        # Soft tolerance of 8 ms, followed by attack, body and decay windows.
        start = max(0, k-4)
        peak = _db(y[start:k+12].max()+1e-6)
        parts = [y[start:k+4], y[k+4:k+12], y[k+12:k+28], y[k+28:k+54]]
        return np.maximum(-38, _db(np.array([z.mean() for z in parts])+1e-6) - peak)

    rows, credits = [], []
    for j, (label, anchors) in enumerate(zip(("kick", "body", "hats"), sets)):
        if not anchors:
            continue
        errors = [np.abs(shape(a[j], k) - shape(b[j], k)).mean() for k in anchors]
        worst = int(np.argmax(errors))
        credits.append(.7*np.mean(_credit(errors, 4)) + .3*_credit(errors[worst], 6))
        rows.append(dict(role=label, count=len(anchors), meanDb=_round(np.mean(errors)),
                         worstDb=_round(errors[worst]), worstTime=round(anchors[worst]*.002, 3)))
    total = sum(r["count"] for r in rows)
    worst = max((r["worstDb"] for r in rows), default=0)
    att = np.mean(credits) if credits else 0.
    attack = dict(summary=f"{total} percussion hits. Largest shape error {worst:.1f} dB.", roles=rows)
    return (punch, why), (att, attack), kicks * .002


def _bass(a, b, notes, kicks, sa, sb, pros):
    t = a["time"]
    off = np.ones(len(t), dtype=bool)
    for k in kicks:
        off &= (t < k-.045) | (t > k+.150)
    ref, cand = np.array(sa["bassDb"]), np.array(sb["bassDb"])
    limits = _range(pros, "bassDb", ref)
    dist = _outside(cand, limits)
    clean = off & (a["bands"][:, :2].sum(1) > .003)
    delta = abs(_db(a["bands"][clean, :2].sum(1)) - _db(b["bands"][clean, :2].sum(1)))
    sustain = np.mean(_credit(delta, 4)) if len(delta) else 0.
    weight = .45 * np.mean(_credit(dist, 3)) + .25 * np.mean(_credit(cand-ref, 5)) + .30 * sustain
    info = dict(summary=f"Sub level {cand[0]:.1f} dB relative to mix. Source {ref[0]:.1f} dB.",
                sourceDb=_round(ref), renderDb=_round(cand), rangeDb=_round(limits),
                betweenKicksDb=_round(delta.mean()) if len(delta) else None)

    def ratios(s, ix, hz):
        power = s["tone"][ix].mean(0)
        harmonics = [power[abs(s["f"]-hz*k) <= 10].sum() for k in range(1, 11)]
        base = sum(harmonics[:2])+1e-7
        measures = [harmonics[1]/(harmonics[0]+1e-7), sum(harmonics[2:5])/base,
                    sum(harmonics[5:])/base]
        return np.clip(_db(measures), -36, 24)

    errors = []
    for start, end, pitch, _ in notes:
        ix = (t > start+.04) & (t < end-.035) & off
        if not ix.any():
            continue
        hz = 440 * 2**((pitch-69)/12)
        errors.append(abs(ratios(a, ix, hz) - ratios(b, ix, hz)))
    char = np.mean(_credit(errors, 6)) if errors else 0.
    desc = dict(summary=f"{len(errors)} bass notes. Harmonic error {np.mean(errors) if errors else 0:.1f} dB.",
                notes=len(errors), octaveAndUpperErrorDb=_round(np.mean(errors, axis=0)) if errors else [])
    return (weight, info), (char, desc)


def _richness(a, b):
    # Count only peaks that persist for 75 ms. Neighbouring bins are allowed
    # for vibrato. Neither an isolated click nor more broadband energy wins.
    def ridges(s):
        p = s["tone"][:, (s["f"] >= 150) & (s["f"] < 3600)]
        sustained = np.lib.stride_tricks.sliding_window_view(p, 5, axis=0).min(axis=2)
        v = sustained[:, 2:-2]
        good = ((v > sustained[:, 1:-3]) & (v >= sustained[:, 3:-1])
                & (v > 2 * np.maximum(sustained[:, :-4], sustained[:, 4:]))
                & (v > np.maximum(1e-5, p[2:-2].sum(1, keepdims=True)*.0007)))
        near = np.lib.stride_tricks.sliding_window_view(
            np.pad(good, ((0, 0), (1, 1))), 3, axis=1).any(2)
        floor = _db(np.median(p, axis=1) / np.maximum(p.mean(1), 1e-7)).clip(-45, 0)
        return good, near, floor
    x, nx, fx = ridges(a)
    y, ny, fy = ridges(b)
    both = (np.count_nonzero(x & ny) + np.count_nonzero(y & nx)) / max(1, x.sum()+y.sum())
    excess = np.maximum(0, fy-fx)
    clutter = np.mean(_credit(excess, 8))
    value = both * (.45 + .55 * clutter)
    return value, dict(summary=f"{both:.0%} sustained pitch agreement. Excess noise floor {excess.mean():.1f} dB.",
                       agreement=_round(both), excessFloorDb=_round(excess.mean()),
                       meanRidges=_round([x.sum(1).mean(), y.sum(1).mean()]))


def _body(a, b, notes, origin, beat):
    # Evaluate body in the spaces left by the reference, even where the render
    # filled those spaces. A fixed beat fallback is used for legato passages.
    t = a["time"]
    anchors = list(notes[:, 0]) if len(notes) else list(np.arange(origin, t[-1], beat))
    regions = []
    for i, start in enumerate(anchors):
        stop = anchors[i+1] if i+1 < len(anchors) else t[-1]+STEP
        stop = min(stop, start+max(.35, beat))
        if stop-start < .105:
            continue
        early = (t >= start) & (t < start+.075)
        late = (t >= max(start+.075, stop-.11)) & (t < stop-.015)
        if early.any() and late.any():
            regions.append((early, late))

    def levels(s):
        body = s["bands"][:, 2:4].sum(1)
        direct = s["bands"][:, 3:6].sum(1)
        out = []
        for early, late in regions:
            body_late = _db(body[late].mean() + 1e-5)
            slope = body_late - _db(body[early].mean() + 1e-5)
            # Late lateral power relative to early full power, plus lateral
            # decay. The side floor prevents meaningless ratios on dry mono.
            peak = max(direct[early].mean(), .001)
            floor = peak * 1e-4
            tail = _db(s["side"][late].mean()+floor)
            out.append((body_late, slope, tail-_db(peak), tail-_db(s["side"][early].mean()+floor)))
        return np.asarray(out).reshape(-1, 4)

    aa, bb = levels(a), levels(b)
    err = abs(aa-bb)
    def calc(k):
        if not len(err):
            return 0., 0.
        sub = err[:, k:k+2]
        return np.mean(_credit(sub, [4, 5])), sub.mean()
    f, fe = calc(0)
    d, de = calc(2)
    return ((f, dict(summary=f"{len(err)} inter-note windows. Body error {fe:.1f} dB.",
                     windows=len(err), errorDb=_round(fe))),
            (d, dict(summary=f"{len(err)} lateral tails. Ambience error {de:.1f} dB.",
                     windows=len(err), errorDb=_round(de),
                     lateSideDb=_round([np.median(aa[:, 2]), np.median(bb[:, 2])]) if len(err) else [])))


def _micro(rp, cp, notes):
    # Remove each note's absolute level. Compare local 30 ms movements and
    # within-pitch accent contrasts rather than overall instrument loudness.
    changes, repeats = [], []
    for name, key in (("lead", "melody"), ("bass", "bass")):
        def envelope(x):
            n = len(x)//480
            p = np.mean(x[:n*480].reshape(n, 480, 2)**2, axis=(1, 2))
            return _db(np.convolve(p, [.25,.5,.25], "same") / max(p.mean(), 1e-12)).clip(-30, 30)
        a, b = envelope(rp[name]), envelope(cp[name])
        last = {}
        for start, stop, pitch, _ in notes[key]:
            sl = slice(round(start*100)+1, round(stop*100))
            x, y = a[sl], b[sl]
            if len(x) < 5:
                continue
            changes.append(np.mean(abs((x[3:]-x[:-3]) - (y[3:]-y[:-3]))))
            p = round(pitch)
            diff = np.percentile(x[:12], 80)-np.percentile(y[:12], 80)
            if p in last:
                repeats.append(abs(diff-last[p]))
            last[p] = diff
    value = np.mean(_credit(changes, 3)) if changes else 0.
    if repeats:
        value = .55 * value + .45 * np.mean(_credit(repeats, 3))
    err = np.mean(changes) if changes else 0.
    return value, dict(summary=f"{len(repeats)} repeated notes. Short motion error {err:.1f} dB.",
                       notes=len(changes), repeats=len(repeats), motionErrorDb=_round(err),
                       accentErrorDb=_round(np.mean(repeats)) if repeats else None)


def _playback(a, b, sa, sb, pros):
    ref, cand = np.array(sa["speakerDb"]), np.array(sb["speakerDb"])
    influence = _outside(cand, _range(pros, "speakerDb", ref))
    # Worst decile of local losses after filtering catches polarity errors
    # that an overall ratio can hide. Include only audible reference windows.
    live = a["mono"] > .003
    losses = np.maximum(0, _db(a["mono"])-_db(b["mono"]))
    local = np.array([np.percentile(v[m], 90) if m.any() else 0 for v, m in zip(losses.T, live.T)])
    value = .45*np.mean(_credit(influence, 3)) + .30*np.mean(_credit(local, 6))
    value += .25*np.mean(_credit(cand-ref, 5))
    playback = value, dict(summary=f"Mono level {cand[0]:.1f} dB. Phone-band level {cand[2]:.1f} dB.",
                           modes=["mono", "laptop", "phone"], sourceDb=_round(ref),
                           renderDb=_round(cand), lossP90Db=_round(local))

    ref, cand = np.array(sa["smoothDb"]), np.array(sb["smoothDb"])
    ceiling = _range(pros, "smoothDb", ref)[1]
    # Tolerate naturally changing tone up to either source or benchmark.
    # Excess motion is one-sided. A static mix earns no extra reward.
    excess = np.maximum(0, cand-ceiling)
    smooth = np.mean(_credit(excess, [4, 4, 3, 2]))
    why = dict(summary=f"Treble peak excess {excess[:2].max():.1f} dB. Rapid EQ excess {excess[2]:.1f} dB.",
               measures=["lineP95", "lineP998", "tiltP95", "dipP95"],
               ceilingDb=_round(ceiling), renderDb=_round(cand), excessDb=_round(excess))
    return playback, (smooth, why)


def compare(ref, candidate, ref_parts, cand_parts, pros, *, origin, bpm):
    """Compare aligned 48 kHz engine profiles and five synchronized stereo stems."""
    if (ref.raw.shape != candidate.raw.shape or not np.isfinite(origin)
            or not np.isfinite(bpm) or bpm <= 0):
        raise ValueError("Expected aligned audio and a valid beat grid")
    if pros is None or len(pros) not in (2, 3) or not all(isinstance(p, dict) for p in pros):
        return {}, {}
    for parts in (ref_parts, cand_parts):
        if any(k not in parts or _check(parts[k]).shape != ref.raw.shape
               for k in ("lead", "bass", "pad", "drums", "hats")):
            raise ValueError("Expected five aligned stereo roles for both mixes")
    notes = ref.features["notes"]
    beat = 60/bpm
    a, b = _spectrum(ref.raw, SR), _spectrum(candidate.raw, SR)
    sa, sb = _summary(a), _summary(b)
    checks = {}
    checks["interplay"], checks["attack"], kicks = _percussion(ref, candidate, ref_parts, cand_parts, beat)
    checks["bassWeight"], checks["bassCharacter"] = _bass(a, b, notes["bass"], kicks, sa, sb, pros)
    checks["richness"] = _richness(a, b)
    checks["fullness"], checks["depth"] = _body(a, b, notes["melody"], origin, beat)
    checks["micro"] = _micro(ref_parts, cand_parts, notes)
    checks["translation"], checks["smoothness"] = _playback(a, b, sa, sb, pros)
    points = {k: round(float(np.clip(v, 0, 1)) * MAXIMA[k], 3) for k, (v, _) in checks.items()}
    return points, {k: row for k, (_, row) in checks.items()}
