"""In-memory stereo performance and production comparisons at 48 kHz.

Full runs measure 36 criteria when the material supports them. Fast runs
estimate Music and Feel only. The compact NumPy meters are approximate.
"""
from functools import cached_property
import math

import common
import numpy as np

import detail4
import engine
import instrument4
import lead_expression
import production
import production41
import rules4
import separate4
import spatial_gain


SR = common.SR
TARGETS = common.TARGETS
VERSION = "Back to Tracks 1.0"
WEIGHTS = {
    "music": dict(melody=30, drums=20, bass=15, harmony=15, arrangement=15, tempo=5),
    "feel": dict(energy=15, accents=10, articulation=10, groove=12, tension=10,
                 density=5, envelope=10, micro=10, progression=10, transitions=8),
    "sound": dict.fromkeys(("stemBalance", "instruments", "timbre", "bassWeight",
                           "bassCharacter", "richness", "fullness", "interplay",
                           "attack", "depth"), 10),
    "production": dict(balance=20, separation=10, transients=5, dynamics=10,
                       artifacts=15, stereo=5, bandWidth=10, mastering=5,
                       smoothness=10, translation=10),
}
CAPS = {**engine.LIMITS, **production.MAXIMA, "envelope": 15, "timbre": 15}
MAXIMA = {k: v for row in WEIGHTS.values() for k, v in row.items()}


def _audio(x):
    x = np.asarray(x)
    if x.dtype.kind != "f":
        raise ValueError("Expected normalized floating-point audio")
    return common.check(np.asarray(x, dtype=np.float64))


def _copy(a, b):
    """Check identical, polarity-flipped and gain-scaled stereo waveforms."""
    if a.shape != b.shape:
        return False
    aa, bb = (float(np.einsum("ij,ij->", x, x)) for x in (a, b))
    if min(aa, bb) <= 1e-14:
        return False
    return abs(float(np.einsum("ij,ij->", a, b))) >= .999999 * math.sqrt(aa*bb)


def meters(x):
    """Estimate gated loudness, short-term range and 4x interpolated peak.

    Filter stereo channels with the 48 kHz K-weighting transfer function
    using overlap-save. Fixed blocks bound memory for long recordings.
    """
    size, pad = 65536, 4096
    z = np.exp(-2j*np.pi*np.fft.rfftfreq(size))
    k = ((1.53512485958697 - 2.69169618940638*z + 1.19839281085285*z*z)
         / (1 - 1.69065929318241*z + .73248077421585*z*z)
         * (1-z)**2 / (1 - 1.99004745483398*z + .99007225036621*z*z))
    power = np.empty(len(x))
    for i in range(0, len(x), size-pad):
        block = x[max(0, i-pad):i+size-pad]
        off = min(i, pad)
        weighted = np.fft.irfft(np.fft.rfft(block, size, axis=0)*k[:, None], axis=0)
        power[i:i+len(block)-off] = (weighted[off:len(block)]**2).sum(1)
    acc = np.r_[0., power.cumsum()]

    def blocks(length, step):
        length = min(length, len(x))
        i = np.arange(0, len(x)-length+1, step)
        return (acc[i+length]-acc[i])/length

    def loud(q):
        return -.691 + 10*np.log10(np.maximum(q, 1e-14))

    def gated(q, margin):
        active = q[loud(q) > -70]
        if not len(active):
            return np.array([1e-14])
        return active[loud(active) >= loud(active.mean())-margin]

    integrated = loud(gated(blocks(19200, 4800), 10).mean())
    short = loud(gated(blocks(3*SR, SR), 20))
    peak = float(np.max(abs(x)))
    for offset in (.25, .50, .75):
        h = np.sinc(np.arange(-12, 13)-offset)*np.kaiser(25, 8.)
        h /= h.sum()
        for ch in x.T:
            peak = max(peak, float(np.max(abs(np.convolve(ch, h, "same")))))
    return dict(lufs=float(integrated), lra=float(np.ptp(np.percentile(short, [10, 95]))),
                truePeakDb=float(common.db(peak)))


def _profiles(x, span):
    prod = production.extract(x, SR, meters(x))
    width = spatial_gain.widths(x, SR)
    if not prod["usable"] or not width["usable"]:
        raise ValueError("No measurable in-band audio")
    return prod, width, production41.profile(x, SR, span)


def _totals(points, omit):
    totals = {}
    for group, weights in WEIGHTS.items():
        active = [k for k in weights if k in points and k not in omit]
        budget = sum(weights[k] for k in active)
        value = sum(points[k] for k in active)
        totals[group] = round(min(100., 100*value/budget), 3) if budget else 0.
    return totals


def _gate(name, label, ok, value, rule):
    return dict(id=name, label=label, passed=bool(ok), value=value,
                rule=rule, summary=label + ". " + rule)


def _reject(reason):
    return dict(grader=VERSION, status="ineligible", targetsMet=False,
                totals=dict.fromkeys(TARGETS, 0.), scores=dict.fromkeys(MAXIMA, 0.),
                evidence={}, diagnostics={"reason": reason}, targets=dict(TARGETS),
                gates=[_gate("input", "Input integrity", False, reason,
                             "Use a complete audible render and matching stems.")])


def _inactive(ref, evidence, full):
    """Only a lack of evidence in the source may remove a role's budget."""
    a = ref.features
    omit = set()
    if not len(a["notes"]["melody"]):
        omit.update(("melody", "articulation", "timbre", "envelope"))
    if len(a["notes"]["melody"]) < 2:
        omit.add("articulation")
    if not len(a["notes"]["bass"]):
        omit.update(("bass", "bassCharacter"))
    if not np.any(a["notes"]["chords"][:, 0] >= 0):
        omit.add("harmony")
    if not any(len(row[0]) for row in a["hits"]):
        omit.update(("groove", "drums"))
        if "melody" in omit:
            omit.add("accents")
    if not evidence["tempo"]["referenceAttacks"]:
        omit.add("tempo")
    if not len(a["arcs"]):
        omit.add("tension")
    if not evidence["transitions"].get("boundaries"):
        omit.update(("transitions", "progression"))
    if full:
        if not evidence["micro"]["notes"]:
            omit.add("micro")
        if not evidence["interplay"]["kicks"]:
            omit.add("interplay")
        if not evidence["attack"]["roles"]:
            omit.add("attack")
        if not evidence["bassCharacter"]["notes"]:
            omit.add("bassCharacter")
        if max(evidence["bassWeight"]["sourceDb"]) < -42:
            omit.add("bassWeight")
        if not evidence["fullness"]["windows"]:
            omit.update(("fullness", "depth"))
        if evidence["richness"]["meanRidges"][0] < .1:
            omit.add("richness")
    return omit


class Grader:
    """Reusable reference measurements. Treat input arrays as immutable."""

    def __init__(self, source, plan, pros):
        self.source = _audio(source)
        self.plan = dict(plan)
        self.pros = tuple(_audio(v) for v in pros)
        if len(self.pros) not in (2, 3):
            raise ValueError("Expected two or three production references")
        for i, v in enumerate(self.pros):
            if len(v) < SR or np.std(v) < 1e-7:
                raise ValueError("Production references must be audible and at least one second")
            if any(_copy(v, z) for z in self.pros[:i]):
                raise ValueError("Production references must be distinct")
        self._configure()

    def _configure(self):
        bpm = float(self.plan["bpm"])
        beats = float(self.plan["beats_per_bar"])
        origin = float(self.plan["origin"])
        if not (math.isfinite(bpm) and 0 < bpm <= 3000 and beats.is_integer()
                and 1 <= beats <= 64 and math.isfinite(origin) and origin >= 0):
            raise ValueError("Invalid tempo, meter or beat origin")
        self.grid = engine.Grid(bpm, origin, int(beats))
        self.ref = engine.extract(self.source, self.grid)
        self._recent = {}
        self.sections = []
        for row in self.plan.get("sections", []):
            i, j = (round(float(row[k])*SR) for k in ("start", "end"))
            if not 0 <= i < j <= len(self.source)+1:
                raise ValueError("Invalid section interval")
            self.sections.append((i, min(j, len(self.source)), str(row["label"])))

    @cached_property
    def _bench(self):
        span = 4*self.grid.bar
        summaries = [_profiles(v, span) for v in self.pros]
        return (*map(list, zip(*summaries)), [detail4.pro_profile(v, SR) for v in self.pros])

    @cached_property
    def _source_profiles(self):
        return _profiles(self.source, 4*self.grid.bar)[:2]

    @cached_property
    def _parts(self):
        return separate4.separate(self.source, self.ref, bpm=self.grid.bpm, origin=self.grid.origin)

    def grade_section(self, y, stems, index, *, fast=False):
        """Score one declared section of full-length arrays on its original beat phase."""
        if not isinstance(index, int) or not 0 <= index < len(self.sections):
            raise IndexError("Unknown section")
        i, j, label = self.sections[index]
        if len(y) != len(self.source) or any(len(v) != len(y) for v in stems.values()):
            return _reject("Section grading requires full-length arrays")
        offset = self.grid.origin - i/SR
        if offset < 0:
            offset %= self.grid.bar
            if min(offset, self.grid.bar-offset) < 1/SR:
                offset = 0.
        # Keep the reference analysis for repeated tuning of a passage.
        # Bound the cache so long tracks do not retain every separation.
        child = self._recent.pop(index, None)
        if child is None:
            child = object.__new__(Grader)
            child.plan = dict(self.plan, origin=offset, sections=[])
            child.source, child.pros = self.source[i:j], self.pros
            child._configure()
        if len(self._recent) >= 2:
            self._recent.pop(next(iter(self._recent)))
        self._recent[index] = child
        if not fast:
            child._bench = self._bench
        report = child.grade(y[i:j], {k: v[i:j] for k, v in stems.items()}, fast=fast)
        report["diagnostics"]["section"] = dict(index=index, label=label, start=i/SR, end=j/SR)
        return report

    def grade(self, y, stems, *, fast=False):
        y = _audio(y)
        if len(y) != len(self.source) or len(y) < SR:
            return _reject("Expected matching durations of at least one second")
        if min(np.std(v, axis=0).max() for v in (self.source, y)) < 1e-7:
            return _reject("Silent source or render")
        if set(stems) != set(common.ALL):
            return _reject("Expected five instrument stems and residual")
        parts = {k: _audio(v) for k, v in stems.items()}
        if any(v.shape != y.shape for v in parts.values()):
            return _reject("Stem duration mismatch")
        if np.max(abs(sum(parts.values())-y)) > 2e-6:
            return _reject("Stem sum differs from stereo render")
        if _copy(y, self.source) or any(_copy(y, v) for v in self.pros):
            return _reject("The render reproduces reference samples")
        if common.rms(parts["residual"]) > math.sqrt(.1)*common.rms(y):
            return _reject("More than 10% of mix power is in the unassigned return")
        return self._compare(y, parts, fast)

    def _compare(self, y, parts, fast):
        grid = self.grid
        raw = engine.extract(y, grid)
        scores, evidence, candidate, _ = engine.compare_aligned(self.ref, raw)
        if candidate is None:
            return _reject("No audible overlap")
        shift = round(evidence["tempo"]["globalDelayMs"]*SR/1000)
        if shift:
            valid = slice(max(0, -shift), len(y)-max(0, shift))
            if _copy(self.source[valid], candidate.raw[valid]):
                return _reject("The aligned render reproduces reference samples")
        native = {k: engine.fit(parts[k], len(y), shift) for k in common.ROLES}
        result = dict(grader=VERSION, status="preview" if fast else "graded", targets=dict(TARGETS),
                      evidence=evidence, diagnostics=self._diagnostics(candidate))
        timing = dict(origin=grid.origin, bpm=grid.bpm)

        def include(pair):
            scores.update(pair[0])
            evidence.update(pair[1])

        include(instrument4.phrase(self.ref, candidate, beats_per_bar=grid.beats_per_bar, **timing))
        if not fast:
            base, widths, checks, details = self._bench
            try:
                src, src_width = self._source_profiles
                prod, width, profile = _profiles(y, 4*grid.bar)
                include(detail4.compare(self.ref, candidate, self._parts, native, details, **timing))
            except ValueError as exc:
                return _reject(str(exc))
            include(lead_expression.compare(self.ref, candidate))
            separated = separate4.separate(candidate.raw, candidate, **timing)
            roles = instrument4.roles(self.ref, candidate, self._parts, separated, native)
            include(roles)
            result["stems"] = roles[2]
            include(production.score(prod, base))
            include(spatial_gain.compare(src, prod, base, src_width, width, widths))
            if "matchedGain" not in scores:
                return _reject("Insufficient jointly measurable stereo bands")
            scores.pop("matchedGain")
            result.update(matchedGain=evidence.pop("matchedGain"), productionMeasurements=prod,
                          productionChecks=dict(references=checks, render=profile),
                          localLoss=rules4.local(self.ref, candidate))
        omitted = _inactive(self.ref, evidence, not fast)
        if not fast and not self._source_profiles[0]["attacks"]:
            omitted.add("transients")
        pts = {k: round(float(np.clip(v/CAPS.get(k, MAXIMA[k]), 0., 1.)*MAXIMA[k]), 3)
               for k, v in scores.items()}
        result.update(scores=pts, totals=_totals(pts, omitted), inactive=sorted(omitted))
        if fast:
            gates = [_gate("complete", "Full assessment", False, "Preview", "Run all criteria.")]
        else:
            if set(pts) != set(MAXIMA) or not np.isfinite(list(pts.values())).all():
                return _reject("Incomplete measurements")
            skip = {gate for metric, gate in (("melody", "lead"), ("interplay", "kick"),
                    ("bassWeight", "lowBalance"), ("richness", "sustain")) if metric in omitted}
            gates = [g for g in production41.evaluate(result) if g["id"] not in skip]
            result["diagnostics"]["inactiveGates"] = sorted(skip)
        result["gates"] = gates
        result["targetsMet"] = bool(not fast and all(g["passed"] is True for g in gates)
                                    and all(result["totals"][k] >= v for k, v in TARGETS.items()))
        return result

    def _diagnostics(self, candidate):
        sections = []
        for i, j, label in self.sections:
            levels = [float(common.db(common.rms(a.raw[i:j])/a.rms)) for a in (self.ref, candidate)]
            sections.append(dict(label=label, start=i/SR, end=j/SR, sourceDb=round(levels[0], 3),
                                 candidateDb=round(levels[1], 3), deltaDb=round(levels[1]-levels[0], 3)))
        return dict(bpm=self.grid.bpm, beatsPerBar=self.grid.beats_per_bar, origin=self.grid.origin,
                    sections=sections, referenceCount=len(self.pros),
                    metering="NumPy K-weighted loudness and 4x interpolated peak estimates",
                    scope="Instrumental stereo performance. Source stems and note labels are estimates.")
