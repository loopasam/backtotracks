"""Synthetic fixtures only. Run python -B -m unittest test_grader from this folder."""
import json
import math
import unittest

import common
import numpy as np

from grader import Grader, MAXIMA, TARGETS, WEIGHTS, meters


def ensemble(bpm=134., shift=0., seconds=4., origin=.11):
    t = np.arange(round(common.SR*seconds))/common.SR
    beat = 60/bpm
    start = np.floor((t-origin)/beat).astype(int)
    pos = (t-origin) % beat
    note = np.take([0, 2, 7, 0, 4, -5, 0, 5], start, mode="wrap")
    hz = 440*2**((note+shift)/12)

    def pair(v, level=1.):
        return np.column_stack([v, level*v])

    parts = dict(lead=pair(.20*np.sin(2*np.pi*hz*pos)*np.exp(-6*pos), .92),
                 bass=pair(.14*np.sin(2*np.pi*hz/6*pos)*np.exp(-4*pos)),
                 pad=pair(.06*np.sin(2*np.pi*220*t), 1.15),
                 drums=pair(.24*np.sin(2*np.pi*64*pos)*np.exp(-36*pos)),
                 hats=pair(.05*np.random.default_rng(3).normal(size=len(t))
                           * np.exp(-90*(pos % (beat/2))), .8),
                 residual=np.zeros((len(t), 2)))
    return sum(parts.values()), parts


class PortableGrade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.parts = ensemble()
        cls.y, cls.stems = ensemble(shift=.06)
        cls.pros = [ensemble(shift=v)[0] for v in (2, 3, 5)]
        cls.plan = dict(bpm=134., origin=.11, beats_per_bar=3,
                        sections=[dict(start=0, end=2, label="Opening"),
                                  dict(start=2, end=4, label="Answer")])
        cls.g = Grader(cls.source, cls.plan, cls.pros[:2])

    def assert_serial(self, report):
        json.dumps(report, allow_nan=False)
        self.assertEqual(set(report["totals"]), set(TARGETS))
        self.assertTrue(all(0 <= v <= 100 for v in report["totals"].values()))
        self.assertEqual(report["targetsMet"],
                         all(g["passed"] is True for g in report["gates"])
                         and all(report["totals"][k] >= limit for k, limit in TARGETS.items()))

    def test_full_two_reference_score(self):
        report = self.g.grade(self.y, self.stems)
        self.assert_serial(report)
        self.assertEqual(report["status"], "graded")
        self.assertEqual(set(report["scores"]), set(MAXIMA))
        self.assertTrue(all(sum(v.values()) == 100 for v in WEIGHTS.values()))
        self.assertEqual(report["diagnostics"]["referenceCount"], 2)
        self.assertEqual(report["diagnostics"]["sections"][1]["label"], "Answer")
        self.assertEqual(report["evidence"]["transitions"]["boundaries"], 1)
        self.assertEqual(report["evidence"]["energy"]["bars"], 4)
        self.assertTrue(all(0 <= v <= MAXIMA[k] for k, v in report["scores"].items()))
        self.assertGreater(report["totals"]["music"], 95)
        self.assertGreater(report["totals"]["feel"], 90)
        self.assertEqual(len(report["gates"]), 10)

    def test_three_refs_odd_meter_missing_roles(self):
        bpm = 167.2
        seconds = 2.3
        t = np.arange(round(seconds*common.SR))/common.SR
        lead = np.column_stack([.2*np.sin(2*np.pi*523*t)]*2)
        out = .99*lead + .004*np.sin(2*np.pi*1046*t[:, None])
        stems = {k: np.zeros_like(lead) for k in common.ALL}
        stems["lead"] = out
        g = Grader(lead, dict(bpm=bpm, origin=0, beats_per_bar=5), self.pros)
        report = g.grade(out, stems)
        self.assert_serial(report)
        self.assertEqual(report["status"], "graded")
        self.assertEqual(report["diagnostics"]["referenceCount"], 3)
        self.assertIn("transitions", report["inactive"])
        self.assertIn("bassCharacter", report["inactive"])
        self.assertIn("bass", report["inactive"])
        self.assertEqual(report["evidence"]["energy"]["bars"], 2)

    def test_section_beat_phase_and_independent_grids(self):
        initial = self.g.grade(self.y, self.stems, fast=True)
        section = self.g.grade_section(self.y, self.stems, 1, fast=True)
        self.assert_serial(section)
        self.assertEqual(section["diagnostics"]["section"]["label"], "Answer")
        self.assertAlmostEqual(section["diagnostics"]["origin"], (.11-2) % (180/134))
        other = Grader(self.source, dict(self.plan, bpm=83., origin=0., beats_per_bar=7), self.pros)
        changed = other.grade(self.y, self.stems, fast=True)
        self.assertNotEqual(initial["evidence"]["energy"]["bars"], changed["evidence"]["energy"]["bars"])
        self.assertEqual(initial, self.g.grade(self.y, self.stems, fast=True))
        with self.assertRaises(IndexError):
            self.g.grade_section(self.y, self.stems, -1)

    def test_pitch_and_rhythm_mutations(self):
        good = self.g.grade(self.y, self.stems, fast=True)
        wrong = self.g.grade(*ensemble(shift=6.5), fast=True)
        rushed = self.g.grade(*ensemble(bpm=178), fast=True)
        for r in (good, wrong, rushed):
            self.assert_serial(r)
            self.assertFalse(r["targetsMet"])
        self.assertGreater(good["scores"]["melody"], wrong["scores"]["melody"]+10)
        self.assertGreater(good["scores"]["groove"], rushed["scores"]["groove"]+3)
        self.assertGreater(good["totals"]["feel"], rushed["totals"]["feel"])

    def test_nonpassing_controls(self):
        for gain in (1., -.5, 0.):
            copy = self.g.grade(self.source*gain, {k: gain*v for k, v in self.parts.items()})
            self.assert_serial(copy)
            self.assertEqual(copy["status"], "ineligible")
        missing = dict(self.stems)
        missing.pop("pad")
        wrong = dict(self.stems, pad=np.zeros_like(self.y))
        for s in (missing, wrong):
            self.assertFalse(self.g.grade(self.y, s)["targetsMet"])
        self.assertFalse(self.g.grade(self.y[:-100], self.stems)["targetsMet"])
        for z in (self.source[:4800], np.zeros_like(self.source)):
            g = Grader(z, dict(self.plan, sections=[]), self.pros)
            self.assertFalse(g.grade(self.y[:len(z)], self.stems)["targetsMet"])

    def test_invalid_inputs(self):
        bad = self.y.copy()
        bad[0, 1] = np.nan
        with self.assertRaises(ValueError):
            self.g.grade(bad, self.stems)
        for pros in (self.pros[:1], self.pros+[self.y], [self.y, -.5*self.y]):
            with self.assertRaises(ValueError):
                Grader(self.source, self.plan, pros)
        for bad in (dict(bpm=0), dict(origin=-1.), dict(beats_per_bar=3.5),
                    dict(sections=[dict(label="Invalid", start=2, end=1)])):
            with self.assertRaises(ValueError):
                Grader(self.source, dict(self.plan, **bad), self.pros)

    def test_meter_linearity_and_oversampling(self):
        t = np.arange(common.SR)/common.SR
        y = np.column_stack([.65*np.cos(2*np.pi*12000*t+np.pi/4)]*2)
        a, b = meters(y), meters(y*.5)
        self.assertAlmostEqual(a["lufs"]-b["lufs"], 20*math.log10(2), places=5)
        self.assertGreater(a["truePeakDb"], common.db(abs(y).max())+1.)

    def test_slow_short_pickup(self):
        # One second at 35 BPM gives fewer than four quarter-beat cells.
        source, _ = ensemble(bpm=35, seconds=1., origin=1.3)
        y, parts = ensemble(bpm=35, seconds=1., origin=1.3, shift=.25)
        g = Grader(source, dict(bpm=35, origin=1.3, beats_per_bar=7), self.pros[:2])
        result = g.grade(y, parts, fast=True)
        self.assert_serial(result)
        self.assertIn("transitions", result["inactive"])
        self.assertIn("tempo", result["inactive"])


if __name__ == "__main__":
    unittest.main()
