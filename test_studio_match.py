"""Analytical tone and percussion tests for the studio audition metric."""
import json
import unittest

import numpy as np

from studio_match import compare, SR, WEIGHTS


def event(hz=55., start=.05, tau=.15, length=.65, phase=0.):
    t = np.arange(round(length*SR))/SR-start
    u = np.maximum(t, 0.)
    x = np.sin(2*np.pi*hz*u+phase)*np.exp(-u/tau)*(t >= 0.)
    return np.column_stack((x*.45, x*.38))


def note(key=33, beat=.1, dur=.8):
    return dict(key=key, beat=beat, dur=dur, vel=.8)


class MatchTests(unittest.TestCase):
    def test_exact_ignores_level_inversion_channel_order(self):
        original = event()+.24*event(165.)
        guide_copy = original.copy()
        rendered = -original[:, ::-1].copy()*.01
        rendered_copy = rendered.copy()
        for role in WEIGHTS:
            with self.subTest(role=role):
                report = compare(role, original, rendered, [note()], 120)
                self.assertEqual(report['loss'], 0.)
                self.assertAlmostEqual(report['gainDb'], 40.)
                json.dumps(report, allow_nan=False)
        np.testing.assert_array_equal(original, guide_copy)
        np.testing.assert_array_equal(rendered, rendered_copy)

    def test_gain_changes_fader_only(self):
        a, b = event(), event(58., tau=.091)
        a1 = compare('bass', a, b, [note()], 120)
        a2 = compare('bass', .6*a, 2.4*b, [note()], 120)
        self.assertEqual(a1['loss'], a2['loss'])
        self.assertEqual(a1['metrics'], a2['metrics'])
        self.assertAlmostEqual(a1['gainDb']-a2['gainDb'], 20*np.log10(4), places=4)

    def test_bass_is_octave_and_tuning_sensitive(self):
        for key in (29, 33, 41, 50):
            f = 440 * 2**((key-69)/12.)
            source = event(f)
            def measure(ratio):
                return compare('bass', source, event(f*ratio), [note(key)], 120)
            series = [measure(r) for r in (1.001, 2**(1/12), 2.)]
            self.assertLess(series[0]['metrics']['pitch'], .04)
            self.assertGreater(series[1]['metrics']['pitch'], .60)
            self.assertGreater(series[2]['metrics']['pitch'], .95)
            self.assertLess(series[0]['loss'], series[1]['loss'])
            self.assertLess(series[1]['loss'], series[2]['loss'])
            self.assertGreater(measure(.5)['loss'], .45)

    def test_note_order_with_matching_global_spectrum(self):
        first, second = event(55., length=.5), event(82.41, length=.5)
        guide, swapped = np.vstack((first, second)), np.vstack((second, first))
        notes = [note(40, 1.1), note(33, .1)]
        a = compare('bass', guide, swapped, notes, 120)['metrics']
        self.assertLess(a['spectrum'], .01)
        self.assertGreater(a['pitch'], .95)

    def test_relative_harmonic_content(self):
        plain = event(440.)
        bright = plain+.7*event(880.)+.6*event(1320.)
        for role in ('lead', 'pad'):
            rep = compare(role, bright, plain, [note(69)], 120)
            self.assertLess(rep['metrics']['pitch'], .03)
            self.assertGreater(rep['metrics']['harmonics'], .35)
            self.assertGreater(rep['metrics']['spectrum'], .35)

    def test_side_only_stereo(self):
        plain = event(220.)[:, :1]*[1., 1.]
        wide = plain*[1., -1.]
        result = compare('pad', plain, wide, [note(57)], 120)
        self.assertEqual(result['metrics']['width'], 1.)
        self.assertEqual(result['metrics']['spectrum'], 0.)

    def test_irregular_kick_tails(self):
        def kicks(tau):
            return sum(event(63., s, tau, length=1.54) for s in (.075, .445, 1.04))
        notes = [note(36, pos*1.5, .12) for pos in (1.04, .075, .445)]
        short, similar, long = kicks(.06), kicks(.07), kicks(.26)
        close = compare('kick', short, similar, notes, 90)
        bad = compare('kick', short, long, notes, 90)
        self.assertLess(close['loss'], bad['loss'])
        self.assertGreater(bad['metrics']['bassTailMs'], 130.)
        self.assertGreater(bad['metrics']['decayMs'], 130.)

    def test_timing_errors_on_pickups(self):
        for role in ('snare', 'hats'):
            x = event(6100., .2, .033)
            late = event(6100., .27, .033)
            rep = compare(role, x, late, [note(42, .25)], 75)
            self.assertAlmostEqual(rep['metrics']['attackMs'], 70., delta=5.)
            self.assertGreater(rep['metrics']['envelope'], .68)

    def test_sparse_short_or_polyphonic_events(self):
        notes = [note(56, -.2), note(62), note(71), note(70, 1.3), note(59, 200)]
        a, b = event(415., length=.6181), event(494., length=.6181)
        for events in (notes, [], [note(60, .2, .001)]):
            rep = compare('pad', a, b, events, 127.5)
            json.dumps(rep, allow_nan=False)
            self.assertTrue(0 < rep['loss'] <= 1)
        baseline = compare('lead', a, a, [], 127.5)
        self.assertNotIn('pitch', baseline['metrics'])
        self.assertEqual(baseline['loss'], 0.)

    def test_invalid_cases(self):
        x = event()
        for y in (x[:, 0], x[:-1], x[:6], x*0, np.ones_like(x),
                  np.full_like(x, np.inf), np.full_like(x, np.nan)):
            for a, b in ((x, y), (y, x)):
                with self.assertRaises(ValueError):
                    compare('lead', a, b, [], 127)
        for role, notes, bpm in [('banjo', [], 120), ('kick', [None], 120),
                                 ('bass', [note(131)], 120), ('bass', [note(40, 0, -1)], 120),
                                 ('bass', [note(40, np.nan)], 120), ('bass', [], 0),
                                 ('bass', [], np.nan), ('kick', [], '120')]:
            with self.assertRaises(ValueError):
                compare(role, x, x, notes, bpm)


if __name__ == '__main__':
    unittest.main()
