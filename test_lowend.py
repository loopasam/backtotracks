"""Synthetic notes, dynamics and boundary checks. No project assets required."""
import unittest
import numpy as np
import lowend as lo

S = lo.SR
T = np.arange(round(1.73*S)+13)/S


def synth(start=.24, stop=.76, key=40, harmonic=.15):
    u = T-start
    p = 2*np.pi*440*2**((key-69)/12)*u
    env = np.clip(np.minimum(u, stop-T)/.008, 0., 1.)
    a = .22*env*(np.sin(p)+harmonic*np.sin(2*p))
    return np.column_stack((a, .8*a))


def session(bass, key=40, bpm=112, drums=None):
    parts = {k: np.zeros_like(bass) for k in ('lead','pad','hats','bass','drums','residual')}
    parts['bass'] = bass
    notes = {'bass': [dict(start=.24, duration=.52, key=key, velocity=.8)]}
    if drums is not None:
        parts['drums'] = drums
        notes['drums'] = [dict(start=.38, duration=.09, key=36, velocity=.6)]
    return parts, dict(bpm=bpm, notes=notes)


def bounds(audio):
    idx = np.flatnonzero(abs(audio[:, 0]) > .075)
    return idx[0]/S, idx[-1]/S


def tone(audio, key):
    hz = 440*2**((key-69)/12)
    t = (T > .35) & (T < .68)
    return abs(np.mean(audio[t, 0]*np.exp(2j*np.pi*T[t]*hz)))


def power(audio, a, b):
    return np.mean(audio[(T > a) & (T < b)]**2)


class BassTests(unittest.TestCase):
    def test_late_and_early(self):
        for error, bpm, key in ((-.06, 83, 35), (.07, 137, 42)):
            with self.subTest(error=error):
                target = synth(key=key)
                parts, plan = session(synth(.24+error, .76+error, key), key, bpm)
                out = lo.process(parts, target, plan)
                self.assertEqual(set(out), set(parts))
                self.assertEqual(out['bass'].shape, target.shape)
                np.testing.assert_allclose(bounds(out['bass']), bounds(target), atol=.015)
                for name in set(parts)-{'bass'}:
                    np.testing.assert_array_equal(out[name], parts[name])

    def test_trim_and_extend(self):
        for end in (.68, .84):
            parts, plan = session(synth(stop=end))
            out = lo.process(parts, synth(), plan)['bass']
            self.assertLess(abs(bounds(out)[1]-.76), .023)
            self.assertGreater(power(out, .70, .735), .011)
            self.assertLess(power(out, .80, .84), .001)

    def test_ambiguous_octaves(self):
        for wrong in (28, 52):
            parts, plan = session(synth(key=wrong), key=40)
            out = lo.process(parts, synth(), plan)['bass']
            self.assertGreater(tone(out, 40), 2.*tone(out, wrong))
            self.assertTrue(np.isfinite(out).all())

    def test_changed_harmonic_warmth(self):
        parts, plan = session(synth(harmonic=.45))
        before = tone(parts['bass'], 52)
        dark = lo.process(parts, synth(harmonic=.06), plan)['bass']
        bright = lo.process(parts, synth(harmonic=.95), plan)['bass']
        self.assertLess(tone(dark, 52), .8*before)
        self.assertGreater(tone(bright, 52), 1.18*before)
        self.assertAlmostEqual(tone(dark, 40), tone(bright, 40), delta=.004)

    def test_kick_pocket(self):
        kick = synth(.38, .455, 34, .08)
        parts, plan = session(synth(), drums=kick*.44)
        goal = synth()+2.*kick
        out = lo.process(parts, goal, plan)
        self.assertGreater(power(out['drums'], .38, .45), power(parts['drums'], .38, .45))
        self.assertLess(power(out['bass'], .40, .43), power(parts['bass'], .40, .43))
        np.testing.assert_allclose(out['bass'][30000:], parts['bass'][30000:], atol=1.e-8)
        np.testing.assert_array_equal(parts['drums'], kick*.44)

    def test_polarity_and_gain(self):
        parts, plan = session(synth(.28, .77), drums=synth(.38, .455, 31))
        target = synth(key=40, harmonic=.62)+2*synth(.38, .455, 31)
        out = lo.process(parts, target, plan)
        inverted = lo.process(parts, -.323*target, plan)
        for role in parts:
            np.testing.assert_array_equal(out[role], inverted[role])
            self.assertFalse(np.shares_memory(parts[role], out[role]))

    def test_strong_kick_and_non_kick(self):
        kick = synth(.38, .455, 34)
        parts, plan = session(synth(), drums=kick*2.5)
        plan['notes']['bass'] = []
        target = synth()+.5*kick
        out = lo.process(parts, target, plan)
        self.assertLess(power(out['drums'], .38, .45), power(parts['drums'], .38, .45))
        plan['notes']['drums'][0]['key'] = 38
        untouched = lo.process(parts, target, plan)
        np.testing.assert_array_equal(untouched['drums'], parts['drums'])

    def test_adjacent_notes_and_noop(self):
        line = synth()+synth(.76, 1.2, 44)
        parts, plan = session(line)
        plan['notes']['bass'].append(dict(key=44, start=.76, duration=.44))
        np.testing.assert_allclose(lo.process(parts, line, plan)['bass'], line)
        changed = lo.process(parts, synth(.31)+synth(.76, 1.2, 44), plan)['bass']
        np.testing.assert_allclose(changed[round(.78*S):], line[round(.78*S):])
        self.assertLess(np.max(abs(np.diff(changed[:, 0]))), .015)

    def test_silence_bypass_and_alignment(self):
        parts, plan = session(synth())
        for source, amount in ((synth(.30), 0.), (np.zeros_like(T[:, None]).repeat(2,1), 1.)):
            out = lo.process(parts, source, plan, amount)
            np.testing.assert_array_equal(out['bass'], parts['bass'])
        silent, _ = session(np.zeros_like(synth()))
        self.assertFalse(lo.process(silent, synth(), plan)['bass'].any())
        with self.assertRaises(ValueError):
            lo.process(parts, synth()[:-1], plan)
        a = synth()
        a[21, 0] = np.nan
        with self.assertRaises(ValueError):
            lo.process(parts, a, plan)


if __name__ == '__main__':
    unittest.main()
