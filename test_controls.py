"""Small deterministic in-memory tests for source-conditioned mix controls."""
import unittest

import common
import controllers as ctl
import mix
import numpy as np


SR = common.SR
PLAN = dict(bpm=127.5, origin=.081, beats_per_bar=3, notes={})
REF = dict(span=4., bands=[[-21., -16., -13., -12., -18., -17., -24.],
                           [-16., -12., -10., -11., -15., -14., -21.]],
           bass=[-5., -3.])


def tones(n=28139):
    """A partial final cell and a pickup shorter than the EQ window."""
    t = np.arange(n)/SR
    parts = {k: np.zeros((n, 2)) for k in common.ALL}
    pulse = (t-.081) % .235
    lead = (.14*np.sin(2*np.pi*440*t)+.04*np.cos(2*np.pi*880*t))*np.exp(-4*pulse)
    parts["lead"][:] = lead[:, None]*[1., .95]
    parts["pad"][:] = .032*np.sin(2*np.pi*t[:, None]*[330., 330.7])
    parts["bass"][:] = .069*np.sin(2*np.pi*88*t[:, None])
    parts["drums"][:] = (.12*np.sin(2*np.pi*65*pulse)*np.exp(-42*pulse))[:, None]
    parts["hats"][:] = (.012*np.cos(2*np.pi*8110*t)*np.exp(-91*pulse))[:, None]
    # The reference has a different pitch mix, lateral energy and dynamic arc.
    side = .06*np.cos(2*np.pi*220*t)
    guide = (.11*np.sin(2*np.pi*440*t)+.08*np.sin(2*np.pi*130*t))[:, None]
    guide = (guide+side[:, None]*[1., -1.])*(.35+.65*t[:, None]/t[-1])
    return parts, guide


class Equalization(unittest.TestCase):
    def test_unity_and_dc_across_partial_overlap_blocks(self):
        rng = np.random.default_rng(117)
        for n in (1, 2399, 2400, 2401, 4800, 33*2400+13):
            with self.subTest(frames=n):
                v = rng.normal(size=(n, 2))*.08 + [.03, -.02]
                original = v.copy()
                y = ctl.eq(v, [0], np.zeros((1, 7)))
                self.assertEqual(v.shape, y.shape)
                np.testing.assert_allclose(y, v, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(v, original)

    def test_dynamic_linked_gain_preserves_stereo(self):
        v = np.tile([.11, -.06], (48071, 1))
        levels = np.repeat(np.array([[3.], [3.], [-6.], [-6.]]), 7, axis=1)
        y = ctl.eq(v, [0, 14400, 28800, 48000], levels)
        np.testing.assert_allclose(y[:11000], v[:11000]*common.gain(3.), atol=1e-12)
        np.testing.assert_allclose(y[-11000:], v[-11000:]*common.gain(-6.), atol=1e-12)
        np.testing.assert_allclose(y[:, 0]*.06 + y[:, 1]*.11, 0., atol=1e-12)
        self.assertLess(np.max(np.abs(np.diff(y[:, 0]))), .0001)

    def test_frequency_selectivity(self):
        t = np.arange(SR)/SR
        v = np.column_stack([np.sin(2*np.pi*80*t), np.sin(2*np.pi*800*t)])
        levels = np.zeros((1, 7))
        levels[0, 3] = -6.
        out = ctl.eq(v, [0], levels)
        ratios = np.std(out[4800:-4800], axis=0)/np.std(v[4800:-4800], axis=0)
        np.testing.assert_allclose(ratios, [1., common.gain(-6.)], atol=1e-7)

    def test_grid_and_descriptor_boundaries(self):
        v, guide = tones()
        edges = ctl.cuts(len(guide), PLAN["origin"], 15/PLAN["bpm"])
        self.assertEqual((edges[0], edges[-1]), (0, len(guide)))
        self.assertTrue(np.all(np.diff(edges) > 0))
        self.assertEqual(edges[1], round(PLAN["origin"]*SR))
        u = np.r_[0, 1, 2, len(guide)-1, len(guide)]
        np.testing.assert_allclose(ctl.powers(guide, u),
                                   [np.mean(guide[i:j]**2) for i,j in zip(u,u[1:])])
        p = ctl.profile(guide, u)
        self.assertEqual(p.shape, (4, 7))
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_allclose(ctl.profile(-guide[:, ::-1], u), p, atol=1e-12)
        np.testing.assert_array_equal(ctl.profile(v["residual"], u), 0.)

    def test_bounded_spectral_goals(self):
        current = np.array([-50., -3., -8., -12., -16., -18., -40.])
        saved = current.copy()
        np.testing.assert_array_equal(ctl.band_goal(current, REF, 0), current)
        goal = ctl.band_goal(current, REF, 1.)
        self.assertGreater(goal[0], current[0])
        self.assertLess(goal[1], current[1])
        self.assertLessEqual(np.max(abs(goal-current)), 17.)
        np.testing.assert_array_equal(current, saved)


class Dynamics(unittest.TestCase):
    def test_eq_defaults_and_unknown_control(self):
        x, guide = tones()
        default = ctl.correct(x, guide, PLAN, REF, dict(eq=.8))
        explicit = ctl.correct(x, guide, PLAN, REF, dict(eq=.8, color=1., shape=1.))
        for k in x:
            np.testing.assert_array_equal(default[k], explicit[k])
        with self.assertRaises(ValueError):
            ctl.correct(x, guide, PLAN, REF, dict(equ=.8))

    def test_invalid_grid_and_stem_set(self):
        x, guide = tones()
        for bad in (dict(bpm=0), dict(bpm=-1), dict(bpm=np.inf), dict(bpm=np.nan),
                    dict(origin=np.nan), dict(origin=-np.inf), dict(beats_per_bar=3.3),
                    dict(beats_per_bar=1), dict(beats_per_bar=13), dict(beats_per_bar=True)):
            with self.subTest(plan=bad), self.assertRaises(ValueError):
                ctl.correct(x, guide, dict(PLAN, **bad), REF, dict(feel=.7))
        missing = dict(x)
        missing.pop("pad")
        for bad in (missing, dict(x, extra=x["hats"])):
            with self.assertRaises(ValueError):
                ctl.correct(bad, guide, PLAN, REF, {})

    def test_silence_bypass_and_rejection(self):
        parts, guide = tones()
        out = ctl.correct(parts, guide, PLAN, REF, {})
        for role in parts:
            np.testing.assert_array_equal(parts[role], out[role])
        silent = {k: 0*v for k, v in parts.items()}
        for x, t in ((parts, guide*0), (silent, guide), (parts, guide[:-1]),
                     (dict(parts, lead=parts["lead"][:-1]), guide)):
            with self.assertRaises(ValueError):
                ctl.correct(x, t, PLAN, REF, {})
        for value in (-.1, 1.501, True, np.nan, np.inf, "1"):
            with self.assertRaises(ValueError):
                ctl.correct(parts, guide, PLAN, REF, dict(feel=value))
        bad = guide.copy()
        bad[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            ctl.correct(parts, bad, PLAN, REF, dict(feel=1.))

    def test_source_polarity_and_native_polarity(self):
        parts, guide = tones()
        saved = {k: v.copy() for k,v in parts.items()}
        reference = guide.copy()
        settings = dict(eq=.75, shape=.5, color=.3, feel=.6, width=.4,
                        room=.4, partials=.65, hits=.55, restraint=1.)
        a = ctl.correct(parts, guide, PLAN, REF, settings)
        b = ctl.correct(parts, -guide, PLAN, REF, settings)
        c = ctl.correct({k:-v for k,v in parts.items()}, guide, PLAN, REF, settings)
        for role in common.ALL:
            self.assertTrue(np.isfinite(a[role]).all())
            np.testing.assert_allclose(a[role], b[role], rtol=0., atol=2e-11)
            np.testing.assert_allclose(a[role], -c[role], rtol=0., atol=2e-11)
            np.testing.assert_array_equal(parts[role], saved[role])
        np.testing.assert_array_equal(guide, reference)
        self.assertGreater(common.rms(a["lead"]-parts["lead"]), .001)

    def test_expression_follows_local_level_and_width(self):
        x, _ = tones(24000)
        mono = np.full(24000, .15)
        side = .005*np.sin(2*np.pi*300*np.arange(24000)/SR)
        v = np.column_stack([mono+side, mono-side])
        x = {k: v if k=="lead" else np.zeros_like(v) for k in x}
        target = v.copy()
        target[:12000] *= .35
        idx = np.array([0, 12000, 24000])
        y = ctl.expression(x, target, idx, dict(feel=1., width=0.))["lead"]
        self.assertAlmostEqual(common.rms(y[:5500])/common.rms(y[-5500:]), .35, places=6)
        wide = np.column_stack([mono+4*side, mono-4*side])
        z = ctl.expression(x, wide, idx, dict(feel=0., width=1.))["lead"]
        np.testing.assert_allclose(z.mean(1), mono, atol=1e-14)
        self.assertGreater(common.rms(z[:,0]-z[:,1]), 1.8*common.rms(v[:,0]-v[:,1]))

    def test_return_is_bounded_and_uses_played_voices(self):
        parts, guide = tones()
        parts["residual"] = 8*parts["lead"]
        z = ctl.correct(parts, guide, PLAN, REF, dict(restraint=1.))
        direct = sum(z[k] for k in common.ROLES)
        self.assertAlmostEqual(common.rms(z["residual"])/common.rms(direct), .225, places=10)
        dry = {k:np.zeros_like(guide) for k in common.ALL}
        dry["bass"] = parts["bass"]
        # No signal on a sending bus, even though the guide is wide.
        silent = ctl.space(dry, guide, .45, 1.)["residual"]
        np.testing.assert_array_equal(silent, 0.)
        dry["lead"] = parts["lead"]
        wet = ctl.space(dry, guide, .45, 1.)
        self.assertGreater(common.rms(wet["residual"]), .0001)
        np.testing.assert_array_equal(wet["bass"], dry["bass"])

    def test_role_faders_skip_silent_parts(self):
        parts, _ = tones()
        target = dict(parts, lead=parts["lead"]*1.8, pad=parts["pad"]*.4)
        parts["hats"] = np.zeros_like(parts["hats"])
        changed = ctl.correct(parts, sum(target.values()), PLAN, REF, dict(roles=.8), parts=target)
        self.assertGreater(common.rms(changed["lead"]), common.rms(parts["lead"]))
        self.assertLess(common.rms(changed["pad"]), common.rms(parts["pad"]))
        np.testing.assert_array_equal(changed["hats"], 0.)


class Master(unittest.TestCase):
    def test_independent_reference_goals(self):
        v, ref = tones()
        g = mix.goal([sum(v.values()), ref], PLAN)
        self.assertAlmostEqual(g["span"], 4*3*60/127.5)
        self.assertEqual(np.shape(g["bands"]), (2, 7))
        self.assertTrue(-21 <= g["targetLufs"] <= -12.75)
        self.assertAlmostEqual(g["targetLufs"], np.clip(np.median(g["loudness"])-.65,-21,-12.75))

    def test_master_linked_gain_and_peak_caps(self):
        parts, _ = tones()
        # An isolated clip hidden by cancellation must also be limited.
        parts["lead"][0] = [1.56, -.37]
        parts["pad"][0] = [-1.35, .41]
        parts["drums"][-1] = [1.78, .21]
        original = {k:v.copy() for k,v in parts.items()}
        out = mix.master(parts, -12.)
        peak = max(abs(v).max() for v in out.values())
        self.assertLessEqual(peak, .996+1e-10)
        self.assertLessEqual(abs(sum(out.values())).max(), common.gain(-1.65)+1e-10)
        scale = np.full(len(parts["lead"]), np.nan)
        for k, v in parts.items():
            np.testing.assert_array_equal(v, original[k])
            i, ch = np.nonzero(abs(v)>1e-6)
            scale[i] = out[k][i,ch]/v[i,ch]
        self.assertTrue(np.all(scale>0))
        for k,v in parts.items():
            np.testing.assert_allclose(out[k], scale[:,None]*v, rtol=0, atol=1e-12)

    def test_master_target_without_limiter_and_silent_rejection(self):
        x, _ = tones()
        z = mix.master(x, -24.)
        self.assertAlmostEqual(mix.meters(sum(z.values()))["lufs"], -24., places=5)
        with self.assertRaises(ValueError):
            mix.master({k:v*0. for k,v in x.items()}, -18.)
        for invalid in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                mix.master(x, invalid)


if __name__ == "__main__":
    unittest.main()
