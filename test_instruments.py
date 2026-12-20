"""Synthetic fixtures only. Set WAVELENGTH_EXE to enable native integration tests."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import numpy as np

if __package__:
    from . import instruments as sound
else:
    import instruments as sound

SR = 48000
WL = os.environ.get("WAVELENGTH_EXE") or shutil.which("wavelength")


def event(at, duration, key, velocity=.82):
    return dict(start=at, duration=duration, key=key, velocity=velocity)


def fixture(tempo, meter, frames, bright=False):
    """An unfamiliar line with an anacrusis, a sustained triad and dry percussion."""
    origin = .137
    beat = 60./tempo
    notes = {k: [] for k in sound.ROLES}
    x = np.zeros((frames, 2))
    rng = np.random.default_rng(601)
    for k, key in enumerate((73, 70, 75, 80, 78)):
        start = origin+k*beat*.77
        size = .59*beat
        if start+size > frames/SR:
            break
        notes["lead"].append(event(start, size, key, .65+.025*k))
        t = np.arange(round(size*SR))/SR
        phase = 440*2**((key-69)/12)*2*np.pi*t
        if bright:
            v = sum(np.sin(phase*j)/j for j in range(1, 9))*np.exp(-t/.109)
        else:
            v = np.sin(phase)*(1-np.exp(-t/.021))
        first = round(start*SR)
        x[first:first+len(v)] += v[:,None]*np.array([.24, .22])
    for k in (54, 58, 61):
        notes["pad"].append(event(origin+.034, 1.21*beat, k, .42))
    notes["bass"] = [event(origin+.041, beat*1.1, 30, .78)]
    notes["drums"] = [event(origin, .103, 36), event(origin+beat, .108, 38)]
    notes["hats"] = [event(.018, .039, 42, .5), event(origin+beat*.5, .087, 44, .7)]
    for name in ("drums", "hats"):
        for ev in notes[name]:
            t = np.arange(7000)/SR
            if ev["key"] == 36:
                hit = .25*np.sin(2*np.pi*(61*t+.76*(1-np.exp(-t/.008))))*np.exp(-t/.06)
            else:
                hit = rng.normal(size=len(t))*.04*np.exp(-t/.028)
            i = round(SR*ev["start"])
            x[i:i+len(t)] += hit[:,None]
    return x, dict(bpm=tempo, beats_per_bar=meter, origin=origin, notes=notes)


class Search(unittest.TestCase):
    def test_tone_and_decay_affect_choice(self):
        selected = []
        for bright in (False, True):
            x, plan = fixture(117.4, 3, 117373, bright)
            rows = plan["notes"]["lead"]
            evidence = sound._observe_tone(x/sound._rms(x), rows, "lead", rows)
            voice = sound._pick_tone("lead", evidence, None)
            self.assertGreaterEqual(evidence["observations"], 4)
            self.assertGreater(voice["trials"], len(sound.LIBRARY["lead"]))
            self.assertEqual(voice["loss"], min(voice["alternatives"].values()))
            selected.append(voice)
        self.assertNotEqual(selected[0]["name"], selected[1]["name"])
        self.assertLess(selected[0]["partialsDb"][0], selected[1]["partialsDb"][0]-8)
        forced = sound._pick_tone("lead", evidence, "glass mallet")
        self.assertEqual(forced["name"], "glass mallet")

    def test_duplicates_trimmed_before_sampler_and_midi(self):
        x, plan = fixture(83.25, 3, 174969)
        plan["notes"]["lead"] = [
            event(.1, .62, 82, .4), event(.1, .17, 82, .7),
            event(.13, .3, 78), event(.31, .4, 82)]
        saved = deepcopy(plan)
        _, _, _, notes, _ = sound._clean(x, plan, {})
        self.assertEqual(plan, saved)
        self.assertEqual([e["key"] for e in notes["lead"]], [82, 78, 82])
        self.assertAlmostEqual(notes["lead"][0]["velocity"], .7)
        self.assertAlmostEqual(notes["lead"][0]["duration"], .21)

    def test_holdout_mutation_cannot_change_search_input(self):
        x, plan = fixture(134.8, 7, 117373, True)
        edits = [dict(start=.775, end=1.565, holdout=True)]
        a, b = round(.775*SR), round(1.565*SR)
        y = x.copy()
        y[a:b] = np.random.default_rng(213).normal(size=(b-a, 2))
        before = sound._training(x, plan["notes"], edits)
        after = sound._training(y, plan["notes"], edits)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertEqual(before[1:], after[1:])
        self.assertFalse(before[0][a:b].any())
        self.assertEqual(before[-1], len(x)-(b-a))
        self.assertTrue(all(not a <= round(n["start"]*SR) < b
                            for rows in before[1].values() for n in rows))

    def test_bad_inputs_fail_before_launch(self):
        x, plan = fixture(107, 4, 121177)
        for change in (dict(key=-1), dict(velocity=2), dict(start=-.01), dict(duration=0)):
            invalid = deepcopy(plan)
            invalid["notes"]["bass"][0].update(change)
            with self.assertRaises(ValueError):
                sound._clean(x, invalid, {})
        with self.assertRaises(ValueError):
            sound._clean(x, plan, {"voices": {"lead": "unknown"}})
        with self.assertRaises(ValueError):
            sound._clean(x[:, 0], plan, {})
        with self.assertRaises(ValueError):
            sound._training(x, plan["notes"], [dict(start=0, end=len(x)/SR, holdout=True)])
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            sound._clean(x, plan, {})

    def test_generated_samples_are_bounded_reproducible_and_pitched(self):
        x, plan = fixture(112., 3, 126977, True)
        notes = plan["notes"]["lead"]
        analysis = sound._observe_tone(x/sound._rms(x), notes, "lead", notes)
        patch = sound._pick_tone("lead", analysis, "wire pluck")
        def strike(soft):
            return sound._voice(patch, 69, .8, soft, np.random.default_rng(123))
        hard, soft = strike(False), strike(True)
        np.testing.assert_array_equal(hard, strike(False))
        self.assertLess(np.abs(hard).max(), .9)
        self.assertFalse(np.allclose(hard, soft))
        spec = abs(np.fft.rfft(hard[:, 0], SR))
        self.assertLessEqual(abs(spec.argmax()-440), 2)

    def test_percussion_responds_to_membrane_strike_descriptor(self):
        t = np.arange(SR)/SR
        settings = []
        for hz, decay, hardness in ((43., .18, .05), (80., .052, .85)):
            # A struck membrane has a pitch sweep, upper modes and brief
            # beater noise. The two fixtures vary both tone and decay.
            wavelet = ((np.sin(2*np.pi*(t*hz+1.-np.exp(-t/.023))) +
                        hardness*np.sin(4*np.pi*hz*t))*np.exp(-t/decay)
                       + hardness*np.random.default_rng(126).normal(size=len(t))*np.exp(-t/.008))
            x = np.repeat(wavelet[:,None], 2, axis=1)
            cfg, measured, _ = sound._pick_drum("kick", x, [event(0., .1, 36)], None, 420)
            self.assertGreater(measured["strength"], 0.)
            self.assertGreater(cfg["trials"], 10)
            settings.append((cfg["frequencyHz"],cfg["decay"]))
        self.assertNotEqual(*settings)

    def test_sine_bursts_have_distinct_contours_within_a_shared_low_band(self):
        # Close sub-band fits may choose one kit voice, especially without a
        # click or upper modes. Keep the distinction in the decay measurements.
        levels = []
        for hz, decay in ((43., .18), (79., .052)):
            t = np.arange(SR)/SR
            x = np.sin(2*np.pi*hz*t)*np.exp(-t/decay)
            p = sound._pulse(np.repeat(x[:,None], 2, axis=1))
            _, _, shape = sound._hit_stats(p, "kick")
            levels.append(shape[-1])
        self.assertGreater(levels[0]-levels[1], 8.)


@unittest.skipUnless(WL, "Set WAVELENGTH_EXE to test the native sampler and MIDI export")
class Native(unittest.TestCase):
    def _verify(self, path, x, plan, rendered):
        metadata = json.loads((path/"choices.json").read_text("utf8"))
        project = json.loads((path/"job.json").read_text("utf8"))
        self.assertEqual(project["tempo"], plan["bpm"])
        self.assertEqual(project["timeSignature"], [plan["beats_per_bar"],4])
        self.assertEqual(metadata["frames"], len(x))
        self.assertEqual(set(rendered), {*sound.ROLES, "residual"})
        self.assertLess(sound._rms(rendered["residual"]), 1.e-6)
        actual = sound._wav(path/"render"/"mix.wav", len(x))
        np.testing.assert_allclose(sum(rendered.values()), actual, rtol=0, atol=1.e-14)
        self.assertEqual((path/"Song.mid").read_bytes()[:4], b"MThd")
        self.assertEqual(struct.unpack_from(">H", (path/"Song.mid").read_bytes(), 8)[0], 1)
        self.assertTrue((path/"render"/"mix-24bit.wav").is_file())
        for role in sound.ROLES:
            v = rendered[role]
            self.assertEqual(v.shape, x.shape)
            self.assertEqual(v.dtype, np.float64)
            self.assertTrue(np.isfinite(v).all())
            if plan["notes"][role]:
                self.assertGreater(sound._rms(v), 1.e-6, role)
            else:
                self.assertFalse(v.any(), role)
        for track in project["tracks"]:
            self.assertEqual(track["plugin"], "builtin:sampler")
            self.assertEqual(track["sampler"]["retrigger"], "cut")
            for name in [track["sampler"].get("sfz"), *track["sampler"].get("kit", {}).values()]:
                if name:
                    self.assertFalse(Path(name).is_absolute())
                    self.assertTrue((path/name).is_file())
        return metadata

    def test_fractional_tempo_with_pickup_and_odd_frame_count(self):
        x, plan = fixture(146.391, 5, 129697, True)
        saved = x.copy()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"test with spaces"
            z = sound.render(path, x, plan, WL)
            info = self._verify(path, x, plan, z)
            np.testing.assert_array_equal(x, saved)
            onset = round(plan["origin"]*SR)
            self.assertLess(np.max(abs(z["lead"][:onset-3])), 1.e-7)
            self.assertGreater(np.max(abs(z["lead"][onset:onset+960])), .003)
            self.assertEqual(info["capture"]["noteCount"], sum(map(len, plan["notes"].values())))
            with self.assertRaises(FileExistsError):
                sound.render(path, x, plan, WL)

    def test_reserved_audio_and_source_polarity_do_not_enter_mix(self):
        x, plan = fixture(88.5, 3, 173173)
        plan["notes"]["pad"] = []
        plan["sections"] = [dict(start=1.45, end=len(x)/SR, holdout=True)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            opts = dict(seed=324, voices={"lead": "felt keys"}, gains={"hats": -19.})
            first = sound.render(folder/"a", x, plan, WL, opts)
            a = self._verify(folder/"a", x, plan, first)
            y = -.5*x
            y[round(1.45*SR):] = .42
            second = sound.render(folder/"b", y, plan, WL, opts)
            b = self._verify(folder/"b", y, plan, second)
            self.assertEqual(a["choices"], b["choices"])
            self.assertEqual(a["gains"], b["gains"])
            self.assertEqual(a["trainingFrames"], round(1.45*SR))
            self.assertEqual(a["choices"]["lead"]["name"], "felt keys")
            for role in sound.ROLES:
                np.testing.assert_array_equal(first[role], second[role])


if __name__ == "__main__":
    unittest.main()
