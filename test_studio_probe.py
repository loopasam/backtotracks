"""The isolated studio probe uses transient, synthetic MIDI and audio fixtures only."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common import SR, write
import studio_probe as probe


WL = os.getenv("WAVELENGTH_EXE") or shutil.which("wavelength")


def tone(name):
    return dict(name=name, plugin="builtin:synth", preset="BA Sub",
                notes=[dict(key=40, beat=0, dur=1, vel=.85)])


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scratch = self.root/"user scratch"
        self.scratch.mkdir()
        self.marker = self.scratch/"keep.txt"
        self.marker.write_text("keep", encoding="utf8")

    def tearDown(self):
        self.assertEqual(list(self.scratch.iterdir()), [self.marker])
        self.assertEqual(self.marker.read_text(encoding="utf8"), "keep")


class Contracts(Fixture):
    def test_invalid_requests_do_not_launch(self):
        with patch.object(subprocess, "run") as call:
            for bpm, duration in [(float("nan"), 1.), (130, .0), (95, 40.1),
                                  (150, float("inf")), (0, 1)]:
                with self.assertRaises(ValueError):
                    probe.audition(self.marker, self.scratch, bpm, duration, [tone("a")])
            for tracks in [[{}], [tone("../bad")], [tone("a"), tone("a")]]:
                with self.assertRaises(ValueError):
                    probe.audition(self.marker, self.scratch, 120, 1., tracks)
            self.assertEqual(probe.audition(self.marker, self.scratch, 120, 1., []), ({}, {}, {}))
            with self.assertRaises(FileNotFoundError):
                probe.audition(self.root/"absent", self.scratch, 120, 1., [tone("a")])
            call.assert_not_called()

    def test_profile_isolation(self):
        overrides = dict(WAVELENGTH_VST3_PATH="plugin root", WAVELENGTH_SAMPLES_PATH="sounds",
                         WAVELENGTH_DEFAULTS="do not load", WAVELENGTH_SOUNDS="other")
        with patch.dict(os.environ, overrides):
            env = probe._environment(self.scratch)
            self.assertEqual(env["WAVELENGTH_SAMPLES_PATH"], overrides["WAVELENGTH_SAMPLES_PATH"])
            self.assertIn(overrides["WAVELENGTH_VST3_PATH"], env["WAVELENGTH_VST3_PATH"].split(os.pathsep))
            self.assertNotIn("WAVELENGTH_DEFAULTS", env)
            self.assertNotIn("WAVELENGTH_SOUNDS", env)
            self.assertEqual(os.getenv("WAVELENGTH_SOUNDS"), overrides["WAVELENGTH_SOUNDS"])
            for key in ("LOCALAPPDATA", "APPDATA", "TMPDIR", "XDG_CONFIG_HOME"):
                self.assertEqual(Path(env[key]).resolve(), self.scratch.resolve())

    def test_missing_trigger_rejected_before_playback(self):
        t = dict(tone("ducked"), fx=[dict(type="duck", trigger="kick")])
        with patch.object(subprocess, "run") as call:
            y, errors, _ = probe.audition(self.marker, self.scratch, 120, 1., [t])
            self.assertFalse(y)
            self.assertIn("Missing trigger", errors["ducked"])
            call.assert_not_called()

    def test_errors_and_diagnostics_are_local_to_each_track(self):
        def mock_wl(cmd, **kwargs):
            folder = kwargs["cwd"]
            (folder/"audio"/"stems").mkdir(parents=True)
            (folder/"audio"/"stems"/"a.wav").write_bytes(b"bad wave")
            r = dict(ok=True, warnings=["track 'a': test", "track 'a': unsupported SFZ parameter"],
                     tracks=[dict(name="a", file="audio/stems/a.wav", warnings=["test"]),
                                      dict(name="b", file=str(self.marker))])
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(r).encode())

        with patch.object(subprocess, "run", side_effect=mock_wl):
            y, errors, warnings = probe.audition(self.marker, self.scratch, 120, 1., [tone("a"),tone("b")])
            self.assertFalse(y)
            self.assertIn("Not a WAV", errors["a"])
            self.assertIn("path", errors["b"])
            self.assertEqual(warnings, {"a": ["test", "unsupported SFZ parameter"], "b": []})

    def test_failed_process_and_invalid_json(self):
        tracks = [tone("a")]
        for failure in (subprocess.TimeoutExpired("wavelength", 1), ValueError("Invalid report")):
            with patch.object(probe, "_run", side_effect=failure):
                y, errors, _ = probe.audition(self.marker, self.scratch, 120, 1., tracks)
                self.assertFalse(y)
                self.assertIn("a", errors)


@unittest.skipUnless(WL, "Set WAVELENGTH_EXE to test headless instrument auditions")
class Native(Fixture):
    def test_repeatable_fractional_length_and_pre_fader_audio(self):
        frames = 34113
        tracks = [tone("A"), dict(tone("B"), gain=-17)]
        snapshot = deepcopy(tracks)
        y, errors, _ = probe.audition(WL, self.scratch, 112.5, frames/SR, tracks)
        z, failures, _ = probe.audition(WL, self.scratch, 112.5, frames/SR, tracks[:1])
        self.assertFalse(errors or failures)
        self.assertEqual(tracks, snapshot)
        self.assertEqual(y["A"].shape, (frames, 2))
        self.assertEqual(y["A"].dtype, np.float64)
        self.assertGreater(np.max(abs(y["A"])), .001)
        np.testing.assert_array_equal(y["A"], y["B"])
        np.testing.assert_array_equal(y["A"], z["A"])

    def test_recovery_preserves_sidechain(self):
        dry = tone("Dry")
        kick = dict(name="Kick", plugin="builtin:drums",
                    notes=[dict(key=36, beat=.25, dur=.25, vel=.85)])
        broken = dict(tone("Missing"), plugin="builtin:sampler",
                      sampler=dict(sample=str(self.root/"no.wav"), root=40))
        wet = dict(dry, name="Wet", fx=[dict(type="duck", trigger="Kick", depth=6)])
        y, errors, _ = probe.audition(WL, self.scratch, 120, .75, [dry, kick, broken, wet])
        self.assertEqual(set(y), {"Dry", "Kick", "Wet"})
        self.assertEqual(set(errors), {"Missing"})
        start = SR//8
        np.testing.assert_array_equal(y["Dry"][:start], y["Wet"][:start])
        self.assertGreater(np.linalg.norm(y["Dry"]-y["Wet"]), .001)
        self.assertLess(np.linalg.norm(y["Wet"]), np.linalg.norm(y["Dry"]))

    def test_silent_malformed_and_unknown_patch(self):
        data = np.sin(np.arange(12123)*.034)*.3
        file = self.root/"synthetic fixture.wav"
        write(file, np.column_stack([data, data]))
        rows = [dict(name="Sample", plugin="builtin:sampler",
                     sampler=dict(sample=str(file), root=40), notes=tone("x")["notes"]),
                dict(tone("Empty"), notes=[]), dict(tone("Broken"), notes=object()),
                dict(tone("NoPreset"), preset="Not a real patch")]
        y, errors, _ = probe.audition(WL, self.scratch, 120, .75, rows)
        self.assertEqual(set(errors), {"Empty", "Broken", "NoPreset"})
        self.assertIn("Silent", errors["Empty"])
        self.assertEqual(set(y), {"Sample"})
        self.assertGreater(np.max(abs(y["Sample"])), .001)


if __name__ == "__main__":
    unittest.main()
