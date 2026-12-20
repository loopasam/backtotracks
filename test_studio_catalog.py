"""Synthetic library scans. No third-party plug-in, audio or account required."""
from pathlib import Path
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import studio_catalog as studio


class StudioCatalog(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        home = patch.object(Path, "home", return_value=self.base)
        home.start()
        self.addCleanup(home.stop)
        self.bank = self.base/"Samples"
        self.bank.mkdir()
        self.scratch = self.base/"scan"
        self.plugins = [dict(name="Keys", id="keys", format="vst3", features=["instrument"]),
                        dict(name="EQ", id="effect", format="vst3", features=["effect"]),
                        dict(name="Blocked", id="no", format="clap", blocked=True,
                             features=["instrument"])]
        self.presets = [dict(category="Lead", name="Reed"), dict(category="Pad", name="Cloud"),
                        dict(category="Bass", name="Thin"), dict(category="Bass", name="Thick")]
        self.maps = []
        self.env = patch.dict(os.environ, WAVELENGTH_SAMPLES_PATH="",
                              WAVELENGTH_VST3_PATH="external", WAVELENGTH_DEFAULTS="private")
        self.env.start()
        self.addCleanup(self.env.stop)
        runner = patch("studio_catalog.subprocess.run", side_effect=self.query)
        self.runner = runner.start()
        self.addCleanup(runner.stop)

    def query(self, args, **kwargs):
        self.assertEqual(args[-1], "--json")
        command = args[1]
        rows = {"samples": self.maps, "plugins": self.plugins, "presets": self.presets}[command]
        payload = {"ok": True, command: rows}
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(payload).encode())

    def file(self, relative):
        f = self.bank/relative
        f.parent.mkdir(exist_ok=True, parents=True)
        f.touch()
        return f

    def discover(self, *states):
        return studio.discover(self.base/"wavelength", [self.bank], states, self.scratch)

    def scan(self, *states):
        return studio.scan(self.base/"wavelength", [self.bank], states, self.scratch)

    def test_inventory_is_complete_without_selection(self):
        count = studio.LIMIT + 5
        paths = [self.file(f"snare{n}.wav") for n in range(count)]
        other = [self.file(f"Loops/kick{ext}") for ext in sorted(studio.AUDIO | studio.OTHER)]
        self.file("ignore.txt")
        self.presets.extend(dict(category="Lead", name=f"Lead {n}") for n in range(count))
        self.maps.extend(dict(kind="sfz", path=str(self.file(f"keys{n}.sfz")), name=f"Keys {n}")
                         for n in range(count))
        with patch.object(studio, "shortlist", side_effect=AssertionError("selection")), \
                patch.object(studio, "_round_robin", side_effect=AssertionError("ranking")):
            doc = self.scan()
        self.assertEqual(set(doc), {"roots", "plugins", "presets", "samples", "states",
                                    "files", "counts", "warnings", "scanErrors"})
        self.assertEqual(doc["scanErrors"], [])
        self.assertEqual(doc["plugins"], self.plugins)
        self.assertEqual(doc["presets"], self.presets)
        self.assertEqual(len(doc["samples"]), count)
        self.assertEqual(len(doc["files"]), count * 2 + len(other))
        self.assertEqual({r["path"] for r in doc["files"]},
                         set(map(str, paths + other)) | {r["path"] for r in self.maps})
        self.assertEqual(sum(r.get("role") == "snare" for r in doc["files"]), count)
        self.assertTrue(all(set(r) <= {"path", "role", "family"} for r in doc["files"]))
        self.assertTrue(all("role" not in r for r in doc["files"] if "Loops" in r["path"]))
        self.assertEqual(len(studio.shortlist(doc)["snare"]), studio.LIMIT)

    def test_round_trip_offline_shortlist_and_independent_results(self):
        state = self.file("keys.vstpreset")
        spec = f"vst3:Keys={state}"
        self.file("kick.wav")
        sfz = self.file("Harp.sfz")
        self.maps.append(dict(name="Harp", kind="sfz", path=str(sfz)))
        expected = self.discover(spec)
        saved = json.dumps(self.scan(spec), allow_nan=False)
        copy = json.loads(saved)
        self.assertEqual(copy, {k:v for k,v in expected.items() if k != "candidates"})
        self.runner.side_effect = AssertionError("CLI called again")
        with patch.object(Path, "resolve", side_effect=AssertionError("resolved paths")), \
                patch.object(Path, "exists", side_effect=AssertionError("stat")), \
                patch.object(os, "walk", side_effect=AssertionError("rescan")):
            choices = studio.shortlist(copy)
        self.assertEqual(choices, expected["candidates"])
        self.assertIn("Harp", [r["name"] for r in choices["lead"]])
        self.assertIn("kick", [r["name"] for r in choices["kick"]])
        choices["lead"][0]["sound"]["state"] = "edited"
        self.assertEqual(choices["bass"][0]["sound"]["state"], str(state))
        self.assertEqual(copy, json.loads(saved))

    def test_query_errors_are_separate_from_inventory_warnings(self):
        self.file("library.nki")
        self.runner.side_effect = [subprocess.CompletedProcess([], 0, stdout=raw) for raw in
                                   (b'{"ok":false,"error":"blocked"}', b'invalid',
                                    b'{"ok":true,"samples":null}')]
        doc = self.scan()
        self.assertEqual([s.split()[0] for s in doc["scanErrors"]], ["plugins", "presets", "samples"])
        self.assertIn("blocked", doc["scanErrors"][0])
        self.assertEqual(len(doc["warnings"]), 4)
        self.assertEqual(doc["counts"]["filesByExtension"], {".nki":1})

    def test_scanner_has_isolated_cache_and_does_not_render(self):
        extra = self.base/"More samples"
        extra.mkdir()
        (extra/"Clap 1.wav").touch()
        os.environ["WAVELENGTH_SAMPLES_PATH"] = str(extra)
        doc = self.scan()
        json.dumps(doc, allow_nan=False)
        self.assertEqual(doc["counts"]["audio"], 1)
        self.assertEqual([v.args[0][1] for v in self.runner.call_args_list],
                         ["plugins", "presets", "samples"])
        for call in self.runner.call_args_list:
            env = call.kwargs["env"]
            self.assertIn("external", env["WAVELENGTH_VST3_PATH"])
            self.assertNotIn("WAVELENGTH_DEFAULTS", env)
            self.assertEqual(env["WAVELENGTH_SAMPLES_PATH"].split(os.pathsep),
                             [str(self.bank), str(extra)])
            self.assertTrue(Path(env["LOCALAPPDATA"]).is_relative_to(self.scratch))
        self.assertEqual(os.environ["WAVELENGTH_DEFAULTS"], "private")
        self.assertEqual(os.environ["WAVELENGTH_SAMPLES_PATH"], str(extra))

    def test_drum_roles_and_loop_exclusion(self):
        for f in ("Kick01.WAV", "HH_2.aif", "Clap-3.flac", "Snare/01.wav",
                  "House_Kick_125BPM.wav", "Loops/hat1.wav", "reverse kick.wav",
                  "kick.wav.asd", "Bass Guitar.wav", "Demos/Kick2.wav", "Jazz.nki"):
            self.file(f)
        doc = self.discover()
        self.assertEqual(doc["counts"]["percussionFiles"], {"kick": 1, "snare": 2, "hats": 1})
        self.assertEqual(doc["counts"]["filesByExtension"][".nki"], 1)
        self.assertIn("NKI", doc["warnings"][0])
        for role, k in studio.KEYS.items():
            rows = doc["candidates"][role]
            self.assertEqual(rows[0]["kind"], "drums")
            for v in rows[1:]:
                zone = v["sound"]["sampler"]
                self.assertEqual(zone["root"], k)
                self.assertTrue(zone["oneShot"])
                self.assertTrue(Path(zone["sample"]).is_absolute())

    def test_family_diversity_and_cap(self):
        for i in range(48):
            self.file(f"A/Snare{i}.wav")
        self.file("B/Clap.wav")
        self.file("C/Snare0.wav")
        os.environ["WAVELENGTH_SAMPLES_PATH"] = os.pathsep.join([str(self.bank/"A"), str(self.bank)])
        doc = self.discover()
        self.assertEqual(doc["counts"]["audio"], 50)
        rows = doc["candidates"]["snare"]
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({v["name"] for v in rows}), 12)
        self.assertIn("Clap", [v["name"] for v in rows[:3]])
        self.assertEqual(rows, self.discover()["candidates"]["snare"])

    def test_bank_types_and_unplayable_maps(self):
        for name, kind, category in (("Harp", "sfz", "pluck"), ("Warm", "multisample", "piano"),
                                     ("Bass multi", "multisample", "Bass Guitar"),
                                     ("Bass", "loops", "loops"), ("Keys", "exs", "keys")):
            p = self.bank/name
            if kind == "multisample":
                p.mkdir()
            else:
                p.touch()
            self.maps.append(dict(name=name, kind=kind, path=str(p), category=category))
        self.maps.append(dict(name="Missing piano", kind="sfz", path=str(self.bank/"missing")))
        self.maps.append(self.maps[0])
        doc = self.discover()["candidates"]
        self.assertEqual({v["name"] for v in doc["lead"]}, {"Harp", "Warm", "Reed"})
        self.assertEqual(len(doc["lead"]), 3)
        self.assertEqual({v["name"] for v in doc["bass"]}, {"Bass multi", "Thin", "Thick"})
        self.assertEqual({v["name"] for v in doc["pad"]}, {"Warm", "Cloud"})

    def test_explicit_states_filtered(self):
        f = self.file("Keyboard.vstpreset")
        doc = self.discover(f"vst3:Keys={f}", f"vst3:EQ={f}", f"clap:Blocked={f}",
                            f"vst3:Unavailable={f}", f"Keys={self.bank/'missing'}")
        self.assertEqual(doc["counts"]["states"], 1)
        self.assertEqual(len(doc["warnings"]), 4)
        for role in studio.PITCHED:
            self.assertEqual(doc["candidates"][role][0]["sound"],
                             {"plugin":"vst3:Keys", "state":str(f)})
        with self.assertRaisesRegex(ValueError, "plugin=path"):
            self.scan("missing_separator")

    def test_failed_scan_returns_warnings_and_sample_fallbacks(self):
        self.runner.side_effect = subprocess.TimeoutExpired(["sample"], 1)
        self.file("kick.wav")
        doc = self.discover()
        self.assertEqual(len(doc["warnings"]), 3)
        self.assertEqual(doc["scanErrors"], doc["warnings"])
        self.assertEqual(doc["candidates"]["bass"], [])
        self.assertEqual([x["kind"] for x in doc["candidates"]["kick"]], ["drums","sample"])


if __name__ == "__main__":
    unittest.main()
