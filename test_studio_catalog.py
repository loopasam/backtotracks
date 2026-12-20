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

    def mapped(self, name):
        keys = [35, 36, 38, 40, 42, 44, 46]
        zones = []
        for key in keys:
            path = self.file(f"{name}/sound-{key + 10}.wav")
            zones.append(dict(key=key, file=path.name, recognised=True, extraTake=False))
        kit = dict(kind="kit", name=name, path=str(self.bank/name), keyMap=zones)
        self.maps.append(kit)
        return kit

    def test_complete_for_requested_score_only(self):
        mapped=self.mapped('Minimal')
        mapped['keyMap']=[x for x in mapped['keyMap'] if x['key'] in (36,38,42)]
        c=self.scan()
        requirements={k:dict(requiredKeys=[v]) for k,v in studio.KEYS.items()}
        picks=studio.shortlist(c,requirements)
        ids=set()
        for k,key in studio.KEYS.items():
            entry,=[x for x in picks[k] if x['kind']=='kit']
            self.assertEqual(set(entry['sound']['sampler']['kit']),{str(key)})
            ids.add(entry['kitId'])
        self.assertEqual(len(ids),1)
        requirements['hats']['requiredKeys'].append(44)
        picks=studio.shortlist(c,requirements)
        self.assertFalse(any('kitId' in x and x['kind']=='kit' for part in picks.values() for x in part))

    def test_complete_maps_use_real_keys_and_fit_alongside_individual_hits(self):
        for n in range(studio.LIMIT + 4):
            self.mapped(f"Kit{n:02}")
            for hit in ("Kick", "Snare", "Hihat"):
                self.file(f"{hit} {n}.wav")
        doc = self.scan()
        original = json.dumps(doc)
        with patch.object(Path, "exists", side_effect=AssertionError("stat")), \
                patch.object(os, "walk", side_effect=AssertionError("rescan")):
            choices = studio.shortlist(doc)
        self.assertEqual(json.dumps(doc), original)
        self.assertEqual(choices, studio.shortlist(json.loads(original)))
        ids = set()
        for role, keys in studio.KIT_KEYS.items():
            rows = choices[role]
            self.assertEqual(len(rows), studio.LIMIT)
            self.assertEqual(rows[0]["kitId"], "builtin:drums")
            self.assertEqual(rows[2]["kind"], "sample")
            selected = rows[1]
            ids.add(selected["kitId"])
            self.assertEqual(selected["kitSource"], "mapped")
            self.assertEqual(selected["kind"], "kit")
            self.assertNotIn("kitId", selected["sound"])
            self.assertEqual(selected["sound"]["sampler"]["kit"],
                             {str(k):str(self.bank/"Kit00"/f"sound-{k+10}.wav") for k in keys})
        self.assertEqual(len(ids), 1)

    def test_partial_map_cannot_be_presented_as_a_complete_kit(self):
        self.mapped("Partial")["keyMap"].pop()
        self.mapped("Failed")["playback"] = dict(sounded=False)
        self.mapped("Unknown")["keyMap"][4]["recognised"] = False
        self.mapped("Extra")["keyMap"][4]["extraTake"] = True
        self.mapped("Outside")["keyMap"][4]["file"] = "../Partial/sound-52.wav"
        self.mapped("Missing")["keyMap"][4]["file"] = "gone.wav"
        self.mapped("Combo")["keyMap"][4]["file"] = self.file("Combo/Kick Hat Combo.wav").name
        doc = self.scan()
        choices = studio.shortlist(doc)
        self.assertFalse(any(r["kind"] == "kit" for r in choices["hats"]))
        for role in ("kick", "snare"):
            rows = [r for r in choices[role] if r["kind"] == "kit"]
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertNotIn("kitId", row)
                self.assertNotIn("Failed", row["name"])
                self.assertIn("partial", row["name"])
                self.assertEqual(set(row["sound"]["sampler"]["kit"]), set(map(str,studio.KIT_KEYS[role])))

    def test_related_one_shots_keep_source_and_articulation(self):
        for pack in ("Set 1", "Set 2"):
            for filename in ("Kick/Kick 505 1", "Snare/Snare 505", "Hihat/Hihat Closed 505",
                             "Hihat/Hihat Open 505", "Kick/Kick 606", "Clap/Clap 606"):
                self.file(f"{pack}/{filename}.wav")
        self.file("Set 1/Hihat/Hihat Foot 505.wav")
        self.file("Set 1/Kick/Kick 505 2.wav")
        self.file("Set 1/Hihat/Hihat Open 606.wav")
        self.file("Set 2/Hihat/Hihat Closed 606.wav")
        self.file("Set 2/Snare/Snare 606.wav")
        self.mapped("Other kit")
        doc = self.scan()
        choices = studio.shortlist(doc)
        families = {}
        for role in studio.KEYS:
            self.assertEqual(choices[role][1]["kitSource"], "mapped")
            groups = [r for r in choices[role] if r.get("kitSource") == "family"]
            self.assertEqual(len(groups), 2)
            for row in groups:
                path = next(iter(row["sound"]["sampler"]["kit"].values()))
                self.assertIn("505", path)
                pack = Path(path).parent.parent.name
                families.setdefault(pack, {})[role] = row
        self.assertNotEqual(families["Set 1"]["kick"]["kitId"], families["Set 2"]["kick"]["kitId"])
        for pack, rows in families.items():
            self.assertEqual(len({r["kitId"] for r in rows.values()}), 1)
            hats = rows["hats"]["sound"]["sampler"]["kit"]
            self.assertIn("Closed", hats["42"])
            self.assertIn("Open", hats["46"])
            if pack == "Set 1":
                self.assertIn("Foot", hats["44"])
                self.assertNotIn("aliases", rows["hats"])
                self.assertNotIn("aliases", rows["kick"])
            else:
                self.assertEqual(hats["44"], hats["42"])
                self.assertEqual(rows["hats"]["aliases"], {"44":42})
                self.assertEqual(rows["kick"]["aliases"], {"35":36})

    def test_exclude_failed_probes_before_limits(self):
        state = self.file("Keyboard.vstpreset")
        self.plugins.append(dict(id="builtin:drums", playback=dict(sounded=False)))
        self.maps.extend([dict(kind="multisample", name="Ambient", category="Synths",
                               path=str(self.bank), playback=dict(sounded=True)),
                          dict(kind="sfz", name="Piano", path=str(self.file("piano.sfz")),
                               playback=dict(sounded=False))])
        self.file("Kick.wav")
        doc = self.scan(f"vst3:Keys={state}")
        doc["states"][0]["playback"] = dict(sounded=False)
        doc["presets"][0]["playback"] = dict(sounded=False)
        for row in doc["files"]:
            row["playback"] = dict(sounded=False)
        choices = studio.shortlist(doc)
        self.assertEqual([r["name"] for r in choices["lead"]], ["Ambient"])
        self.assertTrue(all(not choices[role] for role in studio.KIT_KEYS))
        del doc["states"][0]["playback"]
        self.assertEqual(studio.shortlist(doc)["lead"][0]["kind"], "state")
        doc["plugins"][0]["playback"] = dict(sounded=False)
        self.assertEqual([r["name"] for r in studio.shortlist(doc)["lead"]], ["Ambient"])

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
