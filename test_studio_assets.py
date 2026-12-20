"""Setup file identity tests using disposable local files only."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from studio_assets import pins, verify_pins


def sample(**opts):
    return dict(sound=dict(plugin="builtin:sampler", sampler=opts))


class Assets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name).resolve()

    def make(self, name, content="fixture"):
        path = self.folder/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf8")
        return str(path)

    def test_generated_and_external_sfz(self):
        s1 = self.make("Samples/Long note.wav")
        s2 = self.make("Samples/Other.wav")
        f = self.make("mapping.sfz", '<control> default_path=Samples/\n'
                      '<region> sample=Long note.wav key=40 // sample=unused.wav\n'
                      '<region> sample="Other.wav" key=57\n<region> sample=*silence')
        alt = self.make("alt.sfz", r"<region> sample=Samples\Other.wav lokey=37 hikey=45")
        p = pins({"bass": dict(**sample(sfz=f), alternate=sample(sfz=alt))}, {})
        self.assertEqual(set(p), {s1, s2, f, alt})
        self.assertEqual(p[s1], hashlib.sha256(b"fixture").hexdigest())
        verify_pins(p)
        Path(s1).write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Changed"):
            verify_pins(p)

    def test_kit_and_bank(self):
        one = self.make("kick.wav")
        two = self.make("clap.wav")
        three = self.make("bank/Piano.wav")
        four = self.make("bank/sub/second.aiff")
        self.make("bank/readme.md")
        self.make("elsewhere/ignored.wav")
        archive = self.make("keys.multisample")
        picked = dict(lead=sample(multisample=archive),
                      kick=sample(kit={"36":one,"38":{"file":two}}),
                      hats=sample(sample=two),pad=sample(multisample=str(self.folder/"bank")))
        p = pins(picked, {})
        self.assertEqual(set(p),{one,two,three,four,archive})
        verify_pins(p)
        Path(four).unlink()
        with self.assertRaises(ValueError):
            verify_pins(p)

    def test_plugin_is_pinned_with_its_state(self):
        binary = self.make("Test.vst3/Contents/x86_64-win/Test.vst3")
        self.make("Test.vst3/Contents/readme.txt")
        state = self.make("preset.vstpreset")
        catalog = dict(plugins=[dict(format="vst3",name="Test",bundle=str(self.folder/"Test.vst3"))])
        primary = dict(sound=dict(plugin="vst3:Test", state=state))
        p = pins(dict(pad=primary), catalog)
        self.assertEqual(set(p), {binary, state})
        verify_pins(p)
        Path(binary).write_bytes(b"upgrade")
        with self.assertRaises(ValueError):
            verify_pins(p)
        with self.assertRaises(ValueError):
            pins(dict(pad=primary), {})

    def test_invalid_paths_and_missing_samples(self):
        f = self.make("lost.sfz", "<region> sample=missing.wav")
        with self.assertRaises(ValueError):
            pins(dict(lead=sample(sfz=f)), {})
        for manifest in ([], {"relative.mid":"abc"}, {str(self.folder):"abc"}):
            with self.assertRaises(ValueError):
                verify_pins(manifest)

    def test_no_external_assets(self):
        p = pins(dict(pad=dict(sound=dict(plugin="builtin:synth",preset="PD Warm"))), {})
        self.assertEqual(p, {})
        verify_pins(p)
