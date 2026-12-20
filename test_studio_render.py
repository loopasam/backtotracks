"""Synthetic selected-studio fixtures. No production session or song is needed."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common import ALL, SR, gain, load, write
from instruments import _wav
import studio_render as native

WL = os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def note(key, start=.067, duration=.55):
    return dict(key=key, start=start, duration=duration, velocity=.78)


def sound(key, plugin='builtin:drums', level=-8, **kwargs):
    return dict(name=key, gainDb=level, sound=dict(plugin=plugin, **kwargs), fx=[])


class Fixture(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.target = self.root/'fresh project'
        self.dummy = self.root/'engine'
        self.dummy.touch()
        self.source = np.zeros((40127, 2))
        self.plan = dict(bpm=112.5, origin=.147, beats_per_bar=4, notes=dict(bass=[note(40)]))
        self.picks = dict(bass=sound('Sub', 'builtin:synth', preset='BA Sub'))


class Contracts(Fixture):
    def test_invalid_assignments_fail_before_export(self):
        choices = [{}, dict(lead=self.picks['bass']), dict(bass=sound('clip','builtin:audio')),
                   dict(bass=sound('invalid',level=np.nan)),
                   dict(bass=sound('invalid','builtin:sampler',sampler={'kit':{'36':str(self.dummy)}})),
                   dict(bass=sound('invalid','vst3:Mock',state='relative.state')),
                   dict(bass=dict(self.picks['bass'], fx=[dict(type='duck', trigger='kick')]))]
        with patch.object(native, '_native') as run:
            for picks in choices:
                with self.subTest(picks=picks), self.assertRaises(ValueError):
                    native.render(self.target, self.source, self.plan, self.dummy, picks)
            run.assert_not_called()
        self.assertFalse(self.target.exists())

    def test_plugin_state_and_original_timing_are_preserved(self):
        self.picks['bass'] = sound('Mock / patch','vst3:Mock',state=str(self.dummy))
        with patch.object(native, '_native', side_effect=RuntimeError('mock stop')):
            with self.assertRaisesRegex(RuntimeError, 'mock stop'):
                native.render(self.target, self.source, self.plan, self.dummy, self.picks)
        job = load(self.target/'job.json')
        t = job['tracks'][0]
        self.assertEqual(t['plugin'], 'vst3:Mock')
        self.assertEqual(t['state'], str(self.dummy))
        self.assertAlmostEqual(t['notes'][0]['beat'], .067*112.5/60)
        self.assertAlmostEqual(t['notes'][0]['dur'], .55*112.5/60)
        self.assertAlmostEqual(job['markers'][0]['beat'], .147*112.5/60)
        self.assertFalse((self.target/'choices.json').exists())
        with self.assertRaises(FileExistsError):
            native.render(self.target, self.source, self.plan, self.dummy, self.picks)

    def test_rejects_wrong_capture_and_non_reconstructing_or_silent_audio(self):
        t = dict(name='bass', notes=[note(40)], gain=-8.)
        item = dict(name='bass', notes=1, file='render/stems/01-bass.wav')
        report = dict(sampleRate=SR, tracks=[item])
        x = np.ones((8,2))
        for bad, stem in [(dict(report, sampleRate=44100), x), (dict(report, dropouts=['bass']), x),
                          (dict(report, tracks=[dict(item, name='lead')]), x),
                          (dict(report, tracks=[dict(item, file='../other.wav')]), x),
                          (dict(report, tracks=[dict(item, notes=0)]), x),
                          (report, np.zeros_like(x)), (report, -x), (report, np.arange(16).reshape(8,2))]:
            with patch.object(native, '_wav', side_effect=[x,stem]), self.assertRaises(RuntimeError):
                native._capture(self.target, len(x), [t], bad)


@unittest.skipUnless(WL, 'Set WAVELENGTH_EXE for native selected studio tests')
class Native(Fixture):
    def test_buses_sidechain_and_independent_drum_faders(self):
        self.plan['notes'].update(lead=[note(40)], hats=[note(42,.33)],
                                  drums=[note(36,.24),note(38,.52)])
        self.picks.update(lead=deepcopy(self.picks['bass']), hats=sound('Hat',level=-19.),
                          kick=sound('Kick',level=-5.2),snare=sound('Snare',level=-11.4))
        self.picks['bass']['fx'] = [dict(type='duck',trigger='kick',depth=6)]
        original = deepcopy((self.plan,self.picks))
        buses = native.render(self.target, self.source, self.plan, WL, self.picks)
        self.assertEqual(original, (self.plan,self.picks))
        self.assertEqual(tuple(buses), ALL)
        self.assertFalse(buses['pad'].any())
        self.assertLess(np.linalg.norm(buses['bass']), np.linalg.norm(buses['lead']))
        frames = len(self.source)
        choices = load(self.target/'choices.json')
        self.assertEqual(choices['settings']['voices'], {k:p['name'] for k,p in self.picks.items()})
        self.assertEqual(choices['capture']['noteCount'], 5)
        self.assertLess(choices['capture']['relativeResidualRms'], 1.e-5)
        self.assertEqual((self.target/'Song.mid').read_bytes()[:4], b'MThd')
        self.assertFalse(list(self.target.glob('settings-*')))
        folder = self.target/'render'
        np.testing.assert_allclose(sum(buses.values()), _wav(folder/'mix.wav', frames), atol=1.e-12)
        drums = sum(_wav(next((folder/'stems').glob(f'*-{k}.wav')), frames)*gain(self.picks[k]['gainDb'])
                    for k in ('kick','snare'))
        np.testing.assert_allclose(buses['drums'], drums*gain(choices['capture']['normalizeGainDb']),
                                   atol=1.e-7)

    def test_longer_than_audition_limit(self):
        frames = 41*SR+17
        self.plan['notes']['bass'] = [note(40,40.15)]
        buses = native.render(self.target, np.zeros((frames,2)), self.plan, WL, self.picks)
        self.assertEqual(buses['bass'].shape, (frames,2))
        self.assertFalse(buses['bass'][:40*SR].any())
        self.assertTrue(buses['bass'][40*SR:].any())

    def test_absolute_sample_ignores_input_waveform_and_rejects_incomplete_sfz(self):
        path = self.root/'test tone.wav'
        tone = .3*np.sin(np.arange(11001)*.042)
        write(path, np.column_stack([tone,tone]))
        self.picks['bass'] = sound('Test tone','builtin:sampler',sampler=dict(sample=str(path),root=40))
        a = native.render(self.target, self.source, self.plan, WL, self.picks)
        b = native.render(self.root/'other', self.source+.21, self.plan, WL, self.picks)
        np.testing.assert_array_equal(a['bass'], b['bass'])
        self.assertEqual(load(self.target/'job.json')['tracks'][0]['sampler']['sample'], str(path))
        sfz = self.root/'partial.sfz'
        sfz.write_text('<region> key=40 sample=test tone.wav\n', encoding='utf8')
        self.picks['bass']['sound']['sampler'] = dict(sfz=str(sfz))
        self.plan['notes']['bass'].append(note(41,.35))
        with self.assertRaisesRegex(RuntimeError, 'Unmapped'):
            native.render(self.root/'incomplete', self.source, self.plan, WL, self.picks)


if __name__ == '__main__':
    unittest.main()
