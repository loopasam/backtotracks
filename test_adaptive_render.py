"""Synthetic, independently editable instruments keep stable grouped stems."""
from copy import deepcopy
import json
import unittest
import zipfile

import numpy as np

from common import ALL, ROLES, SR, digest, dump, gain, load
from export import package
from instruments import _wav
from studio_controls import compile_job
from studio_render import base_job, render, render_job
from test_studio_render import Fixture, WL, note, sound
import test_export
import test_native_export


class Arrangement(Fixture):
    def setUp(self):
        super().setUp()
        self.source = np.zeros((2*SR+3, 2))
        self.plan['notes'] = dict(
            lead=[note(60), note(67, .19), note(74, .91)],
            pad=[note(52), note(55), note(59), note(64)],
            bass=[note(37), note(40, .65)],
            drums=[note(36), note(38, .27), note(35, .65), note(40, .82)],
            hats=[note(42), note(46, .42)])
        self.picks = {}
        layout = {}
        for name, indices, preset in (
                ('lead', [0], 'LD Saw'), ('lead-high', [1], 'PL Bell'),
                ('lead-short', [2], 'BR Stab'), ('pad', [0,1], 'PD Warm'),
                ('pad-hi', [2,3], 'KY Electric Piano'), ('bass', [0], 'BA Analog'),
                ('bass-short', [1], 'BA Pluck'), ('kick', [0,1], None),
                ('snare', [0,1], None), ('hats', [0], None), ('hats-open', [1], None)):
            layout[name] = dict(role=name.split('-')[0], indices=indices, reason='Test')
            choice = sound(preset, 'builtin:synth', preset=preset) if preset else sound(name)
            self.picks[name] = dict(choice, kind='preset' if preset else 'drums',
                                    id=name+'01', assets={}, gainDb=-10-len(layout))
        self.plan['orchestration'] = dict(version=1, tracks=layout)
        self.roles = {name:r['role'] for name,r in layout.items()}

    def test_notes_preserved_once_across_editable_midi_channels(self):
        snapshot = deepcopy((self.plan,self.picks))
        job = base_job(self.source,self.plan,self.picks)
        self.assertEqual(snapshot, (self.plan,self.picks))
        tracks = {t['name']:t for t in job['tracks']}
        self.assertEqual(set(tracks), set(self.roles))
        self.assertEqual(sum(len(t['notes']) for t in tracks.values()), 15)
        self.assertEqual([n['key'] for n in tracks['pad-hi']['notes']], [59,64])
        self.assertAlmostEqual(tracks['lead-high']['notes'][0]['beat'], .19*job['tempo']/60)
        self.assertEqual(tracks['bass-short']['preset'], 'BA Pluck')
        melodic = {t['notes'][0]['channel'] for t in tracks.values() if t['harmony']}
        self.assertEqual(len(melodic), 7)
        self.assertNotIn(9, melodic)
        self.assertEqual({n['channel'] for t in tracks.values() if not t['harmony']
                          for n in t['notes']}, {9})
        del self.picks['hats-open']
        with self.assertRaisesRegex(ValueError, 'active tracks'):
            base_job(self.source, self.plan, self.picks)

    @unittest.skipUnless(WL, 'Set WAVELENGTH_EXE to verify independent instruments')
    def test_group_capture_clone_swap_and_native_routing(self):
        dry = render(self.target, self.source, self.plan, WL, self.picks)
        meta = load(self.target/'choices.json')
        self.assertEqual(meta['roles'], self.roles)
        self.assertEqual(meta['capture']['noteCount'], 15)
        self.assertEqual(tuple(dry), ALL)
        midi = (self.target/'Song.mid').read_bytes()
        tracks = load(self.target/'job.json')['tracks']
        expected = {k:np.zeros_like(self.source) for k in ALL}
        for i,t in enumerate(tracks,1):
            name = t['name']
            self.assertIn(b'\xff\x03'+bytes([len(name)])+name.encode(), midi)
            stem = self.target/'render/stems'/f'{i:02d}-{name}.wav'
            role = self.roles[name]
            group = 'drums' if role in ('kick','snare') else role
            expected[group] += _wav(stem, len(self.source))*gain(t['gain'])
        for role in ROLES:
            np.testing.assert_allclose(dry[role], expected[role]*gain(
                meta['capture']['normalizeGainDb']), atol=1.e-7)
        np.testing.assert_allclose(sum(dry.values()), _wav(
            self.target/'render/mix.wav', len(self.source)), atol=1.e-12)

        dump(self.root/'inputs.json', dict(files=[]))
        dump(self.root/'inventory.json', {})
        bank = {k:[v] for k,v in self.picks.items()}
        ids = {k:v['id'] for k,v in self.picks.items()}
        bank['pad-hi'].append(dict(self.picks['pad-hi'], id='other', name='New',
                                   sound=dict(plugin='builtin:synth', preset='PL Bell')))
        edit = dict(layers={'air':'pad-hi'}, tracks={'air':dict(gain=-29, pan=.25)})
        job,picks,roles = compile_job(self.root, WL, self.target, bank, ids, edit)
        self.assertEqual(roles['air'], 'pad')
        second = self.root/'second'
        render_job(second, self.source, self.plan, WL, picks, job, roles)
        ids['pad-hi'] = 'other'
        changed,choices,roles = compile_job(self.root, WL, second, bank, ids, {})
        chosen = {t['name']:t for t in changed['tracks']}
        self.assertEqual(chosen['pad-hi']['preset'], 'PL Bell')
        self.assertEqual(chosen['pad']['preset'], 'PD Warm')
        self.assertEqual(chosen['air'], job['tracks'][-1])
        self.assertEqual(roles, dict(self.roles, air='pad'))
        third = self.root/'third'
        stems = render_job(third, self.source, self.plan, WL, choices, changed, roles)
        np.testing.assert_allclose(sum(stems.values()), _wav(
            third/'render/mix.wav',len(self.source)), atol=1.e-12)


class Portable(unittest.TestCase):
    def set_layout(self, root, roles):
        path = root/'plan.json'
        layout = dict(version=1, tracks={k:dict(role=v) for k,v in roles.items()})
        dump(path, dict(load(path), orchestration=layout))
        native = root/'native.json'
        dump(native, dict(load(native), analysis=digest(path)))

    def test_split_sharing_generated_bank_and_route_integrity(self):
        f = test_export.ExportTest()
        self.addCleanup(f.doCleanups)
        f.setUp()
        media,_ = f.studio()
        wl = f.root/'Wavelength'
        job, choices = load(wl/'job.json'), load(wl/'choices.json')
        picks = choices['choices']
        picks['lead-high'] = dict(deepcopy(picks['lead']), id='lead-high00')
        job['tracks'].append(dict(job['tracks'][0], name='lead-high'))
        choices['roles'] = {k:k.split('-')[0] for k in picks}
        self.set_layout(f.root, choices['roles'])
        dump(wl/'job.json', job)
        dump(wl/'choices.json', choices)
        f.lock_project()
        with zipfile.ZipFile(package(f.root)) as z:
            public = json.loads(z.read('Wavelength/choices.json'))
            self.assertEqual(public['roles'], choices['roles'])
            self.assertEqual(public['choices']['lead-high']['id'], 'lead-high00')
            self.assertEqual(z.namelist().count('Wavelength/media/lead.sfz'), 1)
            self.assertNotIn(str(media), json.dumps(public))
        choices['roles']['lead-high'] = 'bass'
        dump(wl/'choices.json', choices)
        f.lock_project()
        with self.assertRaisesRegex(ValueError, 'Wrong studio choices'):
            package(f.root)
        choices['roles']['lead-high'] = 'lead'
        picks['lead-high']['assets'][str(media/'lead.sfz')] = '0'*64
        dump(wl/'choices.json', choices)
        f.lock_project()
        with self.assertRaisesRegex(ValueError, 'Conflicting generated'):
            package(f.root)

    def test_controlled_split_and_manual_layers_remain_distinct(self):
        f = test_native_export.NativeExport()
        self.addCleanup(f.doCleanups)
        f.setUp()
        picks = f.choices['choices']
        picks['lead-high'] = dict(deepcopy(picks['lead']), id='lead-high00')
        lead = next(t for t in f.job['tracks'] if t['name']=='lead')
        f.job['tracks'].append(dict(lead, name='lead-high'))
        f.ids['lead-high'] = 'lead-high00'
        f.choices['roles']['lead-high'] = 'lead'
        self.set_layout(f.root, {k:f.choices['roles'][k] for k in f.ids})
        f.lock()
        with zipfile.ZipFile(package(f.root)) as z:
            public = json.loads(z.read('Wavelength/choices.json'))
            self.assertEqual(public['roles'], f.choices['roles'])
            self.assertEqual(public['roles']['double'], 'lead')
            self.assertEqual(public['roles']['lead-high'], 'lead')
        f.ids.pop('lead-high')
        f.lock()
        with self.assertRaisesRegex(ValueError, 'Wrong studio choices'):
            package(f.root)


if __name__ == '__main__':
    unittest.main()
