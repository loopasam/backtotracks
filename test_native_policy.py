"""Exercise native suggestions on synthetic MIDI and ordinary training losses."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from common import SR, dump, load
from grader import MAXIMA
from native_policy import suggest
from studio_controls import compile_job, merge
from studio_render import render_job

WL = os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def fixture():
    def part(name, key, pan=0):
        synth = name in ('lead', 'bass', 'pad')
        notes = [dict(key=key, beat=i + .05, dur=.87 if synth else .16, vel=.7 + i * .06)
                 for i in range(3)]
        return dict(name=name, plugin='builtin:synth' if synth else 'builtin:drums',
                    notes=notes, gain=-6, pan=pan)
    return dict(length=1.75, sampleRate=SR, tempo=120, timeSignature=[4,4], tail=0, normalize=-3,
                tracks=[part('bass', 40), part('lead', 72, .08), part('pad', 55),
                        part('kick', 36), part('hats', 42), part('snare', 38)])


def trials(job, feedback):
    seen = []
    for n in range(50):
        patch = suggest(job, feedback, n)
        if patch is None or patch in seen:
            break
        seen.append(patch)
    return seen


def apply(job, patch):
    tracks = [merge(t, patch['tracks'].get(t['name'], {})) for t in job['tracks']]
    return dict(merge(job, patch['job']), tracks=tracks)


class Policy(unittest.TestCase):
    def test_ranked_by_loss_and_gates(self):
        job = fixture()
        for metric, role, field in [('interplay', 'bass', 'fx'), ('articulation', 'lead', 'synth'),
                                   ('groove', 'hats', 'groove'), ('depth', 'pad', 'sends'),
                                   ('energy', 'lead', 'automation'), ('stereo', 'pad', 'pan')]:
            with self.subTest(metric=metric):
                result = suggest(job, {'losses': {'bassWeight': .08, metric: .8}}, 0)
                self.assertIn(field, result['tracks'][role])
        for gate, key in [('lowBalance', 'bass'), ('lead', 'lead'), ('sustain', 'pad')]:
            result = suggest(job, {'failed': [gate]}, 0)
            self.assertIn(key, result['tracks'])
        result = suggest(job, {'failed': ['phase'], 'losses': {'stereo': .4}}, 0)
        self.assertEqual(result['job']['master']['fx'][0]['type'], 'width')

    def test_rejected_balance_test_can_reverse_without_stacking_or_mutation(self):
        job = fixture()
        before = deepcopy(job)
        fb = {'losses': {'bassWeight': .6}}
        first, second = trials(job, fb)
        self.assertEqual(job, before)
        band = first['tracks']['bass']['fx'][-1]['bands'][0]
        self.assertEqual(band['gain'], -second['tracks']['bass']['fx'][-1]['bands'][0]['gain'])
        self.assertIsNone(suggest(apply(job, first), fb, 1))
        self.assertEqual(first, suggest(job, fb, 0))

    def test_no_arbitrary_trials_or_nonfinite_inputs(self):
        self.assertIsNone(suggest({}, {'failed': ['kick']}, 0))
        self.assertIsNone(suggest(fixture(), {}, 0))
        self.assertIsNone(suggest(fixture(), {'losses': {'bass': 0.}}, 0))
        for attempt in (-1, 1.2, True):
            with self.assertRaises(ValueError):
                suggest(fixture(), {}, attempt)
        with self.assertRaises(ValueError):
            suggest(fixture(), {'losses': {'attack': float('nan')}}, 1)

    def test_never_edit_mutes_or_guess_plugin_parameters(self):
        job = fixture()
        job['tracks'][1].update(plugin='vst3:Example')
        job['tracks'][2].update(plugin='builtin:sampler', sampler={'multisample': 'Toy'})
        job['tracks'][3].update(mute=True)
        job['tracks'].append(dict(name='air', plugin='builtin:audio'))
        before = deepcopy(job)
        moves = trials(job, {'losses': dict.fromkeys(MAXIMA, .5)})
        self.assertTrue(any('sampler' in m['tracks'].get('pad', {}) for m in moves))
        for move in moves:
            self.assertNotIn('kick', move['tracks'])
            self.assertNotIn('air', move['tracks'])
            self.assertNotIn('trigger', json.dumps(move))
            lead = move['tracks'].get('lead', {})
            self.assertNotIn('synth', lead)
            self.assertNotIn('params', lead.get('automation', {}))
        self.assertEqual(job, before)

    def test_preserve_existing_graph_automation_and_notes(self):
        job = fixture()
        job['master'] = dict(fx=[dict(type='limiter', ceiling=-1)])
        job['buses'] = [dict(name='Echo', fx=[dict(type='delay')])]
        job['tracks'][1].update(automation=dict(gain=[[0, 0], [1, 1]]), sends=dict(Echo=-28))
        job['tracks'][0]['fx'] = [dict(type='saturate', drive=2)]
        for move in trials(job, {'losses': dict.fromkeys(MAXIMA, .7)}):
            new = apply(job, move)
            self.assertNotEqual(job, new)
            self.assertEqual(new['master']['fx'][-1], job['master']['fx'][-1])
            self.assertEqual(new['buses'][0], job['buses'][0])
            self.assertEqual(new['tracks'][0]['fx'][0], job['tracks'][0]['fx'][0])
            self.assertEqual(new['tracks'][1]['automation']['gain'], [[0, 0], [1, 1]])
            self.assertEqual(new['tracks'][1]['sends']['Echo'], -28)
            self.assertEqual([t['notes'] for t in new['tracks']], [t['notes'] for t in job['tracks']])

    @unittest.skipUnless(WL, 'Set WAVELENGTH_EXE to check native suggestions')
    def test_suggestions_render_and_change_audio(self):
        job = fixture()
        moves = trials(job, {'losses': dict.fromkeys(MAXIMA, .7)})
        self.assertGreaterEqual(len(moves), 14)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = np.zeros((round(SR * job['length']), 2))
            picks = {t['name']: dict(id=t['name'], name=t['name'], kind='factory', assets={},
                                     gainDb=t['gain'], sound={'plugin': t['plugin']})
                     for t in job['tracks']}
            bank = {k: [v] for k,v in picks.items()}
            ids = {k: k for k in bank}
            dump(root/'inventory.json', {})
            dump(root/'inputs.json', {'files': []})
            parent = root/'start'
            base = sum(render_job(parent, source, {'origin': 0}, WL, picks, job, ids).values())
            for i, move in enumerate(moves):
                with self.subTest(change=move['change']):
                    native, sounds, roles = compile_job(root, WL, parent, bank, ids, move)
                    self.assertEqual(native, apply(job, move))
                    out = root/str(i)
                    audio = sum(render_job(out, source, {'origin': 0}, WL, sounds, native, roles).values())
                    self.assertGreater(np.max(np.abs(audio - base)), 1.e-5)
                    self.assertEqual(load(out/'job.json'), native)


if __name__ == '__main__':
    unittest.main()
