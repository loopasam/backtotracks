"""Synthetic inventory, training evidence and split-track policy checks."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from common import SR, write
from native_policy import suggest
from studio_catalog import LIMIT, shortlist
from studio_policy import proposals
from studio_probe import audition

WL = os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def library():
    return dict(plugins=[], states=[], presets=[], samples=[], files=[])


def part(role, character, *keys):
    return dict(role=role, character=character, requiredKeys=list(keys))


class Catalog(unittest.TestCase):
    def test_pitch_priorities_survive_caps_no_inventory_mutation(self):
        lib = library()
        for i in range(2 * LIMIT):
            lib['presets'].append(dict(name=f'Synth {i}', category='Bass'))
            lib['samples'].append(dict(name=f'Keys {i}', kind='multisample', path=f'p{i}'))
        for name in ('BA Sub', 'BA Pluck'):
            lib['presets'].append(dict(name=name, category='Bass'))
        for name in ('Strings', 'Muted Guitar'):
            lib['samples'].append(dict(name=name, kind='multisample', path=name))
        lib['samples'].append(dict(name='Guitar', kind='sfz', path='a', playback=dict(sounded=False)))
        lib['states'].append(dict(name='Patch', kind='state', sound=dict(plugin='vst3:test')))
        needs = {'pad':part('pad','sustain',60), 'pad-short':part('pad','short',60),
                 'bass':part('bass','short',47), 'bass-sub':part('bass','sub',30)}
        before = deepcopy((lib,needs))
        with patch.object(Path,'exists',side_effect=AssertionError('unexpected disk access')):
            bank = shortlist(lib, needs)
            self.assertEqual(bank, shortlist(lib, dict(reversed(needs.items()))))
        self.assertEqual(set(bank), set(needs))
        for k, expected in zip(needs, ['Strings', 'Muted Guitar', 'BA Pluck', 'BA Sub']):
            self.assertEqual(len(bank[k]), LIMIT)
            self.assertEqual(bank[k][1]['name'], expected)
            self.assertFalse(any(row['name']=='Guitar' for row in bank[k]))
            self.assertTrue(all(row['role']==needs[k]['role'] and
                                row['character']==needs[k]['character'] for row in bank[k]))
        bank['pad-short'][0]['sound']['plugin'] = 'changed'
        self.assertEqual(bank['pad'][0]['sound']['plugin'], 'vst3:test')
        self.assertEqual((lib,needs), before)

    def test_percussion_map_tracks_require_exact_keys(self):
        lib = library()
        for name, keys in [('Full', [36,42,44,46]), ('Partial', [42,46])]:
            zones = [dict(key=k,file=f'hit{k}.wav') for k in keys]
            lib['samples'].append(dict(name=name, path=name, kind='kit', keyMap=zones))
        needs = {'kick':part('kick','body',36), 'hats':part('hats','closed',42,44),
                 'hats-open':part('hats','open',46)}
        bank = shortlist(lib,needs)
        ids = set()
        for name, rows in bank.items():
            full, = [r for r in rows if r['name'].startswith('Full')]
            ids.add(full['kitId'])
            self.assertEqual(set(full['sound']['sampler']['kit']),set(map(str,needs[name]['requiredKeys'])))
        self.assertEqual(len(ids),1)
        partial = [(k,v) for k,rows in bank.items() for v in rows if v['name'].startswith('Partial')]
        self.assertEqual([k for k,_ in partial], ['hats-open'])
        self.assertNotIn('kitId',partial[0][1])
        self.assertEqual(set(partial[0][1]['sound']['sampler']['kit']),{'46'})

    def test_split_hits_and_assembled_kits_avoid_unnecessary_key_shifts(self):
        lib = library()
        for name,role,family in [('Kick','kick','kick'), ('Snare','snare','snare'),
                                 ('Closed Hat','hats','closed'), ('Open Hat','hats','open')]:
            lib['files'].append(dict(path=f'kit/{name} X.wav',role=role,family=family))
        needs = {'hats':part('hats','closed',42), 'hats-open':part('hats','open',42,44),
                 'kick':part('kick','default',36), 'snare':part('snare','default',38)}
        bank = shortlist(lib, needs)
        family = [next(r for r in rows if r.get('kitSource')=='family') for rows in bank.values()]
        self.assertEqual(len({r['kitId'] for r in family}),1)
        self.assertEqual(set(family[1]['sound']['sampler']['kit']),{'42','44'})
        closed = next(x for x in bank['hats'] if x['kind']=='sample')
        opened = next(x for x in bank['hats-open'] if x['kind']=='sample')
        self.assertIn('Closed Hat',closed['name'])
        self.assertIn('Open Hat',opened['name'])
        self.assertEqual(opened['aliases'],{'44':42})
        self.assertEqual(len(set(opened['sound']['sampler']['kit'].values())),1)
        lib['plugins'].append(dict(id='builtin:sampler',blocked=True))
        self.assertTrue(all([r['kind'] for r in v]==['drums'] for v in shortlist(lib, needs).values()))

    def test_fallback_and_untrusted_mapping(self):
        lib = library()
        lib['presets'] = [dict(name='Soft',category='Lead'),dict(name='Keys',category='Keys')]
        base = shortlist(lib)['lead']
        unknown = shortlist(lib, {'lead-second':part('lead','other',72)})['lead-second']
        self.assertEqual([r['sound'] for r in unknown], [r['sound'] for r in base])
        for key,row in [('lead',part('pad','soft',60)), ('hat',part('unknown','soft',44)),
                        ('kick',part('kick','default',42)), ('snare',part('snare','soft'))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                shortlist(lib,{key:row})

    @unittest.skipUnless(WL, 'Set WAVELENGTH_EXE to check adaptive one-shot routing')
    def test_wavelength_plays_both_untransposed_triggers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            path = folder/'Open Hat.wav'
            x = .15*np.sin(2*np.pi*1800*np.arange(SR//16)/SR)
            write(path,np.column_stack((x,x)))
            lib = library()
            lib['files'] = [dict(path=str(path),role='hats',family='open')]
            needs = {'hats-open':part('hats','open',42,44)}
            spec = next(r for r in shortlist(lib,needs)['hats-open'] if r['kind']=='sample')
            tracks = [dict(name=f't{k}', notes=[dict(beat=0,key=k,vel=.7,dur=.3)], **spec['sound'])
                      for k in (42,44)]
            audio, failed, _ = audition(WL, folder, 120, .25, tracks)
            self.assertFalse(failed)
            self.assertGreater(np.max(abs(audio['t42'])),.01)
            np.testing.assert_allclose(audio['t42'],audio['t44'],atol=1e-7)


class Policy(unittest.TestCase):
    def setUp(self):
        self.roles = {'lead':'lead','lead-short':'lead','hats':'hats','hats-open':'hats',
                      'kick':'kick','bass':'bass','bass-sub':'bass'}
        self.current = {k:'0' for k in self.roles}
        self.options = {k:[dict(id=str(i),role=r,loss=i/10,kitId=str(i)) for i in range(3)]
                        for k,r in self.roles.items()}

    def test_tied_siblings_can_be_retried_independently(self):
        feedback = dict(losses=dict(melody=.8))
        args = feedback,self.current,self.options,[]
        before = deepcopy(args)
        moves = proposals(*args)
        self.assertEqual(moves[0],{'lead':'1'})
        self.assertEqual(moves[1],{'kick':'1','hats':'1','hats-open':'1'})
        self.assertTrue(all({k:'1'} in moves for k in self.roles))
        self.assertEqual(before,args)
        self.assertEqual(moves,proposals(feedback,dict(reversed(self.current.items())),self.options,[]))
        history = [self.current]+[{**self.current,**patch} for patch in moves[:2]]
        rest = proposals(feedback,self.current,self.options,history)
        self.assertEqual(rest[0],{'lead-short':'1'})
        self.assertFalse(any(p in rest for p in moves[:2]))
        self.options['bass-sub'][1]['role'] = 'hats'
        with self.assertRaises(ValueError):
            proposals(*args)

    def test_native_edits_reach_extra_tracks_with_correct_parent_evidence(self):
        job = dict(tracks=[dict(name=k,plugin='builtin:synth',notes=[dict(key=52)],fx=[])
                           for k in self.roles])
        before = deepcopy(job)
        def trial(loss, n):
            return suggest(job,dict(losses={loss:.9}),n,self.roles)['tracks']
        self.assertIn('synth',trial('articulation',1)['lead-short'])
        self.assertIn('groove',trial('groove',2)['hats-open'])
        self.assertEqual(trial('interplay',1)['bass-sub']['fx'][0]['trigger'],'kick')
        self.assertEqual(job,before)
        job['tracks'][0]['mute'] = True
        self.assertEqual(set(trial('articulation',0)), {'lead-short'})
        job['tracks'][1]['plugin'] = 'builtin:audio'
        self.assertIsNone(suggest(job,dict(losses=dict(articulation=.8)),0,self.roles))


if __name__ == '__main__':
    unittest.main()
