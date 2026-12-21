"""End-to-end adaptive scoring, editing and replay from a synthetic stereo mix."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np

from common import ALL, SR, digest, load, verified, write
from export import package
from orchestrate import describe, request
from replay import replay
import reproduce
from test_sound_integration import recording as reference

WL = os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def recording():
    """Repeated sustained lead and high plucked responses over a synthetic rhythm section."""
    t = np.arange(SR) / SR
    blocks = []
    rng = np.random.default_rng(3446)
    for step in range(12):
        root = 440 * 2**(([36, 38, 40, 36][step % 4] - 69)/12)
        hz = root * 2**(31/12)
        attack = np.minimum(1., 200*t)
        sustained = np.sin(2*np.pi*hz*t)*attack*np.clip((.70-t)*100, 0., 1.)
        ring = np.maximum(0., t-.75)
        pluck = sum(np.sin(2*np.pi*hz*2*n*ring)/n for n in range(1, 5))
        pluck *= np.exp(-6*ring)*np.clip((.13-ring)*150, 0., 1.)
        kick = np.sin(2*np.pi*(48*t-.8*np.exp(-60*t))) * np.exp(-22*t)
        snare = .38*np.sin(2*np.pi*185*t) + rng.normal(0., .16, SR)
        snare *= (t >= .5)*np.exp(-22*np.maximum(0., t-.5))
        hats = np.diff(rng.normal(0., .12, SR+1))*np.exp(-75*((t+.25)%.5))
        chord = sum(np.sin(2*np.pi*root*2**(n/12)*t) for n in (12, 16, 19))
        bass = .12*np.sin(2*np.pi*root*t)*np.exp(-.8*t)
        kit = .42*kick + snare + hats + bass
        blocks.append(np.column_stack([.20*sustained + .22*pluck + .08*chord + kit,
                                       .17*sustained + .25*pluck + .06*chord + kit]))
    return .6*np.concatenate(blocks)


def expanded():
    """Add alternating hat tails and a repeating stereo call and response."""
    x=recording()
    t=np.arange(SR)/SR
    phase=(t+.25)%.5
    hats=np.sin(2*np.pi*8020*t)*np.exp(-np.where(t>.5,8,100)*phase)
    for i in range(12):
        x[i*SR:(i+1)*SR]+=.083*hats[:,None]
        x[i*SR:i*SR+round(.7*SR),i%2]*=.1
    return x


@unittest.skipUnless(WL and os.getenv('BTT_INTEGRATION') == '1',
                     'Set BTT_INTEGRATION=1 and WAVELENGTH_EXE for adaptive rendering')
class AdaptiveSession(unittest.TestCase):
    def test_unattended_stereo_arrangement_replays(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve()
            folder=root/'auto'
            files=[root/f'signal-{i}.wav' for i in range(3)]
            write(files[0],expanded())
            for i,path in enumerate(files[1:],1):
                write(path,reference(i)[:6*SR])
            reproduce.main(reproduce.options([
                '--source',str(files[0]),'--references',*map(str,files[1:]),
                '--max-passes','5','--bpm','120','--meter','4',
                '--workers','1','--out',str(folder)]))
            state=load(folder/'status.json')
            tracks=state['plan']['tracks']
            self.assertEqual(len(tracks),9)
            self.assertEqual(sum(t['role']=='lead' for t in tracks.values()),3)
            self.assertEqual(sum(t['role']=='hats' for t in tracks.values()),2)
            self.assertTrue(state['finished'])
            self.assertGreaterEqual(len(state['passes']),2)
            for p in state['passes']:
                self.assertEqual(set(p['sound']['ids']),set(tracks))
                self.assertFalse(p['sound']['skipped'])
            self.assertEqual(replay(folder,Path(WL)),
                             [p['id'] for p in state['passes'] if p['accepted']])
            with zipfile.ZipFile(package(folder)) as archive:
                job=json.loads(archive.read('Wavelength/job.json'))
                self.assertEqual({t['name'] for t in job['tracks']},set(tracks))
                self.assertTrue(any(t['pan']<-.4 for t in job['tracks']))
                self.assertTrue(any(t['pan']>.4 for t in job['tracks']))

    def test_split_performance_survives_sound_swap_replay_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            folder = root/'test'
            files = [root/f'synthetic-{i}.wav' for i in range(3)]
            write(files[0], recording())
            for i, path in enumerate(files[1:], 1):
                write(path, reference(i)[:6*SR])
            reproduce.main(reproduce.options([
                '--source', str(files[0]), '--references', *map(str, files[1:]),
                '--step', '--max-passes', '2', '--bpm', '120', '--meter', '4',
                '--workers', '1', '--out', str(folder)]))

            # Exercise the complete transcription path without supplying a score.
            first = describe(folder)
            plan = load(folder/'plan.json')
            tracks = plan['orchestration']['tracks']
            roles = {k: v['role'] for k, v in tracks.items()}
            self.assertGreater(len(tracks), 6)
            self.assertEqual(first['trackCount'], len(tracks))
            self.assertEqual(first['roles'], roles)
            self.assertEqual(set(first['orchestration']), set(tracks))
            self.assertTrue(all('indices' not in row for row in first['orchestration'].values()))
            self.assertEqual(set(roles.values()), {'lead', 'pad', 'bass', 'kick', 'snare', 'hats'})
            self.assertEqual(set(first['assigned']), set(tracks))
            bank = load(folder/'Sounds/options.json')
            self.assertEqual(set(bank), set(tracks))
            for name, options in bank.items():
                self.assertTrue(options)
                self.assertEqual({row['role'] for row in options}, {roles[name]})

            lead = [k for k, role in roles.items() if role == 'lead']
            self.assertEqual(len(lead), 2)
            extra = next(k for k in lead if k != 'lead')
            first_dir = folder/'passes/1/Wavelength'
            self.assertEqual(load(first_dir/'choices.json')['roles'], roles)
            baseline = {t['name']: t for t in load(first_dir/'job.json')['tracks']}
            self.assertEqual(set(baseline), set(tracks))
            # All 12 long notes and 12 responses survive, with distinct MIDI parts.
            registers = [sorted(n['key'] for n in baseline[k]['notes']) for k in lead]
            self.assertCountEqual(registers, [sorted([67, 69, 71, 67]*3),
                                              sorted([79, 81, 83, 79]*3)])
            self.assertCountEqual([i for k in lead for i in tracks[k]['indices']],
                                  range(len(plan['notes']['lead'])))
            self.assertTrue(any(s['holdout'] for s in plan['sections']))
            training = load(folder/'Sounds/initial.json')['windows']
            self.assertTrue(all(not plan['sections'][w['section']-1]['holdout'] for w in training))

            other = next(row['id'] for row in first['choices'][extra]
                         if row['id'] != first['assigned'][extra])
            change = {**first['next'], 'choices': {extra: other},
                      'change': 'Replace just the second lead instrument'}
            before = digest(first_dir/'job.json')
            preview = request(folder, WL, edit=change, preview=True)
            self.assertEqual(preview['roles'], roles)
            self.assertFalse((folder/'passes/2').exists())
            trial = request(folder, WL, edit=change, workers=1)
            self.assertEqual(digest(first_dir/'job.json'), before)
            trial_dir = folder/'passes/2/Wavelength'
            self.assertEqual(load(trial_dir/'job.json'), preview['job'])
            selected = load(trial_dir/'choices.json')
            self.assertEqual(selected['roles'], roles)
            self.assertEqual(selected['choices'][extra]['id'], other)
            for t in preview['job']['tracks']:
                old = baseline[t['name']]
                if t['name'] == extra:
                    self.assertEqual(t['notes'], old['notes'])
                    self.assertNotEqual(t, old)
                else:
                    self.assertEqual(t, old)
            self.assertIsNone(trial['next'])
            self.assertFalse(trial['finished'])
            for step in (1, 2):
                _, stems = verified(folder/'passes'/str(step))
                self.assertEqual(set(stems), set(ALL))
                self.assertTrue(stems['lead'].any())

            final = request(folder, WL, finish=True, workers=1)
            self.assertTrue(final['finished'])
            self.assertEqual(final['assigned'][extra],
                             other if trial['history'][-1]['accepted'] else first['assigned'][extra])
            self.assertEqual(replay(folder, Path(WL)),
                             [row['number'] for row in final['history'] if row['accepted']])
            with zipfile.ZipFile(package(folder)) as archive:
                choices = json.loads(archive.read('Wavelength/choices.json'))
                self.assertEqual(choices['roles'], roles)
                job = json.loads(archive.read('Wavelength/job.json'))
                self.assertEqual({t['name']: t['notes'] for t in job['tracks']},
                                 {k: t['notes'] for k, t in baseline.items()})
                self.assertEqual(archive.read('Wavelength/Song.mid'),
                                 (folder/'Wavelength/Song.mid').read_bytes())
                for name in archive.namelist():
                    if name.endswith('.json'):
                        self.assertNotIn(root.name.encode(), archive.read(name))


if __name__ == '__main__':
    unittest.main()
