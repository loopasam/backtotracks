"""Optional end-to-end sound trials with generated recordings and no private library."""
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from common import SR, digest, load, write, verified
from assessment import Session
from export import package
from replay import replay
import reproduce
import studio

WL=os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def recording(seed):
    rng=np.random.default_rng(seed)
    t=np.arange(SR//2)/SR
    x=[]
    for i in range(32):
        root=[48,44,41,43][(i//4+seed)%4]
        hz=440*2**((root-69)/12)
        lead=hz*2**((12+[7,3,0,3][i%4])/12)
        wave=np.sin(2*np.pi*lead*t)*np.exp(-4*t)
        bass=np.sin(2*np.pi*hz*.5*t)*np.exp(-2*t)
        chord=sum(np.sin(2*np.pi*hz*2**(n/12)*t) for n in (0,3,7))
        noise=rng.normal(size=len(t))
        hits=(np.sin(2*np.pi*(52*t-.4*np.exp(-50*t))) if not i%2 else noise*.45)*np.exp(-23*t)
        hats=noise*.17*np.exp(-75*(t%.25))
        dry=.14*wave+.17*bass+.19*hits+.15*hats
        x.append(np.column_stack([dry+.045*chord,dry+.035*np.roll(chord,240+seed*100)]))
    return np.concatenate(x)


@unittest.skipUnless(WL and os.getenv('BTT_INTEGRATION')=='1',
                     'Enable BTT_INTEGRATION=1 and Wavelength for the multi-pass test')
class Production(unittest.TestCase):
    def test_interrupted_inventory_replacement_replay_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/'trial'
            sounds=root/'kits'
            inv=root/'inventory'
            paths=[root/f'input{i}.wav' for i in range(4)]
            for i,path in enumerate(paths):
                write(path,recording(i))
            for j,name in enumerate(('Kick','Snare','Closed Hat','Open Hat')):
                t=np.arange(SR//3)/SR
                z=np.sin(2*np.pi*58*t) if not j else np.random.default_rng(j).normal(size=len(t))
                y=.18*z*np.exp(-(17+j*4)*t)
                write(sounds/name/('Coral '+name+'.wav'),np.column_stack([y,y]))
            (sounds/'Missing Lead.sfz').write_text('<region> sample=missing.wav key=60')
            studio.main(studio.options(['--out',str(inv),'--library',str(sounds),'--check-playback']))
            inventory_hash=digest(inv/'catalog.json')
            args=['--out',str(out),'--workers','1','--max-passes','4']
            initial=reproduce.options([*args,'--inventory',str(inv),'--source',str(paths[0]),
                                      '--references',*map(str,paths[1:]),'--meter','4','--bpm','120'])
            score=Session.score
            def stop_after_swap(s,i,*args):
                value=score(s,i,*args)
                if i==2:
                    raise InterruptedError('test checkpoint')
                return value
            with patch.object(Session,'score',stop_after_swap),self.assertRaisesRegex(InterruptedError,'checkpoint'):
                reproduce.main(initial)
            before=load(out/'status.json')
            self.assertFalse((out/'selection.json').exists())
            with patch('studio_loop.initialize',side_effect=AssertionError('Reauditioned on resume')):
                reproduce.main(reproduce.options([*args,'--resume']))
            state=load(out/'status.json')
            self.assertTrue(state['finished'])
            self.assertEqual(before['passes'],state['passes'][:2])
            self.assertEqual(digest(inv/'catalog.json'),inventory_hash)
            rows=state['passes']
            self.assertEqual([r['sound']['kind'] for r in rows],['initial','replacement','mix','replacement'])
            self.assertTrue(all(not s['holdout'] for r in rows for s in r['training']))
            self.assertTrue(any(s['holdout'] for s in state['validation']))
            winner=rows[state['selected']-1]
            self.assertEqual(winner['sound'],load(out/'sounds.json'))
            self.assertEqual(winner['sound']['names'],state['instruments'])
            self.assertEqual(digest(out/'master.wav'),winner['renderSha256'])
            self.assertEqual(digest(out/'Wavelength/Song.mid'),winner['sound']['projectHashes']['Song.mid'])
            self.assertEqual(digest(out/'Wavelength/job.json'),winner['sound']['projectHashes']['job.json'])
            # MIDI channel volume follows the selected faders. Compare the actual notes separately.
            def performance(i):
                job=load(out/'passes'/str(i)/'Wavelength/job.json')
                return {t['name']:t['notes'] for t in job['tracks']}
            original=performance(1)
            for r in rows:
                verified(out/'passes'/str(r['id']))
                if r['sound']['kind']=='replacement':
                    self.assertEqual(performance(r['id']),original)
                    parent=rows[r['parent']-1]
                    self.assertNotEqual(r['sound']['ids'],parent['sound']['ids'])
                    self.assertEqual(r['sound']['mixes'],parent['sound']['mixes'])
            self.assertEqual(replay(out,Path(WL)),[r['id'] for r in rows if r['accepted']])
            with zipfile.ZipFile(package(out)) as z:
                self.assertFalse(any(n in z.namelist() for n in ('inventory.json','source.wav','Sounds/options.json')))
                for n in z.namelist():
                    if n.endswith('.json'):
                        self.assertNotIn(root.name.encode(),z.read(n))
            (out/'Sounds/options.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Sound bank changed'):
                replay(out,Path(WL))


if __name__=='__main__':
    unittest.main()
