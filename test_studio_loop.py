"""Boundary tests for instrument proposals, DSP replay, failed renders and selection."""
from contextlib import redirect_stderr
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import studio_loop as loop
import studio_auditions as auditions
from common import ALL, Status, digest, dump, load, print_stems, verified
from reproduce import options


def choices(parts=('lead','kick','snare','hats'),count=3):
    bank={}
    for part in parts:
        bank[part]=[dict(id=f'{part}{n}',name=f'{part} choice {n}',loss=.1+.02*n,
                         kitId=f'kit{n}' if part!='lead' else None)
                    for n in range(count)]
    return bank


def first(bank):
    ids={part:rows[0]['id'] for part,rows in bank.items()}
    return dict(id=1,accepted=True,sound=dict(ids=ids,kind='initial',project=1,skipped=[],mixes=[]))


def feedback():
    return dict(losses={'drums':.98,'micro':.01,'bass':.03},failed=['kick'])


class PassPolicy(unittest.TestCase):
    def test_accepted_and_rejected_kit_affect_next_mix_differently(self):
        bank=choices()
        base=first(bank)
        change=loop.proposal(2,[base],feedback(),bank)
        self.assertEqual(change['kind'],'replacement')
        self.assertEqual({k for k,v in change['ids'].items() if base['sound']['ids'][k]!=v},
                         {'kick','snare','hats'})
        for accepted in (False,True):
            rows=[base,dict(id=2,accepted=accepted,sound=change)]
            m=loop.proposal(3,rows,feedback(),bank)
            self.assertEqual(m['kind'],'mix')
            self.assertEqual(m['project'],2 if accepted else 1)
            self.assertEqual(m['ids'],change['ids'] if accepted else base['sound']['ids'])
            self.assertEqual(m['mixes'],[3])
            rows.append(dict(id=3,accepted=True,sound=m))
            s=loop.proposal(4,rows,feedback(),bank)
            self.assertEqual(s['parent'],3)
            self.assertEqual(s['mixes'],[3])
            self.assertEqual({k for k,v in s['ids'].items() if m['ids'][k]!=v},{'lead'})
            self.assertNotEqual(s['ids'],change['ids'])
            self.assertEqual(s['controls'],{})

    def test_never_reuse_rejected_dsp_or_holdout_scores(self):
        bank=choices()
        parent=first(bank)
        swap=loop.proposal(2,[parent],feedback(),bank)
        rows=[parent,dict(id=2,accepted=True,sound=swap)]
        mix=loop.proposal(3,rows,feedback(),bank)
        rows.append(dict(id=3,accepted=False,sound=mix))
        expected=loop.proposal(4,rows,feedback(),bank)
        self.assertEqual(expected['mixes'],[])
        self.assertEqual(expected['parent'],2)
        for r in rows:
            r.update(totals={'sound':-999},validation=[{'targetsMet':True}],gates=[{'passed':False}])
        self.assertEqual(expected,loop.proposal(4,rows,feedback(),bank))

    def test_exhausted_choices_fall_back_to_dsp(self):
        bank=choices(count=1)
        self.assertEqual(loop.proposal(2,[first(bank)],feedback(),bank)['kind'],'mix')

    def test_incomplete_duplicate_unknown_choices(self):
        bank=choices(('lead',))
        for ids in ({},{'lead':'other'},{'lead':'lead1','pad':'pad0'}):
            with self.assertRaises(ValueError):
                loop.assigned(bank,ids)
        bank['lead'].append(bank['lead'][0])
        with self.assertRaises(ValueError):
            loop.assigned(bank,{'lead':'lead0'})

    def test_resume_never_changes_inventory(self):
        with redirect_stderr(io.StringIO()):
            for args in (['--resume','--inventory','other'],['--resume','--generated-only'],
                         ['--generated-only','--inventory','x','--source','x','--references','a','b']):
                with self.assertRaises(SystemExit):
                    options(['--out','unused',*args])


class SoundFiles(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name).resolve()

    def test_quantization_matches_pass_boundary(self):
        x={k:np.random.default_rng(i).normal(0,.01,(10240,2)) for i,k in enumerate(ALL)}
        print_stems(self.folder,x)
        _,read=verified(self.folder)
        for k,v in loop.rounded(x).items():
            np.testing.assert_array_equal(v,read[k])

    def test_serial_dsp_history_reapplied_once(self):
        raw={k:np.full((2,2),.01) for k in ALL}
        order=[]
        def apply(x,g,goals,cfg):
            order.append(cfg['n'])
            return {k:cfg['n']*v for k,v in x.items()}
        with patch.object(loop,'master',side_effect=lambda x,l:x) as master, \
                patch.object(loop,'processed',side_effect=apply):
            out=loop.rebuild(raw,None,{'targetLufs':-14},[{'n':2},{'n':3}])
        self.assertEqual(master.call_count,1)
        self.assertEqual(order,[2,3])
        np.testing.assert_allclose(out['bass'],.06,atol=1e-6)

    def test_changed_samples_fail_before_renderer(self):
        sample=self.folder/'snare.wav'
        sample.write_bytes(b'old')
        picks={'snare':dict(sound=dict(plugin='builtin:sampler',sampler=dict(sample=str(sample))),
                            assets={str(sample):digest(sample)})}
        loop.verify_assets(picks,{})
        sample.write_bytes(b'new')
        with patch('studio_render.render') as render,self.assertRaisesRegex(ValueError,'changed'):
            loop.capture(self.folder/'test',None,None,None,picks,{})
        render.assert_not_called()

    def test_failed_map_does_not_win_or_block_backup(self):
        spec=dict(kind='preset',name='Patch',sound=dict(plugin='builtin:synth'))
        bank=dict(lead=[spec,spec])
        results=dict(lead=[dict(loss=.1,errors=[],id='lead00',gainDb=0),
                           dict(loss=.2,errors=[],id='lead01',gainDb=0)])
        with patch.object(auditions,'key_checks',side_effect=[
                dict(lead=dict(failed={'lead_60_40':'silent'})),dict(lead=dict(failed={}))]):
            result=auditions.qualify(self.folder,None,None,bank,results,{},dict())
        self.assertEqual([r['id'] for r in result['lead']],['lead01'])
        self.assertEqual(load(self.folder/'auditions.json')['lead'][0]['id'],'lead01')

    def test_no_training_evidence_keeps_neutral_fallback(self):
        specs=[dict(name=k,kind=k,sound=dict(plugin='builtin:synth')) for k in ('preset','generated')]
        rows=[dict(id=f'pad0{i}',errors=['No active training evidence for this role']) for i in range(2)]
        with patch.object(auditions,'key_checks',return_value=dict(pad=dict(failed={}))):
            result=auditions.qualify(self.folder,None,None,{'pad':specs},{'pad':rows},{},{})
        self.assertEqual([r['id'] for r in result['pad']],['pad01'])

    def test_three_failed_substitutions_do_not_earn_a_pass(self):
        bank=choices(('lead',),count=6)
        base=first(bank)
        session=SimpleNamespace(live=Status(self.folder),scorer=SimpleNamespace(source=None,plan=None))
        session.live.data['passes']=[base]
        dump(self.folder/'inventory.json',{})
        dump(self.folder/'targets.json',{})
        with patch.object(loop,'capture',side_effect=RuntimeError('cannot play')) as render, \
                patch.object(loop,'verified',return_value=(None,{})),patch.object(loop,'processed'), \
                patch.object(loop,'print_stems') as commit:
            label=loop.render_pass(self.folder,None,2,session,1,feedback(),bank)
        cfg=load(self.folder/'passes/2/config.json')
        self.assertEqual(label,cfg['change'])
        self.assertEqual(render.call_count,3)
        self.assertEqual(commit.call_count,1)
        self.assertEqual(cfg['kind'],'mix')
        self.assertEqual(cfg['ids'],base['sound']['ids'])
        self.assertEqual(len({s['lead'] for s in cfg['skipped']}),3)
        self.assertEqual(cfg,loop.proposal(2,[base],feedback(),bank,cfg['skipped']))


if __name__=='__main__':
    unittest.main()
