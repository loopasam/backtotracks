"""Synthetic tests of proposal validation, model feedback and accepted ancestry."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from common import Status, dump, load, digest, write, verified
from orchestrate import describe, evidence, main, read_edit, request, writer
from studio_controls import compile_job, header, merge
from studio_loop import native_config
from tuning import stop_reason

WL=os.getenv('WAVELENGTH_EXE') or shutil.which('wavelength')


def edit(**kw):
    return {'parent':1,'pass':2,'change':'Test a change',**kw}


class StepPolicy(unittest.TestCase):
    def test_budget_success_and_rejection_limit(self):
        first=dict(accepted=True,training=[dict(targetsMet=False)],id=1)
        rows=[first]+[dict(id=i,accepted=False) for i in range(2,6)]
        self.assertIsNone(stop_reason(rows[:4],8))
        self.assertIn('Four',stop_reason(rows,8))
        self.assertIn('budget',stop_reason(rows,5))
        first['training'][0]['targetsMet']=True
        self.assertIn('targets',stop_reason(rows,8))

    def test_explicit_finish_resets_offline_chain(self):
        prior=dict(ids={'bass':'old'},mixes=[2])
        rows=[dict(id=2,accepted=True,sound=prior)]
        bank=dict(bass=[dict(id='old'),dict(id='new')])
        action={'parent':2,'pass':3,'change':'Try another bass','choices':{'bass':'new'}}
        self.assertEqual(native_config(3,rows,{},bank,action)['mixes'],[2])
        for mode in ['linked','native']:
            cfg=native_config(3,rows,{},bank,dict(action,finish=mode))
            self.assertEqual(cfg['mixes'],[])
            self.assertEqual(cfg['finish'],mode)
            self.assertEqual(cfg['ids'],{'bass':'new'})
        self.assertEqual(prior['mixes'],[2])

    def test_bad_trial_is_never_accepted_as_default(self):
        valid=edit(tracks={'bass':{'pan':.3}})
        header(valid,2,1)
        for obj in (None,{},edit(),dict(valid,parent=True),dict(valid,parent=2),
                    dict(valid,**{'pass':1}),dict(valid,change=''),dict(valid,grade=100),
                    dict(valid,tracks=[]),dict(valid,finish='unsafe'),dict(valid,job={'normalize':float('nan')})):
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                header(obj,2,1)

    def test_duplicate_json_keys_and_writer_contention(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            file=folder/'trial.json'
            for bad in ('{"tracks":{"lead":{},"lead":{}}}','null','[]'):
                file.write_text(bad)
                with self.assertRaises(ValueError):
                    read_edit(file)
            with writer(folder):
                with self.assertRaisesRegex(ValueError,'Another process'),writer(folder):
                    self.fail('Two writers entered')
            with writer(folder):
                pass

    def test_object_merge_preserves_original(self):
        old={'a':{'b':3,'keep':4},'array':[1,2,3]}
        result=merge(old,{'a':{'b':None},'array':[8]})
        self.assertEqual(result,{'a':{'keep':4},'array':[8]})
        self.assertEqual(old,{'a':{'b':3,'keep':4},'array':[1,2,3]})

    def test_native_print_bypasses_offline_master_without_changing_other_modes(self):
        from studio_loop import rebuild
        dry,linked=object(),object()
        with patch('studio_loop.master',return_value=linked) as master:
            self.assertIs(rebuild(dry,None,{},[],native=True),dry)
            master.assert_not_called()
            self.assertIs(rebuild(dry,None,{'targetLufs':-16},[]),linked)
            master.assert_called_once_with(dry,-16)


@unittest.skipUnless(WL,'Set WAVELENGTH_EXE to validate against the installed schema')
class Compile(unittest.TestCase):
    def setUp(self):
        from test_native_policy import fixture
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.parent=self.root/'parent'
        self.job=fixture()
        dump(self.parent/'job.json',self.job)
        dump(self.root/'inputs.json',dict(files=[]))
        dump(self.root/'inventory.json',{})
        picks={t['name']:dict(id=t['name'],name=t['name'],kind='preset',assets={},
                        sound=dict(plugin=t['plugin']),gainDb=t['gain']) for t in self.job['tracks']}
        dump(self.parent/'choices.json',dict(choices=picks))
        self.bank={k:[v] for k,v in picks.items()}
        self.bank['pad'].append(dict(picks['pad'],id='bell',name='New',
                                     sound=dict(plugin='builtin:synth',preset='PL Bell')))
        self.ids={k:k for k in picks}

    def apply(self,**kw):
        return compile_job(self.root,WL,self.parent,self.bank,
                           {**self.ids,**kw.get('choices',{})},edit(**kw))

    def test_arrangement_layer_notes_and_routes(self):
        original=deepcopy(self.job)
        settings=dict(tempo=[{'beat':0,'bpm':120},{'beat':2,'bpm':125,'ramp':True}],
                      timeSignature=[3,4],master={'loudness':-16},
                      buses=[{'name':'Hall','fx':[dict(type='reverb',mix=1)]}])
        result,picks,roles=self.apply(job=settings,layers={'air':'pad'},
            tracks={'air':dict(gain=-20,sends={'Hall':-18},params={'cutoff':2700},
                               automation={'params':{'cutoff':[[0,900],[4,3200]]}})},
            noteEdits={'air':{'1':{'key':'D5','vel':.9,'vibrato':.1}}})
        self.assertNotIn('normalize',result)
        self.assertEqual(result['tracks'][:-1],original['tracks'])
        self.assertEqual(result['tracks'][-1]['notes'][1]['key'],'D5')
        self.assertEqual(picks['air']['gainDb'],-20)
        self.assertEqual(roles['air'],'pad')
        self.assertEqual(load(self.parent/'job.json'),original)
        dump(self.parent/'job.json',result)
        dump(self.parent/'choices.json',dict(choices=picks,roles=roles))
        changed,chosen,_=self.apply(choices={'pad':'bell'})
        self.assertEqual(changed['tracks'][-1],result['tracks'][-1])
        self.assertEqual(chosen['pad']['id'],'bell')
        self.assertEqual(chosen['air']['id'],'pad')
        self.assertEqual(changed['buses'],settings['buses'])
        removed,_,_=self.apply(layers={'air':None})
        self.assertEqual(removed['tracks'],original['tracks'])

    def test_fail_closed(self):
        for args in [{'job':{k:0}} for k in ('length','sampleRate','parallel','tracks','deliver','leadIn','retries','tail','bad')]+[
                dict(tracks={'no-track':{}}),dict(tracks={'lead':{'plugin':'vst3:unknown'}}),
                dict(tracks={'lead':{'pan':1.3}}),dict(tracks={'lead':{'automation':{'gainz':[]}}}),
                dict(job={'master':{'loudnes':-14}}),dict(job={'buses':[{'gain':-3}]}),
                dict(job={'timeSignature':None}),dict(tracks={'lead':{'synth':{'oscillator':7}}}),
                dict(tracks={'lead':{'gains':0}}),dict(tracks={'lead':{'stem':False}}),
                dict(tracks={'lead':{'name':'../bad'}}),dict(tracks={'lead':{'fallback':[]}}),
                dict(tracks={'lead':{'automation':{'gainz':[]}}}),dict(layers={'bass':None}),
                dict(layers={'../attack':'pad'}),dict(layers={'bttmonitorpad':'pad'}),
                dict(noteEdits={'lead':{'-1':{'vel':.2}}}),dict(noteEdits={'pad':{'0':{'veli':.1}}}),
                dict(noteEdits={'pad':{'0':{'time':.5}}}),
                dict(noteEdits={'lead':{'0':{'vel':150}}}),dict(choices={'pad':'unlisted'})]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.apply(**args)


@unittest.skipUnless(WL and os.getenv('BTT_INTEGRATION')=='1','Set BTT_INTEGRATION=1 for the model loop')
class ModelSession(unittest.TestCase):
    def test_step_rejection_freeze_replay_and_export(self):
        import reproduce
        from test_sound_integration import recording
        from export import package
        from replay import replay
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'run'
            files=[Path(tmp)/f'input-{i}.wav' for i in range(4)]
            for i,file in enumerate(files):
                write(file,recording(i))
            reproduce.main(reproduce.options(['--step','--source',str(files[0]),'--references',
                *map(str,files[1:]),'--bpm','120','--meter','4','--workers','1',
                '--max-passes','5','--out',str(folder)]))
            first=describe(folder)
            self.assertEqual(first['next'],{'pass':2,'parent':1})
            self.assertFalse((folder/'selection.json').exists())
            self.assertNotIn('validation',first)
            rows=evidence(folder,'bassWeight')
            self.assertTrue(rows)
            self.assertTrue(set(s['start'] for s in rows).isdisjoint(
                s['start'] for s in load(folder/'plan.json')['sections'] if s['holdout']))
            before=digest(folder/'status.json')
            move=edit(tracks={'bass':{'fx':[{'type':'eq','bands':[dict(type='lowshelf',freq=94,gain=1.9)]}]}})
            file=folder.parent/'trial.json'
            dump(file,move)
            preview=main([str(folder),'--preview',str(file),'--wavelength',WL])
            self.assertFalse(preview['rendered'])
            self.assertEqual(digest(folder/'status.json'),before)
            self.assertFalse((folder/'passes/2').exists())
            with patch('studio_render.render_job',side_effect=RuntimeError('broken synth')):
                with self.assertRaisesRegex(RuntimeError,'broken synth'):
                    request(folder,WL,edit=move,workers=1)
            self.assertEqual(describe(folder)['history'],first['history'])
            second=request(folder,WL,edit=move,workers=1)
            self.assertEqual(second['selected'],2)
            self.assertLess(second['history'][1]['loss'],second['history'][0]['loss'])
            self.assertEqual(main([str(folder),'--job']),preview['job'])
            with self.assertRaisesRegex(ValueError,'Stale'):
                request(folder,WL,edit=move,workers=1)
            # A metadata-only edit cannot improve audio.
            duplicate={**second['next'],'change':'Label first beat','job':{'markers':[{'beat':0,'name':'A'}]}}
            third=request(folder,WL,edit=duplicate,workers=1)
            self.assertEqual(third['selected'],2)
            self.assertFalse(third['history'][-1]['accepted'])
            self.assertEqual(third['next'],{'pass':4,'parent':2})
            for i in (4,5):
                current=request(folder,WL,workers=1)
                job=load(folder/'passes'/str(i)/'Wavelength/job.json')
                self.assertEqual(next(t for t in job['tracks'] if t['name']=='bass')['fx'],
                                 move['tracks']['bass']['fx'])
            self.assertIsNone(current['next'])
            self.assertEqual(current['history'][-1]['kind'],'native')
            self.assertFalse(current['finished'])
            with self.assertRaisesRegex(ValueError,'budget'):
                request(folder,WL,workers=1)
            final=request(folder,WL,finish=True,workers=1)
            self.assertTrue(final['finished'])
            self.assertEqual(final['passed'],Status(folder).data['passed'])
            self.assertEqual(final['lockedBecause'],'Pass budget reached')
            self.assertTrue(any(r['holdout'] for r in load(folder/'validation.json')))
            with self.assertRaisesRegex(ValueError,'locked'):
                request(folder,WL,edit=move,workers=1)
            self.assertEqual(replay(folder,Path(WL)),[r['number'] for r in final['history'] if r['accepted']])
            for i in range(1,6):
                verified(folder/'passes'/str(i))
            with zipfile.ZipFile(package(folder)) as z:
                for name in z.namelist():
                    if name.endswith('.json'):
                        self.assertNotIn(folder.parent.name.encode(),z.read(name))
            config=folder/'passes/2/config.json'
            cfg=load(config)
            cfg['edit']['tracks']['bass']['fx']=[]
            dump(config,cfg)
            with self.assertRaises(ValueError):
                describe(folder)


if __name__=='__main__':
    unittest.main()
